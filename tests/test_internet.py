import http.server
import io
import json
import socket
import threading
import time
import unittest
import urllib.parse
from unittest import mock

from PIL import Image

from modules import internet


def picture(width=300, height=240, kind='PNG', mode='RGB', color=(200, 30, 30)):
    out = io.BytesIO()
    Image.new(mode, (width, height), color).save(out, kind)
    return out.getvalue()


class Server(http.server.BaseHTTPRequestHandler):
    """A corner of the internet that behaves badly on purpose."""
    seen, pages = [], {}

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        self.seen.append((self.path, dict(self.headers)))
        answer = self.pages.get(path, (404, {}, b''))
        status, headers, body = answer() if callable(answer) else answer
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        try:
            for piece in body if isinstance(body, list) else [body]:
                self.wfile.write(piece)
                self.wfile.flush()
                if isinstance(body, list):
                    threading.Event().wait(0.2)  # time.sleep is switched off in these tests
        except OSError:
            pass

    def log_message(self, *_):
        pass


REAL_CONNECTION = socket.create_connection


class NoTLS(socket.socket):
    def __init__(self, sock):
        seconds = sock.gettimeout()
        super().__init__(sock.family, sock.type, fileno=sock.detach())
        self.settimeout(seconds)

    def do_handshake(self):
        pass


class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Server)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        Server.seen.clear()
        Server.pages.clear()
        internet._found.clear()
        port, connect = self.server.server_address[1], internet.socket.create_connection
        for patch in (mock.patch.object(internet, '_public_address', lambda host, _: host), mock.patch.object(internet.time, 'sleep', lambda _: None),
                      mock.patch.object(internet.socket, 'create_connection', lambda address, timeout: connect(('127.0.0.1', port), timeout)),
                      # the local server speaks no TLS
                      mock.patch.object(internet.ssl, 'create_default_context', lambda: mock.Mock(wrap_socket=lambda sock, **_: NoTLS(sock)))):
            patch.start()
            self.addCleanup(patch.stop)

    def refused(self, address, *words):
        with self.assertRaises(internet.InternetError) as problem:
            internet.open_link(address)
        for word in words:
            self.assertIn(word, str(problem.exception))


class TestTheDoor(unittest.TestCase):
    """Without a server: which addresses are allowed at all."""

    def check(self, address, answers, allowed):
        found = [(2, 1, 6, '', (x, 80)) for x in answers]
        with mock.patch.object(internet.socket, 'getaddrinfo', return_value=found), mock.patch.object(internet.socket, 'create_connection', side_effect=ConnectionRefusedError) as connect:
            with self.assertRaises(internet.InternetError):
                internet.fetch(address)
            self.assertEqual(connect.called, allowed, (address, answers))
            if allowed:
                self.assertEqual(connect.call_args[0][0][0], answers[0])

    def test_only_the_public_internet(self):
        self.check('http://example.org/', ['93.184.215.14'], True)
        for private in ('127.0.0.1', '10.0.0.5', '172.17.0.2', '192.168.1.1', '169.254.169.254', '0.0.0.0', '100.64.0.1', '224.0.0.1', '255.255.255.255', '198.18.0.1'):
            self.check('http://example.org/', [private], False)
        self.check('http://example.org/', ['93.184.215.14', '127.0.0.1'], False)

    def test_only_normal_links(self):
        for address in ('ftp://example.org/', 'file:///etc/passwd', 'gopher://example.org/', 'data:image/png;base64,AAAA', 'http://user:secret@example.org/', 'http://user@example.org/', 'http://example.org:22/',
                        'http://example.org:7865/', 'http://', 'https:///x', 'http://example.org:99999/', 'http://[::1/', 'example.org'):
            self.check(address, ['93.184.215.14'], False)


class TestFetch(Case):
    def test_says_who_asks_without_anything_personal(self):
        Server.pages['/x'] = (200, {'Content-Type': 'text/plain; charset=utf-8'}, b'hello')
        self.assertEqual(internet.fetch('http://example.org/x', q='zwei wörter & mehr')[:2], (b'hello', 'text/plain'))
        path, headers = Server.seen[0]
        self.assertEqual(urllib.parse.parse_qs(urllib.parse.urlsplit(path).query), {'q': ['zwei wörter & mehr']})
        self.assertEqual(headers['Host'], 'example.org')
        self.assertLessEqual({x.lower() for x in headers}, {'host', 'user-agent', 'accept', 'accept-encoding'})

    def test_every_redirect_is_checked_again(self):
        Server.pages['/a'] = (302, {'Location': 'http://inside.example/secret'}, b'')
        with mock.patch.object(internet, '_public_address', side_effect=lambda host, _: internet_only(host)):
            self.refused('http://example.org/a', 'public')
        self.assertEqual(len(Server.seen), 1)
        for target in ('file:///etc/passwd', 'http://user@example.org/', 'http://example.org:22/'):
            Server.pages['/a'] = (302, {'Location': target}, b'')
            self.refused('http://example.org/a')

    def test_circles_end(self):
        Server.pages['/a'] = (302, {'Location': '/a'}, b'')
        self.refused('http://example.org/a', 'circles')
        self.assertLessEqual(len(Server.seen), 5)

    def test_too_large(self):
        Server.pages['/a'] = (200, {}, b'x' * 300_000)
        with self.assertRaises(internet.InternetError):
            internet.fetch('http://example.org/a', limit=200_000)

    def test_too_slow_even_when_something_keeps_coming(self):
        Server.pages['/a'] = (200, {}, [b'x'] * 40)
        start = time.monotonic()
        with self.assertRaises(internet.InternetError) as problem:
            internet.fetch('http://example.org/a', seconds=1)
        self.assertLess(time.monotonic() - start, 3)
        self.assertIn('in time', str(problem.exception))

    def test_too_slow_when_the_first_lines_never_end(self):
        slow = socket.create_server(('127.0.0.1', 0))
        self.addCleanup(slow.close)

        def drip():
            other, _ = slow.accept()
            with other:
                try:
                    for byte in b'HTTP/1.1 200 OK\r\nX: ' + b'x' * 200:
                        other.sendall(bytes([byte]))
                        threading.Event().wait(0.05)
                except OSError:
                    pass
        threading.Thread(target=drip, daemon=True).start()
        start = time.monotonic()
        with mock.patch.object(internet.socket, 'create_connection', lambda address, timeout: REAL_CONNECTION(slow.getsockname(), timeout)), \
                self.assertRaises(internet.InternetError) as problem:
            internet.fetch('http://example.org/a', seconds=1)
        self.assertLess(time.monotonic() - start, 2)
        self.assertIn('in time', str(problem.exception))

    def test_the_port_is_not_part_of_the_name(self):
        Server.pages['/x'] = (200, {}, b'hello')
        for scheme in ('http', 'https'):
            self.assertEqual(internet.fetch(f'{scheme}://example.org/x')[0], b'hello')
        self.assertEqual([headers['Host'] for _, headers in Server.seen], ['example.org'] * 2)

    def test_asks_once_more_when_told_to_wait(self):
        answers = [(429, {}, b''), (200, {}, b'{"a": 1}')]
        Server.pages['/a'] = lambda: answers.pop(0)
        self.assertEqual(internet._json('http://example.org/a'), {'a': 1})
        Server.pages['/a'] = (429, {}, b'')
        Server.seen.clear()
        with self.assertRaises(internet.InternetError):
            internet._json('http://example.org/a')
        self.assertEqual(len(Server.seen), 2)

    def test_not_what_was_expected(self):
        for body in (b'<html>blocked</html>', b'', b'\xff\xfe', b'{'):
            Server.pages['/a'] = (200, {}, body)
            with self.assertRaises(internet.InternetError):
                internet._json('http://example.org/a')


def internet_only(host):
    if host == 'inside.example':
        raise internet.InternetError('This address is not on the public internet.')
    return host


def wiki(*pages):
    """The first question gets the list of pages, the second one the whole text."""
    def answer():
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(Server.seen[-1][0]).query)
        titles = query.get('titles', [''])[0].split('|')
        chosen = [x for x in pages if x['title'] in titles] or (pages if len(titles) == 1 else [])
        return 200, {}, json.dumps({'query': {'pages': [x | {'extract': x['whole']} if 'titles' in query else {k: v for k, v in x.items() if k != 'whole'} for x in chosen]}}).encode()
    return answer


def page(title, intro='It is a thing that many people know.', whole=None, index=1, person='', free=True, **more):
    return dict(title=title, index=index, extract=intro, whole=whole or intro, pageprops={'wikibase-shortdesc': person} | more,
                **({'original': {'source': 'https://upload.example/x.jpg'}, 'thumbnail': {'source': 'https://upload.example/t.jpg'}} if free else {}))


class TestLookUp(Case):
    def look_up(self, name, *pages):
        Server.pages['/w/api.php'] = wiki(*pages)
        return internet.look_up(name)

    def test_the_page_about_the_name_wins_over_the_first_one(self):
        found = self.look_up('Tihar', page('Tihar Prisons', 'Tihar Prisons is a prison in Delhi.', index=1), page('Tihar (festival)', 'Tihar is a festival of lights in Nepal.', index=2))
        self.assertEqual(found['title'], 'Tihar (festival)')

    def test_the_sentences_about_the_look_are_taken(self):
        whole = ('Naruto is a character of a manga series.\n== History ==\nThe series sold many copies in the year it began.\nHe has blond hair and blue eyes.\n'
                 'He was originally drawn with black hair and a red scarf.\nHe wears an orange jumpsuit with a blue shirt.')
        facts = self.look_up('Naruto', page('Naruto', 'Naruto is a character of a manga series.', whole))['facts']
        for words in ('blond hair', 'orange jumpsuit', 'character of a manga'):
            self.assertIn(words, facts)
        for words in ('copies', 'originally', 'History'):
            self.assertNotIn(words, facts)

    def test_the_figure_and_not_the_work_with_the_same_name(self):
        work = page('Naruto', 'Naruto is a Japanese manga series.', person='Japanese manga series')
        listed = page('List of Naruto characters', 'The characters of Naruto.', index=2, person='List of characters in the manga')
        figure = page('Naruto Uzumaki', 'Naruto Uzumaki is a character with blond hair and blue eyes.', index=3, person='Protagonist of the manga series Naruto')
        self.assertEqual(self.look_up('Naruto', work, listed, figure)['title'], 'Naruto Uzumaki')

    def test_a_figure_with_a_page_of_its_own_that_the_search_did_not_find(self):
        work, figure = page('Shrek', 'Shrek is a film.', person='2001 film'), page('Shrek (character)', 'Shrek is a large green ogre with a brown vest.', person='Fictional ogre, main character')
        search = wiki(work)

        def answer():
            return wiki(figure)() if 'titles=Shrek+%28character%29' in Server.seen[-1][0] else search()
        Server.pages['/w/api.php'] = answer
        found = internet.look_up('Shrek')
        self.assertEqual((found['title'], found['picture']), ('Shrek (character)', None))
        self.assertIn('green ogre', found['facts'])
        self.assertLessEqual(len(Server.seen), 3)

    def test_names_that_must_not_become_a_figure(self):
        film = page('Frozen (2013 film)', 'Frozen is an animated film.', person='2013 American film')
        elsa = page('Elsa (Frozen)', 'Elsa is a character.', index=2, person='Fictional character')
        self.assertEqual(self.look_up('Frozen', film, elsa)['title'], 'Frozen (2013 film)')  # Elsa is only in it
        plant, princess = page('Jasmine', 'Jasmine is a plant with white flowers.', person='Genus of flowering plants'), page('Jasmine (Aladdin)', 'A princess.', index=2, person='Fictional character')
        self.assertEqual(self.look_up('Jasmine', plant, princess)['title'], 'Jasmine')

    def test_chapters_about_success_and_games_are_left_out(self):
        whole = ('Bibo is a character by Fujiko F. Example.\n== Appearance ==\nHe is round with a bell.\n=== Later ===\nHe has a short tail then.\n== Reception ==\nA red and golden statue was made of copper.\n'
                 '=== Merchandise ===\nBlue and white shoes with black leather were sold.\n== Video games ==\nA red dress and a white hat can be worn.\n== Style ==\nA thick black line is around him.')
        facts = self.look_up('Bibo', page('Bibo', 'Bibo is a character.', whole))['facts']
        for words in ('Fujiko F. Example.', 'round with a bell', 'short tail', 'black line'):
            self.assertIn(words, facts)
        for words in ('statue', 'shoes', 'white hat', '=='):
            self.assertNotIn(words, facts)

    def test_something_inside_a_larger_page(self):
        whole = 'Clothing of the Newar people has a long history.\nMen wear white trousers and a long shirt.\nHāku Patāsi is a black sari with a red border.\nIt is worn at festivals with red shoes.\nChildren wear blue hats and green shirts.'
        found = self.look_up('haku patasi', page('Newar clothing', 'Clothing of the Newar people has a long history.', whole))
        self.assertIn('black sari with a red border', found['facts'])
        self.assertNotIn('Children', found['facts'])
        self.assertIsNone(found['picture'])  # it may show something else

    def test_no_picture_of_a_real_person(self):
        for x in (page('Ada Example', person='English actor (born 1980)'), page('Ada Example', person='Painter (1853–1890)'), page('Ada Example') | {'categories': [{'title': 'Category:Living people'}]}):
            internet._found.clear()
            found = self.look_up('Ada Example', x)
            self.assertEqual((found['picture'], found['thumbnail']), (None, None))
        self.assertTrue(self.look_up('Red Fort', page('Red Fort', person='Fort in Delhi, India'))['picture'])

    def test_nothing_there(self):
        for answer in (b'{}', b'{"query": {}}', b'{"batchcomplete": true}', b'{"error": {"code": "busy"}}', b'[]'):
            Server.pages['/w/api.php'] = (200, {}, answer)
            self.assertIsNone(internet.look_up('Zorblax'), answer)

    def test_the_same_name_again_does_not_ask_again(self):
        self.look_up('Tihar', page('Tihar'))
        count = len(Server.seen)
        self.assertLessEqual(count, 2)
        self.assertEqual(internet.look_up('Tihar')['title'], 'Tihar')
        self.assertEqual(len(Server.seen), count)

    def test_only_the_name_is_sent(self):
        self.look_up('Tihar', page('Tihar'))
        for path, _ in Server.seen:
            values = urllib.parse.parse_qs(urllib.parse.urlsplit(path).query)
            self.assertIn('Tihar', values.get('gsrsearch', []) + values.get('titles', []))

    def test_what_is_slow_or_broken_is_left_out(self):
        def one(name):
            if name == 'slow':
                threading.Event().wait(3)
            if name == 'broken':
                raise KeyError('query')
            if name == 'busy':
                raise internet.InternetError('no')
            return None if name == 'none' else {'name': name}
        start = time.monotonic()
        with mock.patch.object(internet, 'look_up', one):
            self.assertEqual(internet.look_up_all(['slow', 'broken', 'busy', 'none', 'good'], seconds=0.5), [{'name': 'good'}])
            self.assertLess(time.monotonic() - start, 2)
            self.assertEqual(internet.look_up_all([]), [])


class TestPictures(Case):
    RESULT = {'title': 'Tram <b>', 'url': 'https://live.example/a.jpg', 'thumbnail': 'https://api.example/t/', 'license': 'by-sa', 'license_version': '2.0', 'creator': 'Ada', 'foreign_landing_url': 'https://live.example/p'}

    def find(self, results, *pages):
        Server.pages['/w/api.php'] = wiki(*pages)
        Server.pages['/v1/images/'] = (200, {}, json.dumps({'results': results}).encode())
        return internet.find_pictures('red tram')

    def test_with_licence_and_only_ones_that_may_be_changed(self):
        found = self.find([self.RESULT, {'title': 'no address'}, 'x', self.RESULT | {'url': 'javascript:alert(1)'}, self.RESULT | {'license': 'cc0', 'license_version': '1.0', 'creator': None}])
        self.assertEqual([x['licence'] for x in found], ['CC BY-SA 2.0', 'CC0 1.0'])
        self.assertTrue(any('license_type=modification' in path for path, _ in Server.seen))

    def test_a_real_person_is_refused(self):
        for title in ('Red Tram', 'Red Tram (singer)'):
            with self.assertRaises(internet.InternetError) as problem:
                self.find([self.RESULT], page(title, person='American singer (born 1990)'))
            self.assertIn('real people', str(problem.exception))

    def test_a_real_person_is_refused_however_it_is_asked(self):
        messi = page('Lionel Messi', person='Argentine footballer (born 1987)')
        Server.pages['/v1/images/'] = (200, {}, json.dumps({'results': [self.RESULT]}).encode())
        for query, pages in (('messi', [messi]), ('Messi portrait', [messi]), ('photo of Lionel Messi', [page('Photo', index=1), page('Lionel Messi', index=2, person='Argentine footballer (born 1987)')])):
            Server.pages['/w/api.php'] = wiki(*pages)
            with self.assertRaises(internet.InternetError, msg=query):
                internet.find_pictures(query)
        for query in ('red tram', 'football on a field', 'van Gogh sunflowers'):  # a person who only turns up in the search does not matter, nor a painter from long ago
            Server.pages['/w/api.php'] = wiki(page('Football'), messi, page('Van Gogh', index=3, person='Dutch painter (1853–1890)'))
            self.assertTrue(internet.find_pictures(query))
        with self.assertRaises(internet.InternetError):
            internet.find_pictures('van gogh')

    def test_a_person_the_search_does_not_list_is_found_by_name(self):  # "Taylor Swift concert" only finds the concerts
        Server.pages['/v1/images/'] = (200, {}, json.dumps({'results': [self.RESULT]}).encode())
        for person in (dict(person='American singer (born 1989)'), dict(person='American singer (1958–2009)'), dict(categories=[{'title': 'Category:Living people'}])):
            singer = page('Some Singer', index=9) | ({'categories': person['categories']} if 'categories' in person else page('Some Singer', **person))
            everything = wiki(page('Concert tour'), singer)

            def answer():
                status, headers, body = everything()
                pages = json.loads(body)['query']['pages']
                return status, headers, json.dumps({'query': {'pages': [x for x in pages if 'gsrsearch' not in Server.seen[-1][0] or x['title'] != 'Some Singer']}}).encode()
            Server.pages['/w/api.php'] = answer
            with self.assertRaises(internet.InternetError, msg=person):
                internet.find_pictures('some singer concert')
        self.assertTrue(internet.find_pictures('green concert hall'))

    def test_when_the_check_for_people_fails_there_are_no_pictures(self):
        Server.pages['/w/api.php'] = (503, {}, b'')
        Server.pages['/v1/images/'] = (200, {}, json.dumps({'results': [self.RESULT]}).encode())
        with self.assertRaises(internet.InternetError):
            internet.find_pictures('red tram')

    def test_nothing_found_or_nothing_asked(self):
        with self.assertRaises(internet.InternetError):
            self.find([])
        for query in ('', '   ', None):
            with self.assertRaises(internet.InternetError):
                internet.find_pictures(query)

    def test_reading_pictures(self):
        for content in (picture(), picture(kind='JPEG'), picture(kind='WEBP'), picture(mode='L', color=9), picture(kind='GIF', mode='P', color=1)):
            self.assertEqual(internet._picture(content).shape, (240, 300, 3))
        self.assertEqual(tuple(internet._picture(picture(mode='RGBA', color=(9, 9, 9, 0)))[0, 0]), (255, 255, 255))
        self.assertLessEqual(max(internet._picture(picture(5000, 200)).shape), 2048)
        for content in (b'', b'hello', b'<svg xmlns="http://www.w3.org/2000/svg"/>', picture()[:60], b'%!PS-Adobe-3.0 EPSF-3.0\n'):
            with self.assertRaises(internet.InternetError):
                internet._picture(content)

    def test_a_picture_that_would_fill_the_memory(self):
        with self.assertRaises(internet.InternetError):
            internet._picture(picture(9000, 9000, mode='1', color=0))


class TestLinks(Case):
    def test_a_picture(self):
        Server.pages['/a.png'] = (200, {'Content-Type': 'image/png'}, picture())
        self.assertEqual(internet.open_link(' http://example.org/a.png ')['picture'].shape, (240, 300, 3))

    def test_a_page_gives_its_main_picture_and_what_it_is_about(self):
        Server.pages['/'] = (200, {'Content-Type': 'text/html; charset=utf-8'}, '<html><head><title>Old</title><meta property="og:title" content="Tea &amp; <b>cake</b>"><meta name="description" content="A shop"><meta property="og:image" content="/big.png"></head>'
                             '<body><img src="/icon.png"></body></html>'.encode())
        Server.pages['/big.png'] = (200, {}, picture())
        found = internet.open_link('http://example.org')
        self.assertEqual((found['title'], found['about'], found['picture'].shape), ('Tea & <b>cake</b>', 'A shop', (240, 300, 3)))

    def test_the_name_of_the_site_is_not_part_of_the_title(self):
        for title, expected in (('Dhaka topi - Example', 'Dhaka topi'), ('Tea - Green | example.org', 'Tea - Green'), ('Tea - Green', 'Tea - Green'), ('Example', 'Example'),
                                ('Tea-Example', 'Tea-Example'), ('A - ?', 'A - ?'), ('- Example', '- Example')):
            Server.pages['/'] = (200, {'Content-Type': 'text/html'}, f'<title>{title}</title>'.encode())
            self.assertEqual(internet.open_link('http://www.example.org/')['title'], expected)

    def test_broken_pages(self):
        Server.pages['/big.png'] = (200, {}, picture())
        for body in ('<title>T</title><img src="http://[x"><img src="/big.png">', '<title>T</title><meta property="og:image" content="https://[domain]/a.png"><img src="/big.png">'):
            Server.pages['/'] = (200, {'Content-Type': 'text/html'}, body.encode())
            self.assertEqual(internet.open_link('http://example.org/')['picture'].shape, (240, 300, 3), body)
        Server.pages['/'] = (200, {'Content-Type': 'text/html'}, b'<title>Tea</title><img src="/big.png"><![ if IE]><p>x')
        self.assertEqual(internet.open_link('http://example.org/')['title'], 'Tea')
        Server.pages['/a'] = (302, {'Location': 'http://[x'}, b'')
        self.refused('http://example.org/a')

    def test_icons_are_not_the_main_picture(self):
        Server.pages['/'] = (200, {'Content-Type': 'text/html'}, b'<title>T</title><img src="/icon.png"><img src="data:image/png;base64,AA"><img src="/big.png">')
        Server.pages['/icon.png'], Server.pages['/big.png'] = (200, {}, picture(32, 32)), (200, {}, picture())
        self.assertEqual(internet.open_link('http://example.org/')['picture'].shape, (240, 300, 3))

    def test_nothing_usable(self):
        Server.pages['/'] = (200, {'Content-Type': 'text/html'}, b'<html><body></body></html>')
        self.refused('http://example.org/', 'Nothing')
        Server.pages['/x.pdf'] = (200, {'Content-Type': 'application/pdf'}, b'%PDF-1.7')
        self.refused('http://example.org/x.pdf', 'JPG')
        self.refused('http://example.org/gone', 'does not exist')
        for empty in ('', '  ', None):
            self.refused(empty, 'Paste')


class TestPopular(Case):
    def test_without_a_topic(self):
        articles = [{'normalizedtitle': 'Dune', 'description': '2026 film'}, {'normalizedtitle': 'Ada', 'description': 'British actress (born 1992)'}, {'normalizedtitle': 'Deaths in 2026', 'description': 'x'}, {'normalizedtitle': 'Empty'}]
        with mock.patch.object(internet, '_json', return_value={'mostread': {'articles': articles}}):
            self.assertEqual(internet.popular(''), ['Dune: 2026 film'])

    def test_with_a_topic_one_source_is_enough(self):
        Server.pages['/w/api.php'] = (500, {}, b'')
        Server.pages['/v1/images/'] = (200, {}, json.dumps({'results': [{'title': 'Market at night', 'tags': [{'name': 'lights'}, {'name': 'lights'}, {'name': 'x'}]}, {'title': None}]}).encode())
        self.assertEqual(internet.popular('market'), ['Market at night', 'lights'])
        Server.pages['/v1/images/'] = (500, {}, b'')
        with self.assertRaises(internet.InternetError):
            internet.popular('market')

    def test_nothing(self):
        with mock.patch.object(internet, '_json', return_value={}):
            with self.assertRaises(internet.InternetError):
                internet.popular('')
