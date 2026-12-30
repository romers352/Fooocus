"""Looks things up: what something looks like, example pictures, links, and what is popular now.

Works without accounts: Wikipedia for facts, Openverse for openly licensed pictures. Both allow only a few questions per
minute, so there are two for each name (three for films and books) and the answers are remembered. Only names and topics are sent, never pictures or whole prompts. Every address goes through `fetch`, which
refuses everything that is not on the public internet, because the page can be open to others through a shared link.
"""
import concurrent.futures
import contextlib
import datetime
import html.parser
import http.client
import io
import ipaddress
import json
import re
import socket
import ssl
import threading
import time
import unicodedata
import urllib.parse

import numpy as np
from PIL import Image, ImageOps

NAME = 'FooocusStudio/1.0 (open source image tool)'  # who is asking, without anything personal
PAGE_LIMIT, PICTURE_LIMIT = 4 * 1024 ** 2, 30 * 1024 ** 2
PICTURE_PIXELS = 60_000_000
WIKIPEDIA = 'https://en.wikipedia.org/w/api.php'
OPENVERSE = 'https://api.openverse.org/v1/images/'


class InternetError(ValueError):
    """A problem in words for the page."""


class Busy(InternetError):
    """The other side wants fewer questions."""


# ---------- one door to the outside ----------

def _public_address(host: str, port: int) -> str:
    """IPv4 only: it reaches everything that is needed here, and IPv6 has many ways to write a private address."""
    try:
        found = {x[4][0] for x in socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM)}
    except (OSError, UnicodeError):
        raise InternetError(f'{host[:80]} was not found.')
    if not found or not all(ipaddress.ip_address(x).is_global and not ipaddress.ip_address(x).is_multicast for x in found):
        raise InternetError('This address is not on the public internet.')
    return found.pop()


def fetch(address: str, limit: int = PAGE_LIMIT, seconds: float = 8, **values) -> tuple[bytes, str, str]:
    """Returns the content, its type and the final address. Connects to exactly the address that was checked, also after every redirect."""
    end = time.monotonic() + seconds
    if values:
        address += '?' + urllib.parse.urlencode(values)
    for _ in range(5):
        try:
            parts = urllib.parse.urlsplit(address)
            port = parts.port or {'http': 80, 'https': 443}[parts.scheme]
        except (ValueError, KeyError):
            raise InternetError('Only links that begin with http:// or https:// work.')
        if not parts.hostname or port not in (80, 443) or parts.username is not None:
            raise InternetError('This link does not work here.')
        connection = http.client.HTTPConnection(parts.hostname, port)
        connection.default_port = port  # or it would be written after the name

        line = None  # the connection forgets its socket while the answer is still coming

        def hang_up():  # the time limit of a socket begins again with every byte
            with contextlib.suppress(OSError):
                if line is not None:
                    line.shutdown(socket.SHUT_RDWR)

        left = end - time.monotonic()
        guard = threading.Timer(max(0, left), hang_up)
        guard.daemon = True
        guard.start()
        try:
            if left <= 0:
                raise TimeoutError
            line = connection.sock = socket.create_connection((_public_address(parts.hostname, port), port), timeout=left)
            if parts.scheme == 'https':
                line = connection.sock = ssl.create_default_context().wrap_socket(connection.sock, server_hostname=parts.hostname, do_handshake_on_connect=False)
                connection.sock.do_handshake()
            path = urllib.parse.quote(parts.path or '/', safe="/%:@!$&'()*+,;=~-._") + ('?' + urllib.parse.quote(parts.query, safe="/?%:@!$&'()*+,;=~-._[]") if parts.query else '')
            connection.request('GET', path, headers={'User-Agent': NAME, 'Accept': '*/*', 'Accept-Encoding': 'identity'})
            answer = connection.getresponse()
            if answer.status in (301, 302, 303, 307, 308) and answer.getheader('Location'):
                address = urllib.parse.urljoin(address, answer.getheader('Location'))
                continue
            if answer.status == 429:
                raise Busy('Too many searches at the moment. Try again in a minute.')
            if answer.status != 200:
                raise InternetError('This page does not exist.' if answer.status == 404 else f'{parts.hostname} does not give this out (answer {answer.status}).')
            content = bytearray()
            while piece := answer.read1(65536):  # read() would wait for all of it, however slowly it comes
                content += piece
                if len(content) > limit:
                    raise InternetError(f'This is larger than {limit // 1024 ** 2} MB.')
            if time.monotonic() > end:
                raise TimeoutError
            return bytes(content), (answer.getheader('Content-Type') or '').partition(';')[0].strip().lower(), address
        except InternetError:
            raise
        except (OSError, http.client.HTTPException, ValueError) as e:  # OSError also covers problems with the certificate
            if isinstance(e, TimeoutError) or time.monotonic() > end:
                raise InternetError(f'{parts.hostname} did not answer in time.')
            raise InternetError(f'{parts.hostname} could not be reached ({type(e).__name__}).')
        finally:
            guard.cancel()
            connection.close()
    raise InternetError('This link leads in circles.')


def _json(address: str, seconds: float = 6, **values) -> dict:
    try:
        content, _, _ = fetch(address, seconds=seconds, **values)
    except Busy:
        time.sleep(1.5)
        content, _, _ = fetch(address, seconds=seconds, **values)
    try:
        data = json.loads(content)
    except ValueError:
        raise InternetError('The answer could not be read.')
    return data if isinstance(data, dict) else {}


# ---------- what something looks like ----------

# a sentence with several of these words tells how something looks
_VISIBLE = set((
    'red blue green yellow orange purple violet pink black white grey gray brown gold golden silver gilded colour color coloured colored colourful colorful bright dark pale blond blonde '
    'hair eyes face skin beard tall short slim round square triangular curved pointed long large small wide narrow shape shaped form pattern patterned striped stripes geometric '
    'wears wearing worn dressed clothing clothes costume dress robe sari skirt shirt jacket trousers hat cap crown mask armour armor scarf belt boots shoes jumpsuit uniform cloak cape jewellery jewelry '
    'made cotton silk wool wood wooden stone brick marble metal brass bronze copper glass clay leather paper dough filled steamed fried topped served '
    'dome tower roof roofs tiered pagoda spire facade columns windows carved painted decorated ornate border flowers lamps candles lights appearance depicted appears resembles looks design designed '
    'wings tail fur horns feathers flat minimal bold lines typography symmetrical').split())


# early sketches, comparisons and stories about the making do not say how something looks
_NOT_SO = re.compile(r'\b(originally|initially|early (version|design|concept|sketch)\w*|at first|unlike|instead of|rather than|was going to|would have|abandoned|scrapped|rejected|'
                     r'reportedly|influenced|argued|praised|critici[sz]ed|collaborat\w+|copies)\b', re.IGNORECASE)
_LOOKS = re.compile(r'appearance|description|characteristic|design|costume|clothing|feature|style|preparation|ingredient|architecture|decoration|pattern', re.IGNORECASE)  # chapters about it
_ELSEWHERE = re.compile(r'reception|legacy|sales|merchandis|games?\b|other media|other appearances|popularity|cultural (impact|influence|depiction)|popular culture|influence|critici|controvers|award|casting|voice|box office|release|marketing|'
                        r'accolades|references|see also|notes|further reading|external links|bibliography', re.IGNORECASE)


def _sentences(text: str) -> list[tuple[str, bool]]:
    """Each sentence, and whether its chapter is about the looks. Chapters about success, sales or other works are left out."""
    found, chapters = [], []
    for line in re.sub(r'\s*(\([^()]*\)|\[[^\[\]]*\])', '', text).splitlines():  # pronunciations and footnotes
        if heading := re.fullmatch(r'(==+)\s*(.*?)\s*==+\s*', line):
            chapters = chapters[:len(heading[1]) - 2] + [heading[2]]
        elif not any(map(_ELSEWHERE.search, chapters)):
            # not after "Fujiko F." and the like
            found += [(' '.join(x.split()), any(map(_LOOKS.search, chapters))) for x in re.split(r'(?<=[.!?।])(?<!\b[A-Z]\.)\s+(?=[^a-z])', line) if 20 < len(x) < 400]
    return found


def visible_facts(text: str, name: str = '', most: int = 700) -> str:
    """The first sentence, then the ones that say the most about how it looks, in their order.

    With a name, for a page that is about something larger: only what stands around this name.
    """
    sentences = _sentences(text)
    if name:
        words = _plain(name).split()
        near = {j for i, (x, _) in enumerate(sentences) if all(w in _plain(x).split() for w in words) for j in (i, i + 1)}
        sentences = [x for i, x in enumerate(sentences) if i in near]
    scores = [len(set(re.findall(r'[a-z]+', x.lower())) & _VISIBLE) * (2 if looks else 1) for x, looks in sentences]
    sentences = [x for x, _ in sentences]
    chosen, length = [0] if sentences else [], len(sentences[0]) if sentences else 0
    for i in sorted(range(1, len(sentences)), key=lambda i: (-scores[i], i)):
        if scores[i] < 2 or len(chosen) > 5:
            break
        if not _NOT_SO.search(sentences[i]) and length + len(sentences[i]) <= most:
            chosen.append(i)
            length += len(sentences[i])
    return ' '.join(sentences[i] for i in sorted(chosen))


def _plain(text: str) -> str:
    """Words in small letters without accents: "Pokémon" is found as "pokemon"."""
    return ' '.join(re.findall(r'\w+', re.sub('[\u0300-\u036f]', '', unicodedata.normalize('NFKD', text)).lower()))


_LIFE = re.compile(r'\((born|b\.|died|d\.)\s|\((c\.\s?)?\d{3,4}\s?[–-]', re.IGNORECASE)  # "American actor (born 1970)"


def _life(page: dict) -> dict:
    """Whether a page is about a real person, and whether it is one of our time."""
    about, living = page.get('pageprops', {}).get('wikibase-shortdesc', ''), bool(page.get('categories'))
    person = living or bool(_LIFE.search(about))
    return {'person': person, 'recent': person and (living or max(map(int, re.findall(r'\d{4}', about)), default=0) > 1950)}


def _search(name: str) -> list[dict]:
    pages = (_json(WIKIPEDIA, action='query', format='json', formatversion=2, redirects=1, generator='search', gsrsearch=name, gsrlimit=8,
                   prop='extracts|pageimages|pageprops|categories', exintro=1, explaintext=1, exlimit=8, piprop='thumbnail|original', pithumbsize=400,
                   ppprop='disambiguation|wikibase-shortdesc', clcategories='Category:Living people', cllimit=50).get('query') or {}).get('pages') or []
    pages = sorted((x for x in pages if 'disambiguation' not in x.get('pageprops', {})), key=lambda x: x.get('index', 0))
    return [_life(x) | {'title': x['title'], 'about': x.get('pageprops', {}).get('wikibase-shortdesc', ''), 'intro': x.get('extract') or '', 'picture': (x.get('original') or {}).get('source'),
             'thumbnail': (x.get('thumbnail') or {}).get('source')} for x in pages]


def _bare(title: str) -> str:
    return _plain(re.sub(r'\(.*?\)', '', title))


def _about(name: str, pages: list[dict]) -> dict | None:
    """The page that is about this name, not one that only mentions it."""
    words = _plain(name).split()
    tests = (lambda x: _plain(x['title']) == _plain(name), lambda x: _bare(x['title']) == _bare(name), lambda x: all(w in _plain(x['title']).split() for w in words),
             lambda x: all(any(y.startswith(w) for y in _plain(x['title'] + ' ' + x['intro'][:600]).split()) for w in words))
    return next((x for test in tests for x in pages if test(x)), None)


_WORK = re.compile(r'\b(manga|anime|films?|series|comics?|novels?|books?|franchise|game|cartoon|show)\b', re.IGNORECASE)


_FIGURE = re.compile(r'\b(character|protagonist|antagonist|(super)?hero(ine)?|(super)?villain|mascot)\b', re.IGNORECASE)


def _is_figure(page: dict) -> bool:
    return bool(_FIGURE.search(page['about'] or page['intro'][:200])) and not page['title'].startswith('List of')


def _whole(title: str) -> dict:
    """All of the page with this title, without a text if there is none."""
    page = ((_json(WIKIPEDIA, action='query', format='json', formatversion=2, redirects=1, titles=title, prop='extracts|pageprops', explaintext=1,
                   ppprop='wikibase-shortdesc').get('query') or {}).get('pages') or [{}])[0]
    return {'title': page.get('title', title), 'about': page.get('pageprops', {}).get('wikibase-shortdesc', ''), 'intro': page.get('extract') or ''}


def _figure(name: str, pages: list[dict]) -> dict | None:
    """Many figures share their name with the work they are in: "Naruto" in a picture is the ninja, not the books."""
    words = _bare(name).split()
    known = next((x for x in pages if _is_figure(x) and _bare(x['title']).split()[:len(words)] == words), None)
    if known:
        return known
    page = _whole(f'{name} (character)')
    return page | {'whole': page['intro'], 'picture': None, 'thumbnail': None, 'person': False} if page['intro'] and _is_figure(page) else None


_found: dict[str, dict] = {}


def look_up(name: str) -> dict | None:
    """What a thing, place, character or style looks like. The picture is only a free one, and never of a real person."""
    if name in _found:
        return _found[name]
    pages = _search(name)
    page = _about(name, pages)
    if page and _WORK.search(page['about']) and not _is_figure(page):
        page = _figure(name, pages) or page
    source = page or (pages[0] if pages else None)
    if source is None:
        return None
    try:
        whole = source.get('whole') or _whole(source['title'])['intro'] or source['intro']
    except InternetError:
        whole = source['intro']
    facts = visible_facts(whole, '' if page else name)
    if not facts:
        return None
    picture = page and not page['person'] and page['picture']
    found = {'name': name, 'title': source['title'], 'facts': facts, 'url': f'https://en.wikipedia.org/wiki/{urllib.parse.quote(source["title"].replace(" ", "_"))}',
             'source': 'Wikipedia', 'picture': picture or None, 'thumbnail': page['thumbnail'] if picture else None}
    if len(_found) < 500:
        _found[name] = found
    return found


def look_up_all(names: list[str], seconds: float = 10, stopped=lambda: False) -> list[dict]:
    """All at the same time. What takes too long or fails is left out, a picture must not wait for the internet."""
    def one(name):
        try:
            return look_up(name)
        except Exception as e:  # whatever it is, it must not cost the picture
            print(f'[Internet] {name}: {e if isinstance(e, InternetError) else f"unexpected answer ({type(e).__name__})"}')
    pool = concurrent.futures.ThreadPoolExecutor(max(1, len(names)))
    jobs = [pool.submit(one, name) for name in names]
    end = time.monotonic() + seconds
    while concurrent.futures.wait(jobs, timeout=0.1).not_done and time.monotonic() < end and not stopped():
        pass
    pool.shutdown(wait=False, cancel_futures=True)
    found = [job.result() for job in jobs if job.done() and not job.cancelled()]
    return [x for x in found if x]


# ---------- example pictures ----------

def _asks_for_a_person(query: str) -> bool:
    """Also "messi" and "photo of Lionel Messi". But "van Gogh sunflowers" asks for paintings, so people from long ago only count alone."""
    pages, words = _search(query), _plain(query).split()
    meant = _about(query, pages)
    if meant and meant['person'] or pages and pages[0]['recent'] and any(len(x) > 3 and x in words for x in _bare(pages[0]['title']).split()):
        return True
    names = [' '.join(words[i:i + count]).title() for count in (3, 2, 1) for i in range(len(words) - count + 1)][:50]  # more are not answered
    found = _json(WIKIPEDIA, action='query', format='json', formatversion=2, redirects=1, titles='|'.join(names), prop='pageprops|categories', ppprop='wikibase-shortdesc',
                  clcategories='Category:Living people', cllimit=50).get('query') or {}
    return any(_life(x)['recent'] for x in found.get('pages') or [])


def find_pictures(query: str, page: int = 1) -> list[dict]:
    """Openly licensed pictures that may be changed. Not for the faces of real people."""
    query = ' '.join((query or '').split())[:120]
    if not query:
        raise InternetError('Write what the pictures should show.')
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        search = pool.submit(_json, OPENVERSE, q=query, page=page, page_size=12, license_type='modification')
        person = pool.submit(_asks_for_a_person, query)
        if person.result():  # when this check does not answer, there are no pictures either
            raise InternetError('Pictures of real people are not used as examples. Describe the kind of person you want instead.')
        found = search.result().get('results') or []
    pictures = []
    for x in found:
        if isinstance(x, dict) and all(isinstance(x.get(key), str) and x[key].startswith('https://') for key in ('url', 'thumbnail')):
            licence = f'{x.get("license") or ""} {x.get("license_version") or ""}'.strip().upper()
            pictures.append({'title': str(x.get('title') or 'Untitled')[:120], 'url': x['url'], 'thumbnail': x['thumbnail'], 'by': str(x.get('creator') or 'unknown')[:80],
                             'licence': licence if licence.startswith(('CC0', 'PDM')) else f'CC {licence}', 'page': x.get('foreign_landing_url') or x['url']})
    if not pictures:
        raise InternetError('No free pictures were found. Try fewer or simpler words.')
    return pictures


def _picture(content: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(content), formats=('JPEG', 'PNG', 'WEBP', 'GIF')) as image:
            if image.width * image.height > PICTURE_PIXELS:
                raise InternetError('This picture is too large.')
            image.draft('RGB', (2048, 2048))
            image = ImageOps.exif_transpose(image)
            if image.mode in ('RGBA', 'LA', 'P'):  # what is transparent becomes white, not black
                image = Image.alpha_composite(Image.new('RGBA', image.size, 'white'), image.convert('RGBA'))
            image = image.convert('RGB')
            image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            return np.array(image)
    except InternetError:
        raise
    except Exception:  # broken files raise almost anything
        raise InternetError('This is not a picture that can be used. JPG, PNG and WebP work.')


def get_picture(address: str) -> np.ndarray:
    return _picture(fetch(address, PICTURE_LIMIT, 20)[0])


# ---------- links ----------

class _Page(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.facts, self.pictures, self.title, self._in_title = {}, [], '', False

    def handle_starttag(self, tag, attributes):
        values = {name: value or '' for name, value in attributes}
        if tag == 'title':
            self._in_title = True
        elif tag == 'meta':
            self.facts.setdefault((values.get('property') or values.get('name') or '').lower(), values.get('content', ''))
        elif tag == 'img' and len(self.pictures) < 40:
            self.pictures.append(values.get('src') or values.get('data-src') or '')

    def handle_endtag(self, tag):
        self._in_title = self._in_title and tag != 'title'

    def handle_data(self, data):
        if self._in_title:
            self.title += data


def is_link(text: str) -> bool:
    return re.match(r'(https?://\S+|[\w-]+(\.[\w-]+)*\.[a-z]{2,}(/\S*)?)$', text.strip(), re.IGNORECASE) is not None


def _letters(text: str) -> str:
    return re.sub(r'\W', '', text).lower()


def open_link(address: str) -> dict:
    """A picture, or from a web page its main picture and what it is about: {'picture': array or None, 'title': ..., 'about': ..., 'url': ...}."""
    address = (address or '').strip()
    if not address:
        raise InternetError('Paste a link first.')
    if '://' not in address:
        address = f'https://{address}'
    content, kind, final = fetch(address, PICTURE_LIMIT, 20)
    if not (kind in ('text/html', 'application/xhtml+xml') or content[:200].lstrip().lower().startswith((b'<!doctype html', b'<html'))):
        return {'picture': _picture(content), 'title': '', 'about': '', 'url': final}
    page = _Page()
    with contextlib.suppress(ValueError, AssertionError):  # a broken page: what was read until there may be enough
        page.feed(content[:PAGE_LIMIT].decode('utf-8', 'replace'))
    facts, picture = page.facts, None
    first = [facts.get(name) for name in ('og:image:secure_url', 'og:image', 'twitter:image')]
    for source in dict.fromkeys([x for x in first + page.pictures if x and not x.startswith('data:')][:4]):
        try:
            found = get_picture(urllib.parse.urljoin(final, source))
        except ValueError:  # an InternetError, or an address that is none
            continue
        if min(found.shape[:2]) >= 200:  # not an icon
            picture = found
            break
    clean = lambda text, most: ' '.join((text or '').split())[:most]
    title, about = clean(facts.get('og:title') or page.title, 160), clean(facts.get('og:description') or facts.get('description'), 400)
    text, _, site = title.rpartition(max(re.findall(r'\s[-–—|·]\s', title), key=title.rfind, default='\0'))
    if text and _letters(site) and _letters(site) in _letters(urllib.parse.urlsplit(final).hostname):
        title = text.strip()  # "Dhaka topi - Wikipedia"
    if picture is None and not title and not about:
        raise InternetError('Nothing that can be used was found behind this link.')
    return {'picture': picture, 'title': title, 'about': about, 'url': final}


# ---------- what is popular now ----------

_PERSON = re.compile(r'\((born|b\.)\s|\(\d{4}\s?[–-]|\b(actor|actress|singer|rapper|politician|footballer|player|president|minister|criminal|murder|killer|deaths?|killed|attack|shooting)\b', re.IGNORECASE)


def popular(topic: str) -> list[str]:
    """Short notes for new ideas: about a topic, or what many people read about today."""
    topic = ' '.join((topic or '').split())[:80]
    if topic:
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(_json, OPENVERSE, q=topic, page_size=20), pool.submit(_search, topic)]
            answers = []
            for job in jobs:
                try:
                    answers.append(job.result())
                except InternetError as e:
                    problem = e
                    answers.append(None)
        if answers == [None, None]:
            raise problem
        pictures, pages = (answers[0] or {}).get('results') or [], answers[1] or []
        notes = [f'{x["title"]}: {(_sentences(x["intro"]) or [""])[0][:160]}' for x in pages if not x['person']] + [str(x.get('title') or '') for x in pictures[:12]]
        tags = [str(tag.get('name')) for x in pictures for tag in x.get('tags') or []]
        often = sorted({x for x in tags if 3 < len(x) < 25 and _plain(x) != _plain(topic)}, key=lambda x: (-tags.count(x), x))[:14]
        notes += [', '.join(often)] if often else []
    else:
        day = datetime.datetime.now(datetime.timezone.utc).date() - datetime.timedelta(days=1)
        news = _json(f'https://en.wikipedia.org/api/rest_v1/feed/featured/{day:%Y/%m/%d}')
        notes = [f'{x.get("normalizedtitle")}: {x.get("description")}' for x in (news.get('mostread') or {}).get('articles') or [] if x.get('description')]
        notes += [str(((news.get('image') or {}).get('description') or {}).get('text') or '')[:200]]
    notes = [' '.join(x.split()) for x in notes if x and x.strip() and not _PERSON.search(x)]
    if not notes:
        raise InternetError('Nothing was found for this topic. Try another word.')
    return list(dict.fromkeys(notes))[:20]
