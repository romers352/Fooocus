import random
import unittest

from modules import understanding as u


class Reader:
    """Stands in for the language model: answers the first question with `read`, the second with `described`."""

    def __init__(self, read='WISH: A red cat.\nNAMES: none', described='A red cat sits on a wall.'):
        self.read, self.described, self.asked = read, described, []

    def __call__(self, system, text, length):
        self.asked.append((system, text))
        return self.read if system in (u.READ, u.READ_CHANGE) else self.described


FACT = {'name': 'haku patasi', 'title': 'Haku Patasi', 'facts': 'A black sari with a red border.', 'url': 'https://en.wikipedia.org/wiki/Haku', 'source': 'Wikipedia', 'picture': None, 'thumbnail': None}


class Case(unittest.TestCase):
    def setUp(self):
        u._known.clear()
        u._drawable.clear()


class TestReading(Case):
    def test_the_answer_is_found_whatever_is_around_it(self):
        for answer in ('WISH: Two cats.\nNAMES: Tihar', '**WISH:** Two cats.\n**NAMES:** Tihar', 'Sure!\n\n- wish: Two cats.\n- names: Tihar.', 'NAMES: Tihar\nWISH: Two\ncats.', 'WISH：Two cats.\nNAMES：Tihar'):
            self.assertEqual(u.read_answer(answer), ('Two cats.', ['Tihar']), answer)

    def test_useless_answers(self):
        for answer in ('', None, 'I am sorry, I cannot help with that.', 'WISH:', 'WISH:   \nNAMES: Tihar', '\n\n'):
            self.assertEqual(u.read_answer(answer)[0], '', answer)

    def test_no_names(self):
        for text in ('none', 'None.', 'n/a', '', ' - ', 'No names', '"none"'):
            self.assertEqual(u.read_answer(f'WISH: A cat.\nNAMES: {text}')[1], [], text)

    def test_text_on_a_sign_is_not_looked_up(self):
        self.assertEqual(u.read_answer('WISH: A shop with a sign "Ramen" and Totoro.\nNAMES: Ramen; Totoro (My Neighbor Totoro)')[1], ['Totoro (My Neighbor Totoro)'])

    def test_the_same_thing_is_looked_up_once_and_there_is_a_limit(self):
        self.assertEqual(u.read_answer('WISH: x y\nNAMES: Elsa (Frozen, 2013); Frozen; Elsa (Frozen, 2013)')[1], ['Elsa (Frozen, 2013)'])
        self.assertEqual(len(u.read_answer('WISH: x y\nNAMES: ' + '; '.join(f'Name{i}x' for i in range(50)))[1]), u.MAX_NAMES)


class TestNothingGetsLost(Case):
    def test_quotes_of_every_kind(self):
        self.assertEqual(u.quoted('a 24" monitor next to a 32" tv, and a sign "Route 66"'), ['Route 66'])
        for text in ('a sign "Open now"', 'a sign “Open now”', 'a sign „Open now“', 'a sign «Open now»', 'a sign 「Open now」', "a sign 'Open now'", 'a sign ‘Open now’'):
            self.assertEqual(u.quoted(text), ['Open now'], text)
        self.assertEqual(u.quoted("the dog's ball and the cats' bed, don't ask"), [])

    def test_numbers(self):
        self.assertEqual(u.forgotten('Three dogs run.', '3 dogs run'), [])
        self.assertEqual(u.forgotten('Two dogs run.', '3 dogs run'), ['3'])
        self.assertEqual(u.forgotten('20 dogs run.', 'two dogs run'), ['2'])

    def test_other_forms_of_a_word_count(self):
        self.assertEqual(u.forgotten('A woman is dancing with umbrellas.', 'A woman dances with an umbrella'), [])
        self.assertEqual(u.forgotten('A woman is dancing.', 'A woman dances with an umbrella'), ['umbrella'])

    def test_a_complete_description_stays_as_it_is(self):
        self.assertEqual(u.complete('Two red cats sit on a wall.', 'Two red cats on a wall.'), 'Two red cats sit on a wall.')

    def test_property_every_word_number_and_quote_of_the_request_is_in_the_text(self):
        rng = random.Random(7)
        things = 'cat dog lantern temple bicycle teacher violin mountain umbrella dragon'.split()
        for _ in range(300):
            count, thing, other = rng.randint(2, 12), rng.choice(things), rng.choice(things)
            sign = ''.join(rng.choice('abcDEF éनम!?&<') for _ in range(rng.randint(1, 12))).strip() or 'x'
            wish = f'{count} {rng.choice(["red", "blue"])} {thing}s left of a {other} and a sign'
            description = ' '.join(rng.sample(f'A sunny day with {thing}s and a {other} in warm light'.split(), 6))
            text = u.complete(description, wish, f'{wish} "{sign}"')
            self.assertEqual(u.forgotten(text, wish), [], text)
            self.assertIn(' '.join(sign.split()), text)


class TestUnderstand(Case):
    def test_the_description_is_drawn_and_the_request_is_kept_for_the_page(self):
        found = u.understand('rato biralo', Reader())
        self.assertEqual((found.words, found.wish, found.text, found.facts, found.note), ('rato biralo', 'A red cat.', 'A red cat sits on a wall.', [], ''))

    def test_facts_reach_the_description(self):
        reader, asked = Reader('WISH: A woman in haku patasi.\nNAMES: haku patasi', 'A woman wears haku patasi, a black sari with a red border.'), []
        found = u.understand('haku patasi lagayeko mahila', reader, lambda names: asked.append(names) or [FACT])
        self.assertEqual(asked, [['haku patasi']])
        self.assertIn('A black sari with a red border.', reader.asked[1][1])
        self.assertEqual(found.facts, [FACT])

    def test_internet_off_asks_nothing(self):
        found = u.understand('x haku patasi', Reader('WISH: A woman in haku patasi.\nNAMES: haku patasi', 'A woman in haku patasi.'), None)
        self.assertEqual((found.facts, found.note), ([], ''))

    def test_nothing_found_is_said_and_tried_again_the_next_time(self):
        reader = Reader('WISH: A Zorblax.\nNAMES: Zorblax', 'A Zorblax stands there.')
        self.assertIn('Zorblax', u.understand('zorblax', reader, lambda names: []).note)
        asked = []
        u.understand('zorblax', reader, lambda names: asked.append(1) or [])
        self.assertEqual(asked, [1])

    def test_the_same_words_are_read_once(self):
        reader = Reader()
        first = u.understand('a red  cat', reader)
        count = len(reader.asked)
        self.assertIs(u.understand(' a red cat ', reader), first)
        self.assertEqual(len(reader.asked), count)
        u.understand('a red cat', reader, look='A pencil drawing.')
        self.assertGreater(len(reader.asked), count)

    def test_a_finished_or_corrected_text_is_drawn_as_it_is(self):
        reader = Reader()
        text = u.understand('red cat', reader).text
        count = len(reader.asked)
        self.assertEqual(u.understand(text, reader).text, text)
        u.draw_exactly('My own words, चित्र')
        self.assertEqual(u.understand('My own words, चित्र', reader).text, 'My own words, चित्र')
        self.assertEqual(len(reader.asked), count)

    def test_nonsense_from_the_reader_means_the_own_words(self):
        for answer in ('', 'I cannot do that.', '???'):
            found = u.understand('a "Hi" cat', Reader(answer))
            self.assertEqual(found.text, 'a "Hi" cat')
            self.assertTrue(found.note)

    def test_an_empty_description_means_the_request(self):
        self.assertEqual(u.understand('red cat', Reader(described='')).text, 'A red cat.')

    def test_nothing_to_understand(self):
        reader = Reader()
        for words in ('', '   ', '123', '!!!', '\U0001F408', None):
            self.assertEqual(u.understand(words, reader).text, words)
        self.assertEqual(reader.asked, [])

    def test_a_change_is_a_command_and_needs_only_one_question(self):
        reader = Reader('WISH: Change the jacket to red.\nNAMES: none')
        self.assertEqual(u.understand('jaket red make', reader, change=True, about='A man in a park').text, 'Change the jacket to red.')
        self.assertEqual([x for x, _ in reader.asked], [u.READ_CHANGE])
        self.assertIn('A man in a park', reader.asked[0][1])

    def test_very_long_words_are_cut_for_the_reader_only(self):
        reader = Reader()
        found = u.understand('cat ' * 5000 + 'and a dragon', reader)
        self.assertLess(len(reader.asked[0][1]), u.MAX_WORDS + 10)
        self.assertEqual(found.words, 'cat ' * 5000 + 'and a dragon')
        self.assertTrue(found.text.endswith('and a dragon'))

    def test_long_requests_get_room_for_the_answer_and_a_cut_answer_loses_nothing(self):
        lengths, words = [], ' '.join(f'item{i}' for i in range(400))

        def reader(system, text, length):
            lengths.append(length)
            return 'WISH: ' + ' '.join(words.split()[:190]) if system == u.READ else 'Many items.'
        text = u.understand(words, reader).text
        self.assertEqual([x for x in words.split() if x not in u._words(text)], [])
        self.assertGreater(lengths[0], 1000)

    def test_what_the_request_already_lost_comes_back(self):
        for words, wish, missing in (('5 cats 3 dogs hill play', 'Cats and three dogs play on a hill.', '5 cats'), ('a red cat, a blue dog and a kite on a wall', 'A red cat and a blue dog on a wall.', 'kite'),
                                     ('५ biralo', 'Some cats.', '५')):
            self.assertIn(missing, u.understand(words, Reader(f'WISH: {wish}\nNAMES: none', 'A sunny day.')).text)

    def test_another_language_is_not_put_in_front(self):
        self.assertEqual(u.understand('euta rato biralo parkhal mathi', Reader()).text, 'A red cat sits on a wall.')

    def test_improve_gets_another_version_every_time(self):  # the button seemed dead when it was pressed again
        for words in ('red cat', 'A first version.'):
            u.understand('red cat', Reader(described='A first version of a red cat.'))
            u.draw_exactly('A first version.')
            found = u.understand(words, Reader(described='A second version of a red cat.'), new=True)
            self.assertIn('second version', found.text, words)

    def test_a_request_without_any_word_is_nonsense(self):
        found = u.understand('a red cat on a wall', Reader('WISH: ???\nNAMES: none', 'An empty room.'))
        self.assertEqual((found.text, found.note), ('a red cat on a wall', u.NOT_READ))

    def test_the_whole_request_is_not_a_name(self):  # it would be sent to Wikipedia
        self.assertEqual(u.read_answer('WISH: My friend in the garden.\nNAMES: my friend in the garden')[1], [])
        self.assertEqual(u.read_answer('WISH: x y\nNAMES: my friend who sits in the garden behind the house')[1], [])

    def test_the_reader_hears_that_no_writing_is_wanted(self):
        reader = Reader()
        u.understand('red cat', reader)
        u.understand('red cat', reader, writing=False)
        self.assertEqual([u.NO_WRITING in text for _, text in reader.asked], [False, False, False, True])

    def test_memory_does_not_grow_forever(self):
        for i in range(450):
            u.understand(f'cat number {i} x', Reader())
        self.assertLessEqual(len(u._known), 200)

    def test_clean(self):
        for answer in ('"A cat."', 'Description: A cat.', '**A cat.**', 'Here is the description:\nA cat.', ' A\n cat. '):
            self.assertEqual(u.clean(answer), 'A cat.')
        for text in ('A sign "Hi" and "Yo"', '"Hi" is on the sign, "Yo" too', '"Hi" and "Yo"', '"Hi", "Yo" and "Hey"'):
            self.assertEqual(u.clean(text), text)
            if not text.startswith('"'):
                self.assertEqual(u.clean(f'"{text}"'), text)
        self.assertEqual(u.clean('"Two friends, "नेपाल", in soft light."'), 'Two friends, "नेपाल", in soft light.')

    def test_other_scripts(self):
        for words, expected in (('रातो टोपी', True), ('红色的猫', True), ('Привет', True), ('Café in München, façade', False), ('a "red" cat 🐈', False), ('', False), (None, False)):
            self.assertEqual(u.needs_translation(words), expected, words)


class TestPage(Case):
    def test_everything_from_outside_is_harmless_on_the_page(self):
        bad = '<img src=x onerror=alert(1)>"\''
        fact = {'name': bad, 'title': bad, 'facts': bad, 'url': 'https://x.org/"><script>', 'source': bad, 'picture': f'https://x.org/{bad}', 'thumbnail': f'https://x.org/{bad}'}
        page = u.understood_html(u.Understood(bad, bad, bad, [fact], bad))
        self.assertNotIn('<img src=x', page)
        self.assertNotIn('<script', page)
        self.assertEqual(page.count('onerror='), page.count('onerror=alert(1)&gt;'))
        self.assertIn('noreferrer', page)
        self.assertIn('referrerpolicy="no-referrer"', page)

    def test_the_name_is_written_once(self):
        for facts in ('Elsa is a queen.', 'She is a queen.'):
            fact = {'name': 'Elsa', 'title': 'Elsa', 'facts': facts, 'url': 'https://x.org/', 'source': 'Wikipedia', 'picture': None, 'thumbnail': None}
            self.assertEqual(u.understood_html(u.Understood('w', 'w', 'w', [fact])).count('Elsa'), 1)

    def test_nothing_understood(self):
        self.assertEqual(u.understood_html(None), '')

    def test_with_the_internet_off_no_picture_is_loaded(self):
        fact = FACT | {'picture': 'https://x.org/a.png', 'thumbnail': 'https://x.org/b.png'}
        for on in (True, False):
            self.assertEqual('b.png' in u.understood_html(u.Understood('w', 'w', 'w', [fact]), pictures=on), on)
