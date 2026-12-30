"""Changing a picture: who does it, what stays exactly the same, and what the worker hands to the reader."""
import random
import types
import unittest
from unittest import mock

import numpy as np

import modules.flags as flags
from modules import sentence_engine, sentence_models as m, studio, understanding as u
from tests.test_sentence_models import SDXL, job, picture, task
from tests.test_studio_run import RunCase

rng = np.random.default_rng(3)


def scene(width=640, height=480):
    """Something with edges, soft parts and grain, like a photo."""
    y, x = np.mgrid[0:height, 0:width]
    base = np.stack([80 + 60 * np.sin(x / 40), 90 + 50 * np.cos(y / 30), 120 + 40 * np.sin((x + y) / 70)], axis=2)
    base[height // 3:height // 2, width // 3:width // 2] = (200, 180, 40)
    return np.clip(base + rng.normal(0, 4, base.shape), 0, 255).astype(np.uint8)


def redrawn(image, strength=4):
    """What comes back when a model has drawn the same picture again: everything is a little different."""
    return np.clip(image.astype(float) + rng.normal(0, strength, image.shape) + 2, 0, 255).astype(np.uint8)


def painted(shape, left, top, right, bottom):
    mask = np.zeros((*shape[:2], 3), np.uint8)
    mask[top:bottom, left:right] = 255
    return mask


class TestTheRestStays(unittest.TestCase):
    def test_only_the_changed_part_is_taken(self):
        before = scene()
        after = redrawn(before)
        after[100:200, 400:520] = (220, 20, 20)
        result, share = m.keep_unchanged(before, after)
        far = np.ones(before.shape[:2], bool)
        far[60:240, 360:560] = False
        self.assertTrue(np.array_equal(result[far], before[far]))
        self.assertTrue(np.array_equal(result[110:190, 410:510], after[110:190, 410:510]))
        self.assertTrue(0.03 < share < 0.06, share)

    def test_something_small_is_a_change_and_the_rest_stays(self):
        before = scene(1024, 1024)
        for size in (24, 40):
            after = redrawn(before)
            after[500:500 + size, 300:300 + size] = (20, 20, 250)
            result, share = m.keep_unchanged(before, after)
            self.assertGreater(share, 0, size)
            self.assertTrue(np.array_equal(result[:400], before[:400]))
            self.assertTrue(np.array_equal(result[508:512, 308:312], after[508:512, 308:312]))

    def test_a_picture_that_was_only_drawn_again_did_not_change(self):
        before = scene()
        for strength in (0, 2, 5, 8):
            self.assertLess(m.keep_unchanged(before, redrawn(before, strength))[1], m.NOTHING, strength)

    def test_a_change_of_the_whole_picture_is_taken_as_it_is(self):
        before = scene()
        evening = (before * 0.5).astype(np.uint8)
        result, share = m.keep_unchanged(before, evening)
        self.assertGreater(share, m.EVERYTHING)
        self.assertTrue(np.array_equal(result, evening))

    def test_property_every_pixel_is_between_before_and_after(self):
        chance = random.Random(5)
        before = scene(320, 240)
        for _ in range(25):
            after = redrawn(before)
            left, top = chance.randint(0, 250), chance.randint(0, 180)
            after[top:top + chance.randint(5, 60), left:left + chance.randint(5, 70)] = [chance.randint(0, 255) for _ in range(3)]
            result, _ = m.keep_unchanged(before, after)
            self.assertTrue(np.all((result >= np.minimum(before, after)) & (result <= np.maximum(before, after))))


class TestPaintedPart(unittest.TestCase):
    def test_outside_every_pixel_stays(self):
        chance = random.Random(6)
        before = scene()
        for _ in range(40):
            left, top = chance.randint(0, 600), chance.randint(0, 440)
            mask = painted(before.shape, left, top, left + chance.randint(1, 300), top + chance.randint(1, 300))[:, :, 0] > 127
            box = m.painted_box(mask)
            width, height = m.fitted(box[2] - box[0], box[3] - box[1])
            result = m.blend_painted(before, np.full((height, width, 3), 255, np.uint8), mask, box)
            self.assertEqual(result.shape, before.shape)
            self.assertTrue(np.array_equal(result[~mask], before[~mask]))
            self.assertFalse(np.array_equal(result[mask], before[mask]))

    def test_the_middle_of_the_area_is_completely_new(self):
        before = scene()
        mask = painted(before.shape, 200, 100, 400, 300)[:, :, 0] > 127
        result = m.blend_painted(before, np.zeros((64, 64, 3), np.uint8), mask, m.painted_box(mask))
        self.assertEqual(int(result[140:260, 240:360].max()), 0)

    def test_the_model_sees_the_surroundings_but_never_more_than_the_picture(self):
        for width, height, area in ((640, 480, (0, 0, 640, 480)), (640, 480, (0, 0, 1, 1)), (640, 480, (639, 479, 640, 480)), (3000, 200, (1500, 50, 1600, 60)), (8, 8, (3, 3, 4, 4))):
            mask = painted((height, width), *area)[:, :, 0] > 127
            left, top, right, bottom = m.painted_box(mask)
            self.assertTrue(0 <= left <= area[0] and area[2] <= right <= width and 0 <= top <= area[1] and area[3] <= bottom <= height, (width, height, area))
            self.assertTrue(right - left > area[2] - area[0] or right - left == width)

    def test_an_area_at_the_edge_of_the_picture_is_new_up_to_the_edge(self):
        before = scene()
        mask = painted(before.shape, 0, 0, 640, 200)[:, :, 0] > 127
        result = m.blend_painted(before, np.zeros((64, 64, 3), np.uint8), mask, m.painted_box(mask))
        self.assertEqual(int(result[0].max()), 0)


class TestPlan(unittest.TestCase):
    def change(self, **values):
        slots = {x: [] for x in flags.ip_list} | {flags.cn_ip: [[picture(1152, 896, 90), 0.5, 0.6]]}
        return m.Plan(task(**dict(input_image_checkbox=True, current_tab='ip', change=True, cn_tasks=slots) | values))

    def test_keep_is_only_done_when_asked(self):
        plan = self.change(keep=True)
        new = picture(1152, 896, 92)
        self.assertEqual(plan.finished(new)[1], False)
        self.assertEqual(self.change(keep=False).finished(new), (new, True))

    def test_a_new_picture_is_never_compared(self):
        plan = m.Plan(task(m.Z_IMAGE))
        new = picture(1152, 896)
        self.assertIs(plan.finished(new)[0], new)
        self.assertTrue(plan.finished(new)[1])

    def edit(self, image, mask):
        return m.Plan(task(input_image_checkbox=True, current_tab='inpaint', change=True, inpaint_input_image={'image': image, 'mask': mask}))

    def test_a_painted_part_keeps_the_size_of_the_picture(self):
        image = scene(900, 500)
        plan = self.edit(image, painted(image.shape, 100, 100, 180, 160))
        self.assertEqual(plan.pictures[0].size, (plan.width, plan.height))
        result, changed = plan.finished(np.full((plan.height, plan.width, 3), 255, np.uint8))
        self.assertEqual((result.shape, changed), (image.shape, True))
        self.assertTrue(np.array_equal(result[:, 300:], image[:, 300:]))
        self.assertFalse(plan.finished(np.asarray(plan.pictures[0]))[1])

    def test_a_small_painted_part_can_change_too(self):
        image = scene(1152, 896)
        plan = self.edit(image, painted(image.shape, 500, 400, 530, 430))
        self.assertTrue(plan.finished(np.full((plan.height, plan.width, 3), 255, np.uint8))[1])

    def test_a_canvas_with_transparency(self):
        image = np.dstack([scene(300, 200), np.full((200, 300), 255, np.uint8)])
        plan = self.edit(image, np.dstack([painted(image.shape, 10, 10, 60, 60), np.full((200, 300), 255, np.uint8)]))
        self.assertEqual(plan.finished(np.zeros((plan.height, plan.width, 3), np.uint8))[0].shape, (200, 300, 3))


class TestWhoChanges(unittest.TestCase):
    def test_editing_a_part_is_done_by_flux_and_erasing_by_sdxl(self):
        for model in m.NAMES:
            values = job(base_model=model, inpaint_input_image={'image': 1}, **studio.action_overrides(studio.EDIT, None, picture(8, 8)))
            self.assertEqual(m.model_for(values, SDXL, change=True), m.FLUX)
            self.assertEqual(m.model_for(values, SDXL, change=False), SDXL)
        values = job(base_model='mine.safetensors', inpaint_input_image={'image': 1}, **studio.action_overrides(studio.EDIT, None, picture(8, 8)))
        self.assertEqual(m.model_for(values, SDXL, change=True), 'mine.safetensors')


class TestTasks(RunCase):
    def test_the_switches_reach_every_task(self):
        for action, change in ((None, False), (studio.CHANGE, True), (studio.EDIT, True), (studio.ERASE, False), (studio.VARIATIONS, False)):
            one, two = self.tasks('a', 'b', action=action, understand=True, internet=True, about='a cat', keep=True)
            for task_ in (one, two):
                self.assertEqual((task_.change, task_.understand, task_.internet, task_.about, task_.keep), (change, True, True, 'a cat', True))
        one, = self.tasks('a')
        self.assertEqual((one.understand, one.internet), (False, False))

    def test_the_own_words_and_what_was_understood_go_along(self):
        found = u.Understood('rato topi', 'A red hat lies on a table.', 'A red hat.')
        one, = self.tasks('A red hat lies on a table.', action=studio.UPSCALE, own_words='rato topi', reading=found)
        self.assertEqual((one.own_words, one.reading), ('rato topi', found))


class TestReadWords(unittest.TestCase):
    def setUp(self):
        u._known.clear()
        u._drawable.clear()
        self.asked = []

    def read(self, prompt, answer='WISH: Make the hat red.\nNAMES: none', part=False, **values):
        def write(model, system, text, length, stopped=None, *_):
            self.asked.append((model, system, text))
            if isinstance(answer, Exception):
                raise answer
            return answer if 'WISH' in system else 'A description.'
        values = types.SimpleNamespace(**dict(change=False, understand=True, internet=False, about='', cast=[], again=None, reading=None, negative_prompt='', style_selections=studio.look_styles('Photo')) | values)
        with mock.patch.object(sentence_engine, 'write', write):
            return u.read_words(values, prompt, m.FLUX, part=part)

    def test_switched_off_the_words_stay_byte_for_byte(self):
        for words in ('ek  kukur,\nrato', 'x "Hi"', ''):
            self.assertEqual(self.read(words, understand=False).text, words)
        self.assertEqual(self.asked, [])

    def test_the_reader_does_not_see_what_was_added_by_the_page(self):
        found = self.read(f'hat red make. {u.KEEP}', change=True)
        self.assertEqual(found.text, 'Make the hat red.')
        self.assertNotIn('Keep everything', self.asked[0][2])
        self.read('fox <lora:thing:0.5>')
        self.assertNotIn('lora', self.asked[-1][2])

    def test_a_reader_that_fails_does_not_cost_the_picture(self):
        found = self.read('ek kukur', sentence_engine.EngineError('no'))
        self.assertEqual(found.text, 'ek kukur')
        self.assertIn('own words', found.note)

    def test_what_a_picture_shows_after_changes(self):
        first = self.read('ek kukur', 'WISH: A dog on a hill.\nNAMES: none')
        self.assertEqual(u.shows(first, 'ek kukur'), 'A dog on a hill.')
        second = self.read('sham banau', 'WISH: Make it evening.\nNAMES: none', change=True, about=u.shows(first, ''))
        self.assertEqual(u.shows(second, 'sham banau'), 'A dog on a hill. Make it evening.')
        third = self.read('hat', 'WISH: A red hat.\nNAMES: none', change=True, about=u.shows(second, ''))
        self.assertEqual(u.shows(third, 'hat'), 'A dog on a hill. Make it evening. A red hat.')
        self.assertEqual(u.shows(None, 'saved'), 'saved')
        self.assertEqual(u.shows(u.Understood('old words', 'My corrected text'), 'x'), 'My corrected text')
        self.assertEqual(u.shows(self.read('ek kukur', understand=False), 'x'), 'ek kukur')

    def test_a_painted_part_is_read_without_the_rest_of_the_picture(self):
        values = dict(change=True, about='a dog on a hill')
        self.read('rato topi', **values)
        self.assertIn('a dog on a hill', self.asked[-1][2])
        self.assertEqual(self.read('rato topi', part=True, **values).about, 'a dog on a hill')
        self.assertNotIn('a dog on a hill', self.asked[-1][2])

    def test_the_next_picture_of_the_same_task_is_not_read_again(self):
        first = self.read('ek kukur', sentence_engine.EngineError('no'))
        self.assertIs(self.read('ek kukur', reading=first), first)
        self.assertEqual(len(self.asked), 1)
        self.read('dui kukur', reading=first)
        self.assertGreater(len(self.asked), 1)

    def test_what_is_needed_to_make_a_change_again_stays_with_it(self):
        again = ([np.zeros((2, 2))], np.zeros((2, 2)), {})
        found = self.read('hat red make', change=True, again=again)
        self.assertIs(found.again, again)
        self.assertEqual(found, self.read('hat red make', change=True, again=None))  # pictures are not compared
        self.assertTrue(all(x.again is None for x in u._known.values()))

    def test_no_writing_is_decided_by_the_words_of_the_user(self):
        for words, told in (('kukur', True), ('kukur "Open"', False), ('kukur “Open”', False)):
            self.read(words, negative_prompt='text, watermark')
            self.assertEqual(u.NO_WRITING in self.asked[-1][2], told, words)
            text = m.written('A sign says "Hello".', 'Natural', [], [], 'text, watermark', None, words=words)
            self.assertEqual(u.NO_WRITING in text, told, words)

    def test_stop_goes_through(self):
        with self.assertRaises(sentence_engine.Stopped):
            self.read('ek kukur', sentence_engine.Stopped())

    def test_what_flux_is_told_at_the_end(self):
        change, new = types.SimpleNamespace(change=True), types.SimpleNamespace(change=False)
        self.assertEqual(u.ending(new, False, False), '')
        self.assertEqual(u.ending(new, False, True), '')
        self.assertEqual(u.ending(change, False, False), '')
        self.assertEqual(u.ending(change, False, True), u.KEEP)
        self.assertEqual(u.ending(change, True, False), f'Do this in the middle of the picture. {u.KEEP}')


class TestOnlyEnglish(unittest.TestCase):
    def translate(self, prompt, answer='A red hat.', ready=True, understand=True):
        values, asked = types.SimpleNamespace(prompt=prompt, understand=understand, problem=None, reading=None, own_words=None, change=False, about='', cast=[], again=None,
                                              inpaint_additional_prompt=f'{prompt}', enhance_ctrls=[['face', f'{prompt}, detailed face'], ['hand', 'my own words']]), []

        def write(*args):
            asked.append(args)
            if isinstance(answer, Exception):
                raise answer
            return answer
        with mock.patch.object(sentence_engine, 'write', write), mock.patch.object(sentence_engine, 'ready', lambda model: ready):
            u.translate_for_sdxl(values)
        return values, asked

    def setUp(self):
        u._known.clear()

    def test_the_words_are_translated_everywhere_and_the_own_ones_are_saved(self):
        values, _ = self.translate('रातो टोपी')
        self.assertEqual((values.own_words, values.inpaint_additional_prompt), ('रातो टोपी', 'A red hat.'))
        self.assertEqual([x[1] for x in values.enhance_ctrls], ['A red hat., detailed face', 'my own words'])

    def test_the_same_words_are_translated_once(self):  # every time costs changing the engine twice
        self.assertEqual([len(self.translate('रातो टोपी')[1]) for _ in range(3)], [1, 0, 0])

    def test_other_letters_become_english_and_loras_stay(self):
        values, _ = self.translate('रातो टोपी <lora:thing:0.5>')
        self.assertEqual(values.prompt, 'A red hat. <lora:thing:0.5>')
        self.assertEqual(values.reading.text, 'A red hat.')

    def test_latin_letters_are_left_alone(self):
        for words, understand in (('a red hat', True), ('Café', True), ('', True), ('रातो टोपी', False)):
            values, asked = self.translate(words, understand=understand)
            self.assertEqual((values.prompt, asked, values.problem), (words, [], None))

    def test_when_it_does_not_work_the_words_stay_and_it_is_said(self):
        for more in (dict(ready=False), dict(answer=''), dict(answer=sentence_engine.EngineError('no'))):
            values, _ = self.translate('रातो टोपी', **more)
            self.assertEqual(values.prompt, 'रातो टोपी')
            self.assertIn('SDXL', values.problem)
