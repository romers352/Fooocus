import os
import random
import re
import subprocess
import sys
import types
import unittest

import numpy as np

import modules.flags as flags
from modules import makers, projects, sentence_models as m, studio, studio_run
from tests.test_studio_run import INDEX, RunCase

SDXL = 'juggernautXL.safetensors'


def picture(width, height, shade=128):
    return np.full((height, width, 3), shade, np.uint8)


def job(**values):
    empty = dict(base_model=m.Z_IMAGE, input_image_checkbox=False, current_tab='uov', uov_input_image=None, uov_method=flags.disabled, inpaint_input_image=None, enhance_input_image=None)
    for slot in ('', '_1', '_2', '_3'):
        empty |= {f'ip_image{slot}': None, f'ip_type{slot}': flags.cn_ip}
    return (empty | values).get


def task(model=m.FLUX, **values):
    empty = dict(base_model_name=model, aspect_ratios_selection='1152×896 <span> ∣ 9:7</span>', overwrite_width=-1, overwrite_height=-1, input_image_checkbox=False, current_tab='uov',
                 uov_input_image=None, uov_method=flags.disabled, cn_tasks={x: [] for x in flags.ip_list}, references=[], change=False, keep=False)
    return types.SimpleNamespace(**(empty | values))


class TestWhoDraws(unittest.TestCase):
    def draws(self, action, option=None, model=m.Z_IMAGE, image=picture(64, 64)):
        overrides = studio.change_overrides([image]) if action == studio.CHANGE else studio.blend_overrides([image, image]) if action == studio.BLEND \
            else studio.action_overrides(action, option, image)
        return m.model_for(job(**({'base_model': model} | overrides)), SDXL)

    def test_an_sdxl_model_keeps_every_job(self):
        for action in (studio.VARIATIONS, studio.UPSCALE, studio.REFERENCE, studio.BLEND, studio.EXTEND, studio.FIX):
            self.assertEqual(self.draws(action, model='mine.safetensors'), 'mine.safetensors', action)

    def test_new_pictures_stay_with_the_chosen_model(self):
        for model in m.NAMES:
            self.assertEqual(m.model_for(job(base_model=model), SDXL), model)
            self.assertEqual(m.model_for(job(base_model=model, input_image_checkbox=True), SDXL), model)  # the tools are open but empty

    def test_a_change_with_words_is_always_done_by_flux(self):
        for model in (*m.NAMES, SDXL):
            self.assertEqual(self.draws(studio.CHANGE, model=model), m.FLUX)

    def test_whole_pictures_go_to_the_model_that_can_do_it(self):
        for model in m.NAMES:
            self.assertEqual(self.draws(studio.VARIATIONS, 'Subtle', model), m.Z_IMAGE)
            self.assertEqual(self.draws(studio.VARIATIONS, 'Strong', model), m.Z_IMAGE)
            self.assertEqual(self.draws(studio.REFERENCE, 'Look and content', model), m.FLUX)
            self.assertEqual(self.draws(studio.BLEND, None, model), m.FLUX)

    def test_everything_else_goes_to_sdxl(self):
        jobs = [(studio.UPSCALE, x) for x in studio.OPTIONS[studio.UPSCALE]] + [(studio.EXTEND, 'All sides'), (studio.REFERENCE, 'Outlines'), (studio.REFERENCE, 'Depth and shape')]
        for model in m.NAMES:
            for action, option in jobs:
                self.assertEqual(self.draws(action, option, model), SDXL, (action, option))
            self.assertEqual(self.draws(studio.FIX, None, model), SDXL)
            for action in studio.PAINT_ACTIONS:
                self.assertEqual(m.model_for(job(base_model=model, inpaint_input_image={'image': 1}, **studio.action_overrides(action, None, picture(8, 8))), SDXL), SDXL)
            self.assertEqual(m.model_for(job(base_model=model), SDXL, seamless=True), SDXL)

    def test_one_outline_among_the_pictures_needs_sdxl(self):
        mixed = job(input_image_checkbox=True, current_tab='ip', ip_image=picture(8, 8), ip_image_2=picture(8, 8), ip_type_2=flags.cn_canny)
        self.assertEqual(m.model_for(mixed, SDXL), SDXL)
        unused = job(input_image_checkbox=True, current_tab='ip', ip_image=picture(8, 8), ip_type_2=flags.cn_canny)
        self.assertEqual(m.model_for(unused, SDXL), m.FLUX)

    def test_mixing_tools_needs_sdxl(self):
        paint = dict(input_image_checkbox=True, current_tab='ip', ip_image=picture(64, 64), mixing_image_prompt_and_inpaint=True)
        self.assertEqual(m.model_for(job(**paint, inpaint_input_image={'image': picture(64, 64)}), SDXL), SDXL)
        self.assertEqual(m.model_for(job(**paint), SDXL), SDXL)
        self.assertEqual(m.model_for(job(**paint | {'input_image_checkbox': False}), SDXL), m.Z_IMAGE)

    def test_settings_that_only_sdxl_has(self):
        self.assertTrue(makers.needs_sdxl('Sampler', makers.NOTHING))
        self.assertTrue(makers.needs_sdxl('Look', 'Sharpness'))
        self.assertFalse(makers.needs_sdxl('Look', makers.NOTHING))
        self.assertFalse(makers.needs_sdxl('Model', 'Sampler'))
        self.assertLessEqual(set(m.NAMES), set(makers.test_axes()['Model'][1]))


class TestText(unittest.TestCase):
    def test_the_natural_look_leaves_the_words_alone(self):
        for words in ('A red fox reads "News" at 9:30', 'eine Katze 🐈, [sitzt] (auf) dem Dach', 'x' * 5000, ''):
            self.assertEqual(m.written(words, 'Natural', studio.look_styles('Natural'), [], '', random.Random(1)), words)

    def test_unusual_words_arrive_as_they_are(self):
        for words in ('猫 \U0001f431 auf dem Dach', 'line one\nline two', 'x' * 5000, '100% {n} %s \\ "Open" <b>', 'a,b ,, c', '<lora:unfinished'):
            self.assertEqual(m.written(words, 'Natural', studio.look_styles('Natural'), [], '', random.Random(1)), words)

    def test_lora_tags_are_not_read_as_words(self):
        self.assertEqual(m.written('a fox <lora:my style:0.8>', 'Natural', [], [], '', None), 'a fox')
        self.assertEqual(m.written('<lora:a:1><lora:b:-.5> a fox', 'Clay', [], [], '', None), f"a fox. {m.LOOK_SENTENCES['Clay']}")

    def test_every_look_adds_its_sentence_after_the_words(self):
        self.assertEqual(set(m.LOOK_SENTENCES), set(studio.LOOKS))
        for look in studio.LOOKS:
            text = m.written('A fox.', look, studio.look_styles(look), [], '', random.Random(1))
            self.assertTrue(text.startswith('A fox.'), look)
            self.assertEqual(look == 'Natural', text == 'A fox.', look)
            self.assertNotIn('{prompt}', text)

    def test_an_own_mix_of_styles_counts(self):
        text = m.written('a fox', None, ['Fooocus V2', 'SAI Anime', 'Random Style', 'no such style'], [], '', random.Random(1))
        self.assertIn('a fox', text)
        self.assertIn('anime', text)
        self.assertNotIn('{prompt}', text)

    def test_no_writing_is_the_only_thing_it_can_be_told_to_avoid(self):
        avoid = studio.build_negative_prompt('', ['Text and logos'])
        self.assertIn('no writing', m.written('a street', 'Natural', [], [], avoid, None))
        self.assertNotIn('no writing', m.written('a sign with "Open"', 'Natural', [], [], avoid, None))
        self.assertEqual(m.written('a street', 'Natural', [], [], 'blurry, texture', None), 'a street')

    def test_a_change_needs_words(self):
        for empty in (None, '', ' \n\t '):
            with self.assertRaisesRegex(studio.StudioError, 'what should change'):
                studio.change_prompt(empty, None)

    def test_the_rest_stays_the_same_unless_told_otherwise(self):
        keep, free, together = studio.OPTIONS[studio.CHANGE]
        self.assertEqual(studio.change_prompt(' make it\nwinter ', keep), 'make it winter. Keep everything else the same.')
        self.assertEqual(studio.change_prompt('Winter!', None), 'Winter! Keep everything else the same.')
        for option in (free, together):
            self.assertEqual(studio.change_prompt('make it winter', option), 'make it winter')

    def test_the_own_words_cannot_change_the_page_or_the_recipe(self):
        words = '"}, "seed": 1, <script>alert(1)</script>'
        for graph in (m.z_image(words, 64, 64, 7), m.flux(words, 64, 64, 7), m.writer(m.FLUX, 'Read.', words, 7)):
            self.assertEqual(sum(words in str(value) for node in graph.values() for value in node['inputs'].values()), 1)
        self.assertNotIn('<script>', m.info_html(m.FLUX, '<script>'))


class TestSizes(unittest.TestCase):
    def test_any_picture_keeps_its_shape_and_gets_about_a_megapixel(self):
        chance = random.Random(4)
        sizes = [(chance.randint(30, 6000), chance.randint(30, 6000)) for _ in range(400)] + [(1, 1), (1024, 1024), (6000, 4000), (1152, 896)]
        for width, height in sizes:
            w, h = m.fitted(width, height)
            self.assertEqual((w % 16, h % 16), (0, 0))
            self.assertTrue(0.9 < w * h / m.PIXELS < 1.1, (width, height, w, h))
            ratio = min(max(width / height, 0.25), 4)
            self.assertLess(abs(w / h / ratio - 1), 0.02, (width, height, w, h))
        for size in ((1152, 896), (1024, 1024), (704, 1408), (1344, 768)):  # these fit already, before and after line up exactly
            self.assertEqual(m.fitted(*size), size)

    def test_extreme_shapes_do_not_break_it(self):
        self.assertEqual(m.fitted(16, 4000), (512, 2048))
        self.assertEqual(m.fitted(4000, 16), (2048, 512))

    def test_the_shape_from_the_page_is_used(self):
        self.assertEqual((m.Plan(task()).width, m.Plan(task()).height), (1152, 896))
        odd = m.Plan(task(overwrite_width=1001, overwrite_height=5))
        self.assertEqual((odd.width, odd.height), (1008, 256))


class TestPlan(unittest.TestCase):
    def pictures(self, *shades):
        return {flags.cn_ip: [[picture(1500, 1000, shade), 0.5, 0.6] for shade in shades], flags.cn_ip_face: []}

    def test_a_variation_starts_from_the_picture(self):
        plan = m.Plan(task(m.Z_IMAGE, input_image_checkbox=True, uov_input_image=picture(1000, 500), uov_method=flags.subtle_variation))
        self.assertEqual((plan.width, plan.height), m.fitted(1000, 500))
        graph = plan.recipe('fox', 3, ['a.png'])
        self.assertEqual((graph['before']['inputs']['image'], graph['draw']['inputs']['denoise']), ('a.png', 0.4))
        self.assertLess(0.4, m.VARIATION[flags.strong_variation])

    def test_a_variation_that_moved_to_flux_still_sees_its_picture(self):
        """A person from the project joins in, and only FLUX can look at both."""
        plan = m.Plan(task(input_image_checkbox=True, uov_input_image=picture(1000, 500), uov_method=flags.subtle_variation,
                           references=[(m.reference_note('Character', 'a woman'), picture(80, 80))]))
        self.assertEqual((len(plan.pictures), (plan.width, plan.height)), (2, m.fitted(1000, 500)))
        self.assertIn('image 1', plan.notes[0])
        self.assertTrue(plan.notes[1].startswith('Image 2 shows'))

    def test_a_new_picture_does_not_look_at_old_ones(self):
        plan = m.Plan(task(m.Z_IMAGE, uov_input_image=picture(10, 10), uov_method=flags.subtle_variation, cn_tasks=self.pictures(1)))  # the tools are closed
        self.assertEqual(plan.pictures, [])
        graph = plan.recipe('fox', 3, [])
        self.assertEqual((graph['draw']['inputs']['denoise'], graph['size']['class_type'], 'before' in graph), (1.0, 'EmptySD3LatentImage', False))

    def test_the_picture_that_changes_keeps_its_detail(self):
        plan = m.Plan(task(input_image_checkbox=True, current_tab='ip', change=True, cn_tasks=self.pictures(10, 20), overwrite_width=1248, overwrite_height=832))
        self.assertEqual(plan.pictures[0].size, m.fitted(1500, 1000))
        self.assertLess(plan.pictures[1].width, plan.pictures[0].width)
        self.assertEqual(plan.notes, [])  # only the user's words say what happens

    def test_people_from_the_project_come_after_the_given_pictures(self):
        people = [(m.reference_note('Character', 'Mia, red  hair'), picture(100, 200, x)) for x in range(5)]
        plan = m.Plan(task(input_image_checkbox=True, current_tab='ip', change=True, cn_tasks=self.pictures(10), references=people))
        self.assertEqual(len(plan.pictures), m.MAX_PICTURES)
        self.assertEqual([re.match(r'Image \d', x)[0] for x in plan.notes], ['Image 2', 'Image 3', 'Image 4'])
        self.assertIn('Mia, red hair', plan.notes[0])

    def test_every_picture_reaches_both_sides_of_the_recipe(self):
        graph = m.flux('x', 64, 64, 1, ['a.png', 'b.png'])
        for side in ('positive', 'negative'):
            seen, link = [], graph['guide']['inputs'][side]
            while graph[link[0]]['class_type'] == 'ReferenceLatent':
                node = graph[link[0]]['inputs']
                seen.append(graph[graph[node['latent'][0]]['inputs']['pixels'][0]]['inputs']['image'])
                link = node['conditioning']
            self.assertEqual(seen, ['b.png', 'a.png'], side)

    def test_every_connection_leads_to_a_part_that_exists(self):
        for graph in (m.z_image('x', 64, 64, 1), m.z_image('x', 64, 64, 1, 'a.png', 0.4), m.flux('x', 64, 64, 1), m.flux('x', 64, 64, 1, ['a', 'b', 'c', 'd']), m.writer(m.FLUX, 'Read.', 'x', 1)):
            for node in graph.values():
                for value in node['inputs'].values():
                    if isinstance(value, list):
                        self.assertIn(value[0], graph)
            self.assertIn('save', graph)

    def test_reading_keeps_the_drawing_model_in_memory(self):
        """What the engine finds in a job with the same settings, it does not throw away."""
        for model, drawn in ((m.Z_IMAGE, m.z_image('x', 64, 64, 1)), (m.FLUX, m.flux('x', 64, 64, 1))):
            read = m.writer(model, 'Read.', 'x', 1)
            for name in ('file', 'vae', 'reader'):
                self.assertEqual(read[name], drawn[name])

    def test_every_file_is_pinned(self):
        for files in m.FILES.values():
            self.assertEqual({x[0] for x in files}, {'text_encoders', 'diffusion_models', 'vae'})
            for _, repository, version, file, size, sha256 in files:
                self.assertRegex(version, r'^[0-9a-f]{40}$')
                self.assertRegex(sha256, r'^[0-9a-f]{64}$')
                self.assertTrue(file.endswith('.safetensors') and size > 10 ** 8)


class TestHowItWasMade(unittest.TestCase):
    def test_the_look_is_named_instead_of_styles_it_did_not_get(self):
        made = lambda model, styles: studio.describe_settings({'prompt': 'a fox', 'styles': str(styles), 'base_model': model})
        for look in studio.LOOKS:
            self.assertEqual(made(m.Z_IMAGE, studio.look_styles(look)), f'a fox\nLook: {look}\nModel: {m.Z_IMAGE}')
        self.assertIn('Styles: SAI Anime', made(m.FLUX, ['SAI Anime']))  # an own mix does reach it
        self.assertIn('Styles: ', made('a.safetensors', studio.look_styles('Natural')))


class TestJobs(unittest.TestCase):
    def setUp(self):
        names = ['prompt', 'negative_prompt', 'style_selections', 'image_number', 'base_model', 'inpaint_input_image', 'overwrite_width', 'overwrite_height', 'input_image_checkbox', 'current_tab',
                 'mixing_image_prompt_and_vary_upscale', 'mixing_image_prompt_and_inpaint', 'uov_method', 'uov_input_image'] + [f'ip_{x}{slot}' for slot in ('', '_1', '_2', '_3') for x in ('image', 'stop', 'weight', 'type')]
        self.index = {name: i for i, name in enumerate(names)}
        self.args = [None] * len(names)
        self.args[self.index['base_model']], self.args[self.index['image_number']] = SDXL, 2
        self.keep, self.free, self.together = studio.OPTIONS[studio.CHANGE]

    def build(self, option, image, batch=(), words='make it {red|blue}', looks=()):
        return [{name: x[i] for name, i in self.index.items()} for x in studio.build_jobs(self.args, self.index, studio.CHANGE, option, image, list(batch), [studio.change_prompt(words, option)], looks)]

    def test_choices_and_many_pictures_are_multiplied(self):
        jobs = self.build(self.keep, None, [picture(300, 200), picture(200, 300)], looks=['Anime', 'Photo'])
        self.assertEqual([(x['prompt'].split('.')[0], x['ip_image'].shape[1]) for x in jobs], [('make it red', 300), ('make it blue', 300), ('make it red', 200), ('make it blue', 200)])
        for x in jobs:
            self.assertEqual((x['base_model'], x['image_number'], x['ip_image_1']), (m.FLUX, 1, None))
            self.assertEqual((x['overwrite_width'], x['overwrite_height']), m.fitted(x['ip_image'].shape[1], x['ip_image'].shape[0]))

    def test_several_pictures_together_make_one_job(self):
        only, = self.build(self.together, picture(300, 200), [picture(10, 10), picture(20, 20)], 'put the hat from image 2 on image 1')
        self.assertEqual([x is None for x in (only['ip_image'], only['ip_image_1'], only['ip_image_2'], only['ip_image_3'])], [False, False, False, True])
        self.assertEqual((only['ip_image'].shape[1], only['image_number']), (300, 2))

    def test_too_few_or_too_many_pictures_are_explained(self):
        for batch in ([], [picture(9, 9)] * 4):
            with self.assertRaisesRegex(studio.StudioError, 'needs 2 to 4'):
                self.build(self.together, picture(9, 9), batch, 'x')

    def test_hints_say_who_does_the_work(self):
        for action in studio.ACTIONS:
            self.assertEqual(studio.action_hint(action, SDXL), studio.HINTS[action])
        self.assertIn('SDXL', studio.action_hint(studio.UPSCALE, m.FLUX))
        self.assertIn('Z-Image', studio.action_hint(studio.VARIATIONS, m.FLUX))


class TestProjects(RunCase):
    def run_tasks(self, prompts, chosen=m.Z_IMAGE, done=(), **more):
        chosen = chosen if isinstance(chosen, list) else [chosen] * len(prompts)
        tasks = studio_run.make_tasks(lambda args: types.SimpleNamespace(args=args, prepare=None, references=[]), INDEX, [[x, '', '', y] for x, y in zip(prompts, chosen)],
                                      [None] * len(prompts), self.root, self.project, **more)
        for task in tasks:
            if task.prepare is not None:
                task.prepare(task, list(done))
        return [(task.args[3], task.args[0], [text for text, _ in task.references]) for task in tasks]

    def always(self):
        projects.change(self.root, self.id, lambda p: p['cast'][0].update(always=True))

    def test_one_picture_to_look_at_moves_the_whole_run_to_flux(self):
        note = 'Image {n} shows a woman with red hair: keep the same face, hair, body and clothes.'
        self.assertEqual(self.run_tasks(['the sea', '@Maya runs']), [(m.FLUX, 'the sea', []), (m.FLUX, 'a woman with red hair runs', [note])])
        self.assertEqual(self.run_tasks(['the sea', 'a hill']), [(m.Z_IMAGE, 'the sea', []), (m.Z_IMAGE, 'a hill', [])])
        self.assertEqual(self.run_tasks(['@Maya runs'], 'a.safetensors', action=studio.CHANGE)[0][0], 'a.safetensors')

    def test_a_comparison_of_models_keeps_every_model(self):
        self.always()
        found = self.run_tasks(['the sea'] * 2, [m.Z_IMAGE, m.FLUX], keep_models=True)
        self.assertEqual([(model, len(notes)) for model, _, notes in found], [(m.Z_IMAGE, 0), (m.FLUX, 1)])
        self.assertEqual({text for _, text, _ in found}, {'a woman with red hair, the sea'})

    def test_a_change_only_brings_in_who_is_named(self):
        self.always()
        self.assertEqual(self.run_tasks(['Add snow.'], m.FLUX, action=studio.CHANGE), [(m.FLUX, 'Add snow.', [])])
        model, text, notes = self.run_tasks(['Put @Maya next to it.'], m.FLUX, action=studio.CHANGE, follow=True, done=[self.picture('a.png')])[0]
        self.assertEqual((text, len(notes)), ('Put a woman with red hair next to it.', 1))

    def test_a_scene_carries_on_from_the_one_before(self):
        found = self.run_tasks(['one', 'two'], follow=True, done=[self.picture('a.png')])
        self.assertEqual({model for model, _, _ in found}, {m.FLUX})
        self.assertIn('right before this one', found[1][2][0])


class TestMakingRoom(unittest.TestCase):
    def test_sdxl_can_be_let_go_when_nothing_is_loaded(self):
        """A quick upscale never loads the SDXL model, so nothing may expect it. In its own process, because loading that file changes other tests."""
        code = 'import modules.default_pipeline as p; p.release(); p.prepare_text_encoder(); p.release(); print(p.final_clip, p.model_base.filename)'
        done = subprocess.run([sys.executable, '-W', 'ignore', '-c', code, '--always-cpu', '--new-models'], capture_output=True, text=True, timeout=120)
        self.assertEqual((done.returncode, done.stdout.split()[-2:]), (0, ['None', 'None']), done.stderr[-2000:])

    def test_improve_right_after_the_start_waits_for_sdxl(self):
        """The page can be open while the SDXL side is still being loaded by another thread."""
        code = ("import sys, threading, time; from modules import sentence_engine as e; name = 'modules.default_pipeline'\n"
                "threading.Thread(target=__import__, args=(name,)).start()\n"
                "while name not in sys.modules: time.sleep(0.001)\n"
                "early = not hasattr(sys.modules[name], 'release'); e._make_room(); print('early', early)")
        done = subprocess.run([sys.executable, '-W', 'ignore', '-c', code, '--always-cpu', '--new-models'], capture_output=True, text=True, timeout=120)
        self.assertEqual((done.returncode, done.stdout.split()[-2:]), (0, ['early', 'True']), done.stderr[-2000:])

    def test_everything_that_is_let_go_exists(self):
        """`release` sets values by name, so a renamed one would silently stay in memory."""
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        read = lambda *path: open(os.path.join(root, *path), encoding='utf-8').read()
        code = read('modules', 'default_pipeline.py').split('def release():')[1].split('\ndef ')[0].split('@torch')[0]
        named = re.findall(r"\('([\w.]+)', dict\((.*?)\)\)", code)
        self.assertEqual(len(named), 6)
        for module, values in named:
            source = read(*module.split('.')[:-1], module.split('.')[-1] + '.py')
            for value in re.findall(r'(\w+)=', values):
                self.assertRegex(source, rf'(?m)^{value}\b.*=', f'{module}.{value}')
        for value in ('safety_checker_model', 'clip_image_processor'):
            self.assertIn(f'self.{value}', read('extras', 'censor.py'))
        self.assertIn('self.blip_model', read('extras', 'interrogate.py'))


if __name__ == '__main__':
    unittest.main()
