"""What travels between the page and the server, and the order of the tools, which the styles depend on."""
import asyncio
import base64
import gzip
import io
import os
import re
import unittest

import gradio as gr
import numpy as np
from PIL import Image

import modules.gradio_hijack as grh
from modules import studio, studio_pages
from modules.ui_gradio_extensions import CompressText

STYLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'css', 'style.css')


def sent(picture):
    """What the page gets for a picture: its type and the picture itself."""
    head, data = grh.Image(type='numpy').postprocess(picture).split(',', 1)
    return head, Image.open(io.BytesIO(base64.b64decode(data)))


def photo(height, width, channels=3, seed=0):
    """Soft shapes with some grain, like a photo."""
    rng = np.random.default_rng(seed)
    small = Image.fromarray(rng.integers(0, 256, (max(1, height // 32), max(1, width // 32), 3), dtype=np.uint8))
    out = np.asarray(small.resize((width, height), Image.BICUBIC)).astype(int) + rng.integers(-6, 7, (height, width, 3))
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out if channels == 3 else np.dstack([out, np.full((height, width), 255, np.uint8)])


class TestPictures(unittest.TestCase):
    def test_a_photo_travels_as_a_small_jpeg(self):
        picture = photo(1500, 2000)
        head, back = sent(picture)
        self.assertEqual((head, back.size), ('data:image/jpeg;base64', (2000, 1500)))
        as_png = io.BytesIO()
        Image.fromarray(picture).save(as_png, 'PNG')
        light = len(grh.Image(type='numpy').postprocess(picture)) * 3 / 4
        self.assertLess(light, len(as_png.getvalue()) / 2)

    def test_what_is_see_through_stays_see_through(self):
        cut_out = photo(64, 80, channels=4)
        cut_out[:20, :, 3] = 0
        for picture in (cut_out, Image.fromarray(cut_out)):
            head, back = sent(picture)
            self.assertEqual(head, 'data:image/png;base64')
            np.testing.assert_array_equal(np.asarray(back), cut_out)

    def test_one_nearly_opaque_pixel_is_enough_to_keep_it(self):
        picture = photo(40, 40, channels=4)
        picture[7, 9, 3] = 254
        self.assertEqual(sent(picture)[0], 'data:image/png;base64')

    def test_an_opaque_picture_with_an_alpha_channel_is_light_too(self):
        self.assertEqual(sent(photo(64, 64, channels=4))[0], 'data:image/jpeg;base64')

    def test_every_size_and_kind_arrives_looking_the_same(self):
        rng = np.random.default_rng(3)
        for i in range(60):
            height, width = (int(x) for x in rng.integers(1, 140, 2))
            picture = photo(height, width, channels=int(rng.choice([3, 4])), seed=i)
            if i % 5 == 0:
                picture = picture[..., 0]  # grey
            _, back = sent(picture)
            self.assertEqual(back.size, (width, height), picture.shape)
            difference = np.abs(np.asarray(back.convert('RGB')).astype(int) - np.asarray(Image.fromarray(picture).convert('RGB')).astype(int))
            self.assertLess(difference.mean(), 4, picture.shape)

    def test_nothing_and_odd_arrays_still_work(self):
        self.assertIsNone(grh.Image(type='numpy').postprocess(None))
        self.assertTrue(grh.Image(type='numpy').postprocess(np.linspace(0, 1, 48).reshape(4, 4, 3)).startswith('data:image/png'))


class TestCompressing(unittest.TestCase):
    def ask(self, path, accepts='gzip', kind='http'):
        body, answer = b'words ' * 1000, []

        async def app(scope, receive, send):
            await send({'type': 'http.response.start', 'status': 200, 'headers': [(b'content-type', b'text/plain'), (b'content-length', str(len(body)).encode())]})
            await send({'type': 'http.response.body', 'body': body})

        async def send(message):
            answer.append(message)

        asyncio.run(CompressText(app, minimum_size=1000)({'type': kind, 'path': path, 'headers': [(b'accept-encoding', accepts.encode())]}, None, send))
        return dict(answer[0]['headers']).get(b'content-encoding'), b''.join(x.get('body', b'') for x in answer[1:]), body

    def test_text_is_compressed_and_the_same_afterwards(self):
        for path in ('/', '/info', '/file=javascript/studio.js', '/file=css/style.css'):
            how, got, body = self.ask(path)
            self.assertEqual((how, gzip.decompress(got)), (b'gzip', body), path)
            self.assertLess(len(got), len(body) / 5)

    def test_pictures_archives_and_old_browsers_get_it_as_it_is(self):
        for path in ('/file=a.png', '/file=A.JPG', '/file=x/y.webp', '/file=all.zip'):
            how, got, body = self.ask(path)
            self.assertEqual((how, got), (None, body), path)
        self.assertEqual(self.ask('/', accepts='identity')[0], None)


class TestToolGroups(unittest.TestCase):
    def test_every_tool_is_in_exactly_one_group(self):
        listed = [action for _, _, actions in studio.TOOL_GROUPS.values() for action in actions]
        self.assertEqual(sorted(listed), sorted({studio.CHANGE, studio.VARIATIONS, studio.UPSCALE, studio.FIX, studio.EDIT, studio.ERASE,
                                                 studio.EXTEND, studio.BACKGROUND, studio.REFERENCE, studio.BLEND}))
        self.assertEqual(listed, studio.ACTIONS)

    def test_the_styles_show_the_tools_of_the_open_group(self):
        """The styles count the tools, so a tool that moves in the list has to move there too."""
        with open(STYLES, encoding='utf-8') as f:
            styles = f.read()
        for key, (_, _, actions) in studio.TOOL_GROUPS.items():
            self.assertIn(f'#group_{key} {{ order:', styles)
            if not actions:
                continue
            rule = re.search(rf'#tool_groups\[data-open={key}\] #image_action label:(\S.*?)(?:,\n| \{{)', styles).group(1)
            first_hidden = re.fullmatch(r'nth-of-type\(n\+(\d+)\)', rule)
            shown = range(1, int(first_hidden.group(1))) if first_hidden else [int(x) for x in re.findall(r'nth-of-type\((\d+)\)', rule)]
            self.assertEqual([studio.ACTIONS[i - 1] for i in shown], actions, key)

    def test_no_script_function_exists_twice(self):
        """All scripts share one page: of two functions with one name only the last one lives, without any message."""
        folder = os.path.join(os.path.dirname(os.path.dirname(STYLES)), 'javascript')
        names = []
        for name in sorted(os.listdir(folder)):
            with open(os.path.join(folder, name), encoding='utf-8') as f:
                names += re.findall(r'^(?:async )?function (\w+)', f.read(), re.MULTILINE)
        self.assertGreater(len(names), 50)
        self.assertEqual(sorted(x for x in set(names) if names.count(x) > 1), [])


class TestLatePreviews(unittest.TestCase):
    """An answer that took long must not replace the preview of what is on the page now."""
    def setUp(self):
        with gr.Blocks():
            self.ui = studio_pages.make_page()
        self.check, self.form = self.ui.check['fn'], [part.value for part in self.ui.check['inputs'][2:]]

    def test_the_preview_of_another_page_is_replaced(self):
        _, designs = self.check('', 'Designs', *self.form)
        preview, now = self.check(designs, 'Product photos', *self.form)
        self.assertIn('Add a photo of your product', preview)
        self.assertNotEqual(now, designs)

    def test_the_preview_of_older_words_is_replaced(self):
        first, older = self.check('', 'Designs', *self.form)
        self.form[self.ui.check['inputs'][2:].index(self.ui.title)] = 'Second title'
        preview, now = self.check(older, 'Designs', *self.form)
        self.assertNotEqual(preview, first)
        self.assertNotEqual(now, older)

    def test_the_right_preview_stays(self):
        for page in ('Designs', 'Product photos', 'Story and comic', 'Settings test'):
            _, now = self.check('', page, *self.form)
            self.assertEqual(self.check(now, page, *self.form), (gr.update(), gr.update()), page)
