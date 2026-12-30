"""Runs modules/sentence_engine.py against a small stand-in for ComfyUI that speaks the same language."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from modules import model_links, sentence_engine as engine, sentence_models as models

# what happens depends on the first word of the prompt
STAND_IN = r'''
import argparse, asyncio, io, json, os, struct, sys, time
from aiohttp import web
from PIL import Image
parser = argparse.ArgumentParser()
parser.add_argument('--listen'); parser.add_argument('--port', type=int); parser.add_argument('--base-directory')
parser.add_argument('--force-output-rerun', action='store_true')
options, _ = parser.parse_known_args()
folder = options.base_directory
flag = lambda name: os.path.exists(os.path.join(folder, name))
if flag('no_start'): sys.exit('this computer is too old')
if flag('slow_start'): time.sleep(30)
sockets, history, stop, jobs, asked, remembered = {}, {}, set(), [], [], {}

async def work(number, client, graph):
    tell = lambda kind, **data: sockets[client].send_json({'type': kind, 'data': data | {'prompt_id': number}})
    text = graph.get('yes', graph.get('write'))['inputs'].get('text') or graph['write']['inputs']['prompt']
    mode = text.split(' ')[0]
    end = lambda status, outputs={}, messages=[]: history.update({number: {'status': {'status_str': status, 'messages': messages}, 'outputs': outputs}})
    if mode == 'die': os._exit(9)
    if mode == 'silent':
        await asyncio.sleep(0.2)
    else:
        await tell('executing', node='file')
        for step in range(1, 20 if mode == 'deaf' else 5):
            if mode in ('slow', 'deaf'): await asyncio.sleep(0.3)
            if mode == 'hang': await asyncio.sleep(60)
            if number in stop:
                end('error', messages=[['execution_interrupted', {}]])
                return await tell('execution_interrupted')
            await tell('progress', value=step, max=4, node='draw')
            preview = io.BytesIO(); Image.new('RGB', (8, 6), (step, 0, 0)).save(preview, 'JPEG')
            await sockets[client].send_bytes(struct.pack('>II', 1, 1) + preview.getvalue())
    if mode in ('oom', 'broken'):
        details = {'exception_type': 'torch.OutOfMemoryError', 'exception_message': 'Allocation on device'} if mode == 'oom' else {'exception_type': 'KeyError', 'exception_message': "'x'"}
        end('error', messages=[['execution_start', {}], ['execution_error', details]])
        return await tell('execution_error', **details)
    if 'write' in graph:
        end('success', {'save': {'text': ['"A  long\n text."' if mode == 'quoted' else 'A sign with "Open".' if mode == 'sign' else ' ']}})
    else:
        size = graph['size']['inputs']; name = f'studio_{len(history):05d}_.png'; job = json.dumps(graph)
        if job in remembered and not options.force_output_rerun: name = remembered[job]  # like the real one: the old answer, nothing is saved again
        else: Image.new('RGB', (size.get('width', 32), size.get('height', 32)), (os.getpid() % 256, 7, 9)).save(os.path.join(folder, 'output', name))
        remembered[job] = name
        end('success', {'save': {'images': [{'filename': name, 'subfolder': '', 'type': 'output'}]}})
    if mode != 'silent':
        await tell('execution_success')
        for _ in range(3): await sockets[client].send_json({'type': 'status', 'data': {}})  # like the real one, it goes on talking

async def prompt(request):
    data = await request.json()
    if 'refuse' in json.dumps(data): return web.json_response({'error': 'bad recipe'}, status=400)
    number = str(len(jobs)); jobs.append(data)
    with open(os.path.join(folder, 'jobs.jsonl'), 'a') as file: file.write(json.dumps(data['prompt'] | {'inputs seen': sorted(os.listdir(os.path.join(folder, 'input')))}) + '\n')
    asyncio.get_running_loop().create_task(work(number, data['client_id'], data['prompt']))
    return web.json_response({'prompt_id': number})

async def ws(request):
    socket = web.WebSocketResponse(); await socket.prepare(request); sockets[request.query['clientId']] = socket
    async for _ in socket: pass
    return socket

async def interrupt(request):
    number = (await request.json())['prompt_id']
    asked.append(number)
    if 'deaf' not in json.dumps(jobs[int(number)]['prompt']) or asked.count(number) > 1: stop.add(number)  # like the real one, it misses a stop that comes too early
    return web.Response()
async def known(request): return web.json_response({k: v for k, v in history.items() if k == request.match_info['number']})
async def stats(request): return web.json_response({})
app = web.Application()
app.add_routes([web.get('/api/system_stats', stats), web.post('/api/prompt', prompt), web.get('/api/history/{number}', known), web.post('/api/interrupt', interrupt), web.get('/ws', ws)])
web.run_app(app, host=options.listen, port=options.port, print=None, shutdown_timeout=0.1)
'''


def plan(model=models.Z_IMAGE, pictures=(), width=64, height=48):
    result = types.SimpleNamespace(model=model, width=width, height=height, pictures=list(pictures), strength=0.4)
    result.recipe = lambda prompt, seed, files: models.Plan.recipe(result, prompt, seed, files)
    return result


class EngineCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.code, self.data = os.path.join(folder.name, 'code'), os.path.join(folder.name, 'data')
        os.makedirs(self.code)
        with open(os.path.join(self.code, 'main.py'), 'w') as file:
            file.write(STAND_IN)
        with open(os.path.join(self.code, 'ready'), 'w') as file:
            file.write(sys.executable)
        self.room = []
        self.addCleanup(mock.patch.stopall)  # after the engine has ended, or it would remove the files of a real one
        for name, value in dict(CODE=self.code, DATA=self.data, LOG=os.path.join(self.data, 'engine.log'), PROCESS_FILE=os.path.join(self.data, 'engine.pid'), SILENCE=0.3,
                                _make_room=lambda: self.room.append(engine.running())).items():
            mock.patch.object(engine, name, value).start()
        self.addCleanup(engine.stop)
        for files in models.FILES.values():
            for entry in files:
                os.makedirs(os.path.dirname(engine._path(entry)), exist_ok=True)
                open(engine._path(entry), 'w').close()

    def flag(self, name):
        open(os.path.join(self.data, name), 'w').close()

    def left(self, folder):
        return os.listdir(os.path.join(self.data, folder))


class TestDrawing(EngineCase):
    def test_a_picture_with_progress_and_previews(self):
        news = []
        image = engine.draw(plan(), 'a fox', 5, lambda *x: news.append(x))
        self.assertEqual((image.shape, image.dtype), ((48, 64, 3), np.uint8))
        self.assertEqual([x[1] for x in news if 'step' in x[1] and x[2] is None], [f'Drawing step {i} of 4' for i in range(1, 5)])
        self.assertEqual([x[2].shape for x in news if x[2] is not None], [(6, 8, 3)] * 4)
        self.assertTrue(all(0 <= x[0] <= 1 for x in news))
        self.assertEqual(self.left('output'), [])  # Fooocus keeps the picture, not the engine

    def test_no_time_is_lost_after_the_picture(self):
        engine.draw(plan(), 'a', 1)
        begun = time.time()
        engine.draw(plan(), 'b', 1)
        self.assertLess(time.time() - begun, 1.5)

    def test_the_same_picture_twice_in_a_row(self):
        """The engine answers a repeated job from its memory, with the name of a file that is already gone."""
        self.assertEqual([engine.draw(plan(), 'a', 1).shape for _ in range(2)], [engine.draw(plan(), 'b', 1).shape] * 2)

    def test_pictures_it_looks_at_are_only_there_while_it_draws(self):
        engine.draw(plan(models.FLUX, [Image.new('RGB', (32, 32)), Image.new('RGB', (16, 16))]), 'a hat', 5)
        with open(os.path.join(self.data, 'jobs.jsonl')) as file:
            text = file.read()
        self.assertEqual(text.count('LoadImage'), 2)
        self.assertEqual(text.split('inputs seen')[1].count('.png'), 2)
        self.assertEqual(self.left('input'), [])

    def test_one_process_per_model_and_room_is_made_before_it_starts(self):
        engine.draw(plan(), 'a', 1)
        first = engine._process
        engine.draw(plan(), 'b', 1)
        self.assertIs(engine._process, first)
        engine.draw(plan(models.FLUX), 'c', 1)
        self.assertIsNotNone(first.poll())  # ended
        self.assertEqual(self.room, [False, False])  # nothing was running while room was made
        engine.stop()
        engine.stop()
        self.assertFalse(engine.running())
        self.assertFalse(os.path.exists(engine.PROCESS_FILE))

    def test_only_this_computer_can_reach_it(self):
        with mock.patch.object(subprocess, 'Popen', wraps=subprocess.Popen) as started:
            engine.draw(plan(), 'a', 1)
        command = started.call_args[0][0]
        self.assertEqual(command[command.index('--listen') + 1], '127.0.0.1')
        self.assertIn('--disable-all-custom-nodes', command)

    def test_lost_news_do_not_lose_the_picture(self):
        self.assertEqual(engine.draw(plan(), 'silent night', 1).shape, (48, 64, 3))

    def test_the_reader_answers_in_the_process_that_draws(self):
        engine.draw(plan(), 'a', 1)
        first = engine._process
        self.assertEqual(engine.write(models.Z_IMAGE, 'Be brief.', 'quoted', 50), '"A  long\n text."')
        self.assertEqual(engine.write(models.Z_IMAGE, 'Be brief.', 'sign', 50), 'A sign with "Open".')
        self.assertEqual(engine.write(models.Z_IMAGE, 'Be brief.', 'nothing', 50), '')
        self.assertIs(engine._process, first)
        with open(os.path.join(self.data, 'jobs.jsonl')) as file:
            job = json.loads(file.readlines()[1])
        self.assertEqual((job['write']['inputs']['system_prompt'], job['write']['inputs']['max_length']), ('Be brief.', 50))


class TestStopping(EngineCase):
    def test_stop_while_drawing_keeps_the_engine(self):
        engine.draw(plan(), 'a', 1)  # it is running before the clock starts
        begun = time.time()
        with self.assertRaises(engine.Stopped):
            engine.draw(plan(pictures=[Image.new('RGB', (32, 32))]), 'slow', 1, stopped=lambda: time.time() > begun + 0.5)
        self.assertTrue(engine.running())
        self.assertEqual(self.left('input'), [])
        self.assertEqual(engine.draw(plan(), 'a', 1).shape, (48, 64, 3))

    def test_stop_while_it_reads(self):
        engine.draw(plan(), 'a', 1)
        begun = time.time()
        with self.assertRaises(engine.Stopped):
            engine.write(models.Z_IMAGE, 's', 'slow', 50, stopped=lambda: time.time() > begun + 0.5)
        self.assertTrue(engine.running())

    def test_stop_between_two_pictures_starts_nothing_new(self):
        engine.draw(plan(), 'a', 1)
        with self.assertRaises(engine.Stopped):
            engine.draw(plan(), 'b', 1, stopped=lambda: True)
        with open(os.path.join(self.data, 'jobs.jsonl')) as file:
            self.assertEqual(len(file.readlines()), 1)

    def test_a_stop_that_was_missed_is_repeated(self):
        engine.draw(plan(), 'a', 1)  # it is running before the clock starts
        begun = time.time()
        with self.assertRaises(engine.Stopped):
            engine.draw(plan(), 'deaf', 1, stopped=lambda: time.time() > begun + 1)
        self.assertLess(time.time() - begun, 5)

    def test_stop_while_it_starts_ends_it(self):
        os.makedirs(self.data, exist_ok=True)
        self.flag('slow_start')
        begun = time.time()
        with self.assertRaises(engine.Stopped):
            engine.draw(plan(), 'a', 1, stopped=lambda: time.time() > begun + 0.6)
        self.assertFalse(engine.running())
        self.assertLess(time.time() - begun, 5)


class TestProblems(EngineCase):
    def fails(self, prompt, message):
        with self.assertRaisesRegex(engine.EngineError, message):
            engine.draw(plan(), prompt, 1)
        if engine.running():  # whatever happened, the next picture works
            self.assertEqual(engine._loaded, models.Z_IMAGE)
        self.assertEqual(engine.draw(plan(), 'a', 1).shape, (48, 64, 3))

    def test_no_memory_left(self):
        self.fails('oom', 'Not enough graphics memory')

    def test_a_crash(self):
        self.fails('die', 'ran out of memory and was closed')

    def test_another_problem_is_named(self):
        self.fails('broken', "KeyError: 'x'")

    def test_a_recipe_that_is_refused(self):
        self.fails('refuse', 'did not accept')

    def test_a_picture_that_never_ends(self):
        with mock.patch.object(engine, 'LONGEST_PICTURE', 1):
            with self.assertRaisesRegex(engine.EngineError, 'so it was stopped'):
                engine.draw(plan(), 'hang', 1)
        self.assertFalse(engine.running())

    def test_an_engine_that_does_not_start(self):
        self.flag('no_start')
        with self.assertRaisesRegex(engine.EngineError, 'could not start.*SDXL models still work'):
            engine.draw(plan(), 'a', 1)
        self.assertFalse(engine.running())

    @unittest.skipUnless(os.path.isdir('/proc'), 'Linux only')
    def test_an_engine_from_a_run_that_was_killed_is_ended(self):
        def start(*command):
            process = subprocess.Popen(command)
            self.addCleanup(process.wait)
            self.addCleanup(process.kill)
            os.makedirs(self.data, exist_ok=True)
            with open(engine.PROCESS_FILE, 'w') as file:
                file.write(str(process.pid))
            time.sleep(0.5)
            return process

        self.flag('slow_start')
        old = start(sys.executable, os.path.join(self.code, 'main.py'), '--listen', '127.0.0.1', '--port', '1', '--base-directory', self.data)
        threading.Thread(target=old.wait, daemon=True).start()  # like the system does for a process without a parent
        engine.end_left_over()
        self.assertIsNotNone(old.poll())
        other = start(sys.executable, '-c', 'import time; time.sleep(30)')  # the number belongs to another program now
        engine.end_left_over()
        self.assertIsNone(other.poll())


class TestGettingReady(EngineCase):
    def setUp(self):
        super().setUp()
        for files in models.FILES.values():
            for entry in files:
                if os.path.exists(engine._path(entry)):
                    os.remove(engine._path(entry))
        self.got, self.pause = [], 0

        def download(url, target, headers, sha256, progress):
            self.got.append(url)
            for part in (0.2, 0.6, 1):
                time.sleep(self.pause)
                progress(part, desc='')
            open(target, 'w').close()

        self.download = mock.patch.object(model_links, 'download', side_effect=download).start()
        mock.patch.object(engine.shutil, 'disk_usage', return_value=types.SimpleNamespace(free=10 ** 12)).start()
        mock.patch.object(time, 'sleep', side_effect=lambda s, sleep=time.sleep: sleep(min(s, 0.3))).start()

    def test_only_what_is_missing_is_downloaded(self):
        self.assertIn('Downloads 12 GB', engine.state(models.Z_IMAGE))
        engine.prepare(models.Z_IMAGE)
        self.assertEqual((len(self.got), engine.state(models.Z_IMAGE)), (3, 'Ready'))
        self.assertIn('Downloads 4 GB', engine.state(models.FLUX))  # both read with the same file
        engine.prepare(models.FLUX)
        engine.prepare(models.Z_IMAGE)
        self.assertEqual(len(self.got), 5)
        self.assertTrue(all(x.startswith('https://huggingface.co/') and '/resolve/' in x for x in self.got))

    def test_several_callers_share_one_download(self):
        self.pause, news = 0.3, []
        threads = [threading.Thread(target=engine.prepare, args=(models.Z_IMAGE, lambda *x: news.append(x))) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(20)
        self.assertEqual((len(self.got), engine.ready(models.Z_IMAGE)), (3, True))
        self.assertTrue(any('of 12.2 GB' in text for _, text in news), news)

    def test_a_ready_model_does_not_wait_for_the_other_one(self):
        engine.prepare(models.Z_IMAGE)
        with engine._getting:  # somebody downloads FLUX
            begun = time.time()
            engine.prepare(models.Z_IMAGE)
            self.assertLess(time.time() - begun, 0.2)

    def test_stop_works_while_downloading_and_while_waiting(self):
        self.pause = 0.2
        with self.assertRaises(engine.Stopped):
            engine.prepare(models.Z_IMAGE, stopped=lambda: len(self.got) == 3)
        self.assertFalse(engine._getting.locked())
        with engine._getting, self.assertRaises(engine.Stopped):
            engine.prepare(models.Z_IMAGE, stopped=lambda: True)

    def test_a_download_is_tried_again(self):
        works, calls = self.download.side_effect, []

        def sometimes(*args):
            calls.append(args)
            if len(calls) < 3:
                raise model_links.LinkError('The download stopped early.')
            works(*args)

        self.download.side_effect = sometimes
        engine.prepare(models.Z_IMAGE)
        self.assertEqual((len(calls), engine.ready(models.Z_IMAGE)), (5, True))

    def test_a_download_that_always_fails_is_explained(self):
        self.download.side_effect = model_links.LinkError('The downloaded file is damaged.')
        with self.assertRaisesRegex(engine.EngineError, 'could not be downloaded.*damaged'):
            engine.prepare(models.Z_IMAGE)
        self.assertEqual(self.download.call_count, 9)
        self.assertEqual((engine.ready(models.Z_IMAGE), engine._getting.locked()), (False, False))

    def test_a_full_disk_is_explained_before_anything_is_downloaded(self):
        engine.shutil.disk_usage.return_value = types.SimpleNamespace(free=10 ** 10)
        with self.assertRaisesRegex(engine.EngineError, 'needs 16 GB'):
            engine.prepare(models.Z_IMAGE)
        self.assertEqual(self.got, [])

    def test_the_background_does_not_stop_the_first_picture(self):
        self.pause = 0.1
        engine.prepare_in_background()
        self.assertIn('in the background', engine.state(models.FLUX))
        image = engine.draw(plan(), 'a', 1)
        self.assertEqual(image.shape, (48, 64, 3))
        end = time.time() + 15
        while engine._state['background'] and time.time() < end:
            time.sleep(0.05)
        self.assertEqual([engine.state(x) for x in models.NAMES], ['Ready', 'Ready'])
        self.assertEqual(len(self.got), 5)


class TestInstalling(EngineCase):
    def setUp(self):
        super().setUp()
        os.remove(os.path.join(self.code, 'ready'))

    def run_with(self, commit):
        def run(*command, folder=None, stopped=None):
            if 'clone' in command:
                os.makedirs(self.code)
                with open(os.path.join(self.code, 'requirements.txt'), 'w') as file:
                    file.write('numpy>=1.25.0\ncomfyui-workflow-templates==1\ncomfyui-embedded-docs==2\naiohttp\n')
            return commit + '\n'
        return mock.patch.object(engine, '_run', side_effect=run)

    def test_the_tested_version_is_installed_without_its_own_page(self):
        with self.run_with(engine.COMMIT), mock.patch.object(engine, '_python', return_value='/some/python'):
            engine._install()
            engine._install()  # nothing left to do
            self.assertEqual(engine._run.call_count, 3)
        with open(os.path.join(self.code, 'needed.txt')) as file:
            self.assertEqual(file.read(), 'numpy>=1.25.0\naiohttp')
        with open(os.path.join(self.code, 'ready')) as file:
            self.assertEqual(file.read(), '/some/python')

    def test_another_version_is_never_used(self):
        with self.run_with('0' * 40), mock.patch.object(engine, '_python', return_value='/some/python'):
            with self.assertRaisesRegex(engine.EngineError, 'not the version that was tested'):
                engine._install()
        self.assertFalse(engine.installed())

    def test_a_computer_without_a_recent_torch_is_explained(self):
        with mock.patch.object(engine.subprocess, 'run', return_value=types.SimpleNamespace(returncode=1)):
            with self.assertRaisesRegex(engine.EngineError, 'need Google Colab.*SDXL models still work'):
                engine._install()

    def test_stop_while_installing(self):
        begun = time.time()
        with self.assertRaises(engine.Stopped):
            engine._run(sys.executable, '-c', 'import time; time.sleep(30)', stopped=lambda: time.time() > begun + 0.5)
        self.assertLess(time.time() - begun, 5)
        with mock.patch.object(engine, '_python', return_value='/some/python'), mock.patch.object(engine, '_run', side_effect=engine.Stopped) as run:
            with self.assertRaises(engine.Stopped):
                engine.prepare(models.Z_IMAGE, stopped=lambda: True)
        self.assertTrue(run.call_args.kwargs['stopped']())
        self.assertFalse(engine._getting.locked())

    def test_long_answers_of_a_command_arrive_whole(self):
        self.assertEqual(len(engine._run(sys.executable, '-c', 'import time; print("x" * 300000, flush=True); time.sleep(0.8); print("y" * 300000)').strip()), 600001)

    def test_a_command_that_never_ends_is_ended(self):
        with mock.patch.object(engine, 'LONGEST_INSTALL', 1), self.assertRaisesRegex(engine.EngineError, 'Try again'):
            engine._run(sys.executable, '-c', 'import time; time.sleep(30)')

    def test_a_command_that_fails_is_explained(self):
        with self.assertRaisesRegex(engine.EngineError, 'log of the notebook'):
            engine._run(sys.executable, '-c', 'import sys; sys.exit(3)')
        with self.assertRaisesRegex(engine.EngineError, 'FileNotFoundError'):
            engine._run('/no/such/program')


if __name__ == '__main__':
    unittest.main()
