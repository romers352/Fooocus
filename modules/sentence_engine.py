"""Runs the models from modules/sentence_models.py in ComfyUI, a second engine in its own process.

Fooocus' own environment is too old for these models. The free graphics card has no room for both engines, so they take
turns: this one makes room first, and `stop` ends it before anything else needs the card.
"""
import atexit
import concurrent.futures
import contextlib
import ctypes
import gc
import importlib
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

import numpy as np
from PIL import Image

from modules import model_links, sentence_models
from modules.studio import StudioError

VERSION, COMMIT = 'v0.50.0', '908b255d84823bcd8449ce149bdd1ef3706a6490'
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'repositories')
CODE = os.path.join(ROOT, f'ComfyUI-{VERSION}')
DATA = os.path.join(ROOT, 'sentence_models')  # models, input and output of the engine
LOG = os.path.join(DATA, 'engine.log')
PROCESS_FILE = os.path.join(DATA, 'engine.pid')

LONGEST_START, LONGEST_PICTURE, LONGEST_INSTALL = 240, 900, 1200  # seconds
SILENCE = 5  # seconds without news before asking whether the picture is done
SPARE_DISK = 4 * 1000 ** 3  # for the engine itself and the pictures

_lock = threading.RLock()  # one picture at a time, and nobody stops the engine in between
_getting = threading.Lock()  # one download at a time, the others wait for it
_state = {'percentage': 0, 'text': '', 'background': False}
_process, _loaded, _port = None, None, 0


class EngineError(StudioError):
    """The message is shown on the page."""


class Stopped(Exception):
    """The user pressed Stop or Skip."""


def _log_end() -> str:
    with contextlib.suppress(OSError):
        with open(LOG, encoding='utf-8', errors='replace') as file:
            return file.read()[-3000:]
    return ''


# ---------- getting everything ready ----------

def _path(entry) -> str:
    return os.path.join(DATA, 'models', entry[0], os.path.basename(entry[3]))


def missing(model: str) -> list:
    """The files of a model that are not here yet. A file only gets its real name when it is complete."""
    return [x for x in sentence_models.FILES[model] if not os.path.exists(_path(x))]


def installed() -> bool:
    return os.path.exists(os.path.join(CODE, 'ready'))


def ready(model: str) -> bool:
    return installed() and not missing(model)


def state(model: str) -> str:
    if ready(model):
        return 'Ready'
    if _state['background']:
        return 'Getting ready in the background, you can already press Generate'
    return f'Downloads {sum(x[4] for x in missing(model)) / 1000 ** 3:.0f} GB the first time you use it'


def _run(*command, folder: str | None = None, stopped=lambda: False) -> str:
    try:
        process = subprocess.Popen(command, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors='replace', env=os.environ | {'GIT_TERMINAL_PROMPT': '0'})
    except OSError as e:
        raise EngineError(f'Setting up the new models failed: {type(e).__name__}. Try again.')
    end = time.time() + LONGEST_INSTALL
    while True:
        try:
            output, errors = process.communicate(timeout=0.5)
            break
        except subprocess.TimeoutExpired:
            if stopped() or time.time() > end:
                process.kill()
                process.communicate()
                if stopped():
                    raise Stopped
                raise EngineError('Setting up the new models took too long. Try again.')
    if process.returncode:
        print(output + errors)
        raise EngineError('Setting up the new models failed. The reason is in the log of the notebook. The SDXL models still work.')
    return output


def _python() -> str:
    """The computer's own Python with a recent torch, like the one Colab comes with."""
    check = 'import sys, importlib.metadata as m; sys.exit(sys.version_info < (3, 10) or tuple(map(int, m.version("torch").split(".")[:2])) < (2, 5))'
    for python in filter(None, [os.environ.get('FOOOCUS_ENGINE_PYTHON'), '/usr/bin/python3', shutil.which('python3')]):
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            if subprocess.run([python, '-c', check], capture_output=True, timeout=60).returncode == 0:
                return python
    raise EngineError('The new models need Google Colab, or a Python with torch 2.5 or newer. The SDXL models still work.')


def _install(stopped=lambda: False):
    if installed():
        return
    python = _python()
    shutil.rmtree(CODE, ignore_errors=True)  # left over from a setup that was interrupted
    os.makedirs(ROOT, exist_ok=True)
    _run('git', 'clone', '-q', '--depth', '1', '-b', VERSION, 'https://github.com/Comfy-Org/ComfyUI.git', CODE, stopped=stopped)
    if _run('git', 'rev-parse', 'HEAD', folder=CODE).strip() != COMMIT:
        raise EngineError('The second engine is not the version that was tested, so it is not used. The SDXL models still work.')
    with open(os.path.join(CODE, 'requirements.txt'), encoding='utf-8') as file:  # without the examples and help texts of its own page
        needed = [x for x in file.read().splitlines() if not x.startswith(('comfyui-workflow-templates', 'comfyui-embedded-docs'))]
    with open(os.path.join(CODE, 'needed.txt'), 'w', encoding='utf-8') as file:
        file.write('\n'.join(needed))
    _run(python, '-m', 'pip', 'install', '-q', '-r', os.path.join(CODE, 'needed.txt'), stopped=stopped)
    with open(os.path.join(CODE, 'ready'), 'w', encoding='utf-8') as file:
        file.write(python)


def prepare(model: str, say=lambda percentage, text: None, stopped=lambda: False):
    """Installs the engine and downloads the model. Several callers share one download and all see how far it is."""
    while not ready(model):
        if _getting.acquire(timeout=0.5):
            try:
                return _get(model, say, stopped)
            finally:
                _state.update(percentage=0, text='')
                _getting.release()
        say(_state['percentage'], _state['text'])
        if stopped():
            raise Stopped


def _get(model: str, say, stopped):
    def tell(percentage, text):
        _state.update(percentage=percentage, text=text)
        say(percentage, text)

    files, done = missing(model), {}
    total = sum(x[4] for x in files)
    os.makedirs(DATA, exist_ok=True)
    if shutil.disk_usage(DATA).free < total + SPARE_DISK:
        raise EngineError(f'Not enough disk space: {model} needs {(total + SPARE_DISK) / 1000 ** 3:.0f} GB. In Colab, choose Runtime, "Disconnect and delete runtime", then start again.')
    tell(1, f'Setting up {model} ...')
    _install(stopped)

    def get(entry):
        _, repository, version, file, size, sha256 = entry

        def progress(fraction, desc=''):
            if stopped():
                raise Stopped
            done[file] = fraction * size

        for attempt in (1, 2, 3):
            try:
                return model_links.download(f'https://huggingface.co/{repository}/resolve/{version}/{urllib.parse.quote(file)}', _path(entry), None, sha256, progress)
            except model_links.LinkError as e:
                if attempt == 3:
                    raise EngineError(f'{model} could not be downloaded. {e}')
                time.sleep(attempt)

    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(get, x) for x in files]
        while concurrent.futures.wait(jobs, timeout=0.5).not_done:
            so_far = sum(list(done.values()))
            tell(int(1 + 89 * so_far / total), f'Downloading {model}: {so_far / 1000 ** 3:.1f} of {total / 1000 ** 3:.1f} GB')
        for job in jobs:
            job.result()


def prepare_in_background():
    """So the first picture does not have to wait. Problems are only noted: the first picture tries again and shows them."""
    def work():
        try:
            for model in sentence_models.NAMES:
                prepare(model)
            print('[New models] Ready.')
        except Exception as e:
            print(f'[New models] {e}')
        finally:
            _state['background'] = False

    _state['background'] = True
    threading.Thread(target=work, daemon=True).start()


# ---------- memory ----------

def _make_room():
    """Lets Fooocus' own models go. They are loaded again when the next SDXL picture needs them."""
    if 'modules.default_pipeline' in sys.modules:
        importlib.import_module('modules.default_pipeline').release()  # waits while another thread is still loading it
    gc.collect()
    management = sys.modules.get('ldm_patched.modules.model_management')
    if management is not None:
        management.soft_empty_cache()
    with contextlib.suppress(OSError, AttributeError):  # Linux only: gives freed memory back to the computer
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
        card = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10).stdout
        import psutil
        print(f'[New models] Free now: graphics memory {int(card.split()[0]) / 1024:.1f} GB, memory {psutil.virtual_memory().available / 1024 ** 3:.1f} GB')


# ---------- starting and stopping ----------

def _ask(path: str, data: dict | None = None, timeout: float = 30) -> dict:
    """Talks to the engine. Only this computer can reach it."""
    body = None if data is None else json.dumps(data).encode()
    request = urllib.request.Request(f'http://127.0.0.1:{_port}/api{path}', body, {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        text = answer.read()
    return json.loads(text) if text else {}


def running() -> bool:
    return _process is not None and _process.poll() is None


def stop():
    """Ends the engine, which gives all its memory back."""
    global _process, _loaded
    with _lock:
        process, _process, _loaded = _process, None, None
        if process is None:
            return
        process.terminate()
        try:
            process.wait(20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        with contextlib.suppress(OSError):
            os.remove(PROCESS_FILE)


atexit.register(stop)


def end_left_over():
    """When Fooocus was killed, its engine can still be there and hold the graphics memory. Runs once, before anything is loaded."""
    with contextlib.suppress(OSError, ValueError):
        with open(PROCESS_FILE, encoding='utf-8') as file:
            number = int(file.read())
        with open(f'/proc/{number}/cmdline', encoding='utf-8') as file:
            if os.path.join(CODE, 'main.py') in file.read():
                os.kill(number, signal.SIGTERM)
                for _ in range(50):
                    os.kill(number, 0)  # raises when it is gone
                    time.sleep(0.2)
                os.kill(number, signal.SIGKILL)


def _start(model: str, say, stopped):
    """One process per model: the graphics card has no room for two, and a new process starts with empty memory."""
    global _process, _loaded, _port
    if running() and _loaded == model:
        return
    say(91, f'Making room for {model} ...')
    stop()
    _make_room()
    with open(os.path.join(CODE, 'ready'), encoding='utf-8') as file:
        python = file.read().strip()
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        _port = probe.getsockname()[1]
    for folder in ('input', 'output'):
        os.makedirs(os.path.join(DATA, folder), exist_ok=True)
    say(92, f'Starting {model} ...')
    with open(LOG, 'w', encoding='utf-8') as log:
        # the last option: a repeated job would be answered from memory, with the name of a file that is already gone
        _process = subprocess.Popen([python, os.path.join(CODE, 'main.py'), '--listen', '127.0.0.1', '--port', str(_port), '--base-directory', DATA, '--disable-auto-launch',
                                     '--offline', '--disable-all-custom-nodes', '--preview-method', 'latent2rgb',
                                     '--force-output-rerun'], cwd=CODE, stdout=log, stderr=log, stdin=subprocess.DEVNULL)
    with open(PROCESS_FILE, 'w', encoding='utf-8') as file:
        file.write(str(_process.pid))
    end = time.time() + LONGEST_START
    while True:
        if stopped():
            stop()
            raise Stopped
        if not running() or time.time() > end:
            print(_log_end())
            stop()
            raise EngineError(f'{model} could not start. The reason is in the log of the notebook. The SDXL models still work.')
        with contextlib.suppress(OSError, ValueError):
            _ask('/system_stats', timeout=5)
            _loaded = model
            return
        time.sleep(0.5)


# ---------- drawing ----------

def _gone(model: str) -> EngineError:
    print(_log_end())
    stop()
    return EngineError(f'{model} ran out of memory and was closed. Try again, or use a smaller shape.')


def _result(record: dict, model: str) -> dict:
    """The output of a finished recipe, or its problem as a readable message."""
    status = record.get('status') or {}
    if status.get('status_str') == 'success':
        return record['outputs']['save']
    problems = [details for name, details in status.get('messages') or [] if name == 'execution_error']
    if not problems:
        raise Stopped
    text = f"{problems[0].get('exception_type', '')}: {problems[0].get('exception_message', '')}".strip()
    print(f'[New models] {text}')
    if 'OutOfMemory' in text or 'out of memory' in text:
        stop()  # whatever still fills the memory is gone afterwards
        raise EngineError('Not enough graphics memory for this picture. Try again, or use a smaller shape or fewer pictures.')
    raise EngineError(f'{model} had a problem: {text[:200]}')


def _follow(graph: dict, model: str, say, stopped) -> dict:
    """Hands a recipe to the engine and reports how far it is. `say` gets the part that is done (0 to 1), a text and a preview."""
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.client import connect
    client, asked_to_stop, end = uuid.uuid4().hex, 0.0, time.time() + LONGEST_PICTURE
    names = {'UNETLoader': f'Loading {model} ...', 'CLIPLoader': 'Loading the text reader ...', 'CLIPTextEncode': 'Reading your prompt ...', 'VAEDecode': 'Developing the picture ...',
             'TextGenerateV2': 'Writing ...', 'KSampler': 'Drawing ...', 'SamplerCustomAdvanced': 'Drawing ...'}
    if stopped():
        raise Stopped
    try:
        # the engine goes on talking after the result, and unread news hold up the goodbye until this time is over
        with connect(f'ws://127.0.0.1:{_port}/ws?clientId={client}', max_size=None, open_timeout=30, close_timeout=0.1) as events:
            try:
                number = _ask('/prompt', {'prompt': graph, 'client_id': client})['prompt_id']
            except urllib.error.HTTPError as e:
                print(e.read().decode(errors='replace')[:2000])
                raise EngineError(f'{model} did not accept this job. The reason is in the log of the notebook.')
            done, text, quiet = 0.0, 'Loading ...', time.time()
            while True:
                if stopped() and time.time() - asked_to_stop > 1:  # again and again, it does not hear a stop that comes before the job has begun
                    asked_to_stop = time.time()
                    _ask('/interrupt', {'prompt_id': number})
                if time.time() > end:
                    stop()
                    raise EngineError(f'{model} needed more than {LONGEST_PICTURE // 60} minutes, so it was stopped.')
                try:
                    message, quiet = events.recv(timeout=0.5), time.time()
                except TimeoutError:
                    if not running():
                        raise _gone(model)
                    if time.time() - quiet > SILENCE:  # the news could have been lost
                        quiet, record = time.time(), _ask(f'/history/{number}').get(number)
                        if record:
                            return _result(record, model)
                    continue
                if isinstance(message, bytes):
                    if message[:4] == b'\0\0\0\1':  # a preview: two numbers, then a JPEG
                        with contextlib.suppress(OSError):
                            say(done, text, np.array(Image.open(io.BytesIO(message[8:])).convert('RGB')))
                    continue
                kind, data = (lambda x: (x.get('type'), x.get('data') or {}))(json.loads(message))
                if data.get('prompt_id', number) != number:
                    continue
                if kind == 'progress' and data.get('max'):
                    step, steps = int(data['value']), int(data['max'])
                    done = step / steps
                    if graph.get(str(data.get('node')), {}).get('class_type') in ('KSampler', 'SamplerCustomAdvanced'):
                        text = f'Drawing step {step} of {steps}'
                    say(done, text, None)
                elif kind == 'executing' and data.get('node'):
                    text = names.get(graph.get(str(data['node']), {}).get('class_type'), text)
                    say(done, text, None)
                elif kind in ('execution_success', 'execution_error', 'execution_interrupted'):
                    for _ in range(20):  # the record is written right after the news
                        record = _ask(f'/history/{number}').get(number)
                        if record:
                            return _result(record, model)
                        time.sleep(0.1)
                    raise EngineError(f'{model} gave no picture. Try again.')
    except (ConnectionClosed, OSError) as e:
        time.sleep(1)
        if not running():
            raise _gone(model)
        raise EngineError(f'The connection to {model} was lost: {type(e).__name__}. Try again.')


def draw(plan, prompt: str, seed: int, say=lambda done, text, preview: None, stopped=lambda: False, preparing=lambda percentage, text: None) -> np.ndarray:
    """Draws one picture. Raises Stopped, or EngineError with a message for the page."""
    prepare(plan.model, preparing, stopped)
    with _lock:
        _start(plan.model, preparing, stopped)
        files, folder = [], os.path.join(DATA, 'input')
        try:
            for picture in plan.pictures:
                files.append(f'{uuid.uuid4().hex}.png')
                picture.save(os.path.join(folder, files[-1]))
            found = _follow(plan.recipe(prompt, seed, files), plan.model, say, stopped)['images'][0]
        finally:
            for file in files:
                with contextlib.suppress(OSError):
                    os.remove(os.path.join(folder, file))
        path = os.path.join(DATA, 'output', os.path.basename(found['filename']))
        with Image.open(path) as image:
            result = np.array(image.convert('RGB'))
        os.remove(path)
        return result


def write(idea: str, seed: int, model: str, say=lambda percentage, text: None) -> str:
    """Turns a short idea, in any language the reader knows, into a full description."""
    idea, never = (idea or '').strip(), lambda: False
    if not idea:
        raise EngineError('Type a short prompt first.')
    prepare(model, say, never)
    with _lock:
        _start(model, say, never)
        text = _follow(sentence_models.writer(idea, seed), model, lambda done, news, _: say(95, news), never)['text'][0]
    text = ' '.join(text.split())
    if text[:1] == text[-1:] == '"' and text.count('"') == 2:  # the whole answer is in quotation marks
        text = text[1:-1].strip()
    if not text:
        raise EngineError('No text came back. Try again.')
    return text
