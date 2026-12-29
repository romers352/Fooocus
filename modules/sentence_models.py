"""The models that read whole sentences: Z-Image Turbo for new pictures, FLUX.2 klein for changing a picture by telling it.

This file decides which model draws a job, writes the text it gets, and holds the recipes. Running them is up to
modules/sentence_engine.py. The recipes are the official ones for these two models, connection by connection.
"""
import html
import math
import re

import cv2
import numpy as np
from PIL import Image

import modules.flags as flags
from modules.sdxl_styles import apply_style, fooocus_expansion, get_random_style, legal_style_names, random_style_name
from modules.util import LORAS_PROMPT_PATTERN

Z_IMAGE = 'Z-Image Turbo'
FLUX = 'FLUX.2 klein'
SDXL = 'SDXL'
NAMES = (Z_IMAGE, FLUX)

# repository, exact version, file, size in bytes, SHA-256
_READER = ('text_encoders', 'Comfy-Org/Z-Image-Turbo', '6fc90a3b1b653e935a0d175e260736de25b84df5', 'split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors',
           5631994051, '72450b19758172c5a7273cf7de729d1c17e7f434a104a00167624cba94f68f15')
FILES = {
    Z_IMAGE: [
        _READER,
        ('diffusion_models', 'Comfy-Org/Z-Image-Turbo', '6fc90a3b1b653e935a0d175e260736de25b84df5', 'split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors',
         6201001296, 'be517ebd47c912a5626a588e1aeea43e6be4a43c0cdcd2b48a2a780d9f358635'),
        ('vae', 'Comfy-Org/Z-Image-Turbo', '6fc90a3b1b653e935a0d175e260736de25b84df5', 'split_files/vae/ae.safetensors',
         335304388, 'afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38'),
    ],
    FLUX: [
        _READER,
        ('diffusion_models', 'black-forest-labs/FLUX.2-klein-4b-fp8', '5b4408e59397a4a37ccb46afe426d8ed86379441', 'flux-2-klein-4b-fp8.safetensors',
         4070624520, '97ed34fe0567e436200f2faee3939b88f2b5d99f8af2a4dc16532c4245c0ccb6'),
        ('vae', 'Comfy-Org/Flux-2-Klein-4B', '5b3abca5c0dc1ecd4eaf3340868d09063fc1c965', 'split_files/vae/flux2-vae.safetensors',
         336211292, '868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3'),
    ],
}

# shown on the cards in Create
NOTES = {Z_IMAGE: 'Best at understanding sentences and writing words', FLUX: 'Fastest, and changes pictures by telling it', SDXL: 'All looks, LoRAs and your own models'}
FACTS = {
    Z_IMAGE: ['Write whole sentences: who, where, what happens', 'Put words for a sign in "quotes"', 'About 25 seconds per picture on free Colab'],
    FLUX: ['Write whole sentences: who, where, what happens', 'Looks at the pictures of your characters and places', 'About 13 seconds per picture on free Colab'],
}

MAX_PICTURES = 4  # pictures FLUX looks at for one new picture
PIXELS = 1024 * 1024
REFERENCE_PIXELS = 768 * 768  # smaller, every picture it looks at costs time
VARIATION = {flags.subtle_variation: 0.4, flags.strong_variation: 0.65}

# what a look adds after the user's own words; "Natural" adds nothing, so nothing gets in the way of understanding
LOOK_SENTENCES = {
    'Natural': '',
    'Photo': 'A realistic photograph with natural light and fine detail.',
    'Cinematic': 'It looks like a frame from a film, with dramatic light and a shallow depth of field.',
    'Film noir': 'A black-and-white film noir photograph with hard shadows and strong contrast.',
    'Product ad': 'A polished advertising photograph with clean studio light.',
    'Food': 'A professional food photograph, appetising, with soft side light.',
    'Fashion': 'A fashion magazine photograph with an elegant pose and refined light.',
    'Architecture': 'An architectural photograph with straight lines and clear daylight.',
    'Anime': 'Drawn as a detailed anime illustration with clean lines and vivid colours.',
    'Comic': 'Drawn as a comic book panel with bold ink outlines and flat colours.',
    '3D character': 'A cute 3D rendered character scene with soft shapes and soft light.',
    'Clay': 'Everything is made of modelling clay, like a stop-motion film.',
    'Fantasy': 'A fantasy painting with rich detail and magical light.',
    'Cyberpunk': 'A cyberpunk scene with neon light and wet reflections.',
    'Isometric': 'An isometric illustration seen from above at an angle, clean and tidy.',
    'Pixel art': 'Pixel art with clearly visible square pixels, like an old video game.',
    'Logo': 'A simple flat logo on a plain background.',
    'Sticker': 'A die-cut sticker with a thick white border on a plain background.',
    'Flat vector': 'A flat vector illustration with simple shapes and few colours.',
    'Travel poster': 'A vintage travel poster with flat colours and simple shapes.',
    'Watercolour': 'A watercolour painting with soft washes on textured paper.',
    'Ink': 'A Japanese ink drawing with loose brush strokes on light paper.',
    'Pencil': 'A pencil sketch with fine shading on white paper.',
    'Paper cut': 'A layered paper-cut scene with depth between the sheets.',
}

# short name -> what is written into the field
CHANGE_IDEAS = {'Evening': 'Make it evening with warm lamps', 'Winter': 'Make it winter with snow', 'Pencil drawing': 'Turn it into a pencil drawing', 'Red jacket': 'Give the person a red jacket',
                'Remove people': 'Remove the people in the background', 'New text': 'Change the text on the sign to "Open"'}


# ---------- which model draws ----------

def model_for(value, sdxl: str, seamless: bool = False, change: bool = False) -> str:
    """The model that can do this job. `value` reads one of the worker's inputs, `sdxl` is the SDXL model chosen last.

    The newer models draw and change pictures. Erasing, enlarging, repairing, outlines and patterns stay with SDXL.
    `change` says that the words tell what should be different, in the whole picture or in the painted part.
    """
    chosen = value('base_model')
    if chosen not in NAMES:
        return chosen
    if seamless:
        return sdxl
    if not value('input_image_checkbox'):
        return chosen
    if value('mixing_image_prompt_and_vary_upscale') or value('mixing_image_prompt_and_inpaint'):
        return sdxl  # two tools at once, a developer setting
    tab = value('current_tab')
    if change and tab == 'inpaint':
        return FLUX
    if tab == 'uov' and value('uov_input_image') is not None and value('uov_method') != flags.disabled:
        return Z_IMAGE if value('uov_method') in VARIATION else sdxl
    if tab == 'ip':
        kinds = {value(f'ip_type{slot}') for slot in ('', '_1', '_2', '_3') if value(f'ip_image{slot}') is not None}
        return chosen if not kinds else FLUX if kinds <= {flags.cn_ip, flags.cn_ip_face} else sdxl
    if tab == 'inpaint' and value('inpaint_input_image') is not None or tab == 'enhance' and value('enhance_input_image') is not None:
        return sdxl
    return chosen


# ---------- the text ----------

def sentences(*parts: str) -> str:
    """One text, with a full stop after the user's words when something follows them."""
    parts = [x.strip() for x in parts if x and x.strip()]
    return ' '.join(x if x[-1] in '.!?,;:…。！？' or x is parts[-1] else f'{x}.' for x in parts)


# an inch mark, like in 24" monitor, does not begin a quotation
_QUOTES = re.compile(r'(?<!\d)"([^"]+)"|“([^”]+)”|„([^“”]+)[“”]|«([^»]+)»|「([^」]+)」|(?<!\w)\'([^\']+)\'(?!\w)|‘([^’]+)’')
NO_WRITING = 'There is no writing anywhere in the picture.'


def quoted(text: str) -> list[str]:
    """Words the user wants to be written in the picture."""
    return [' '.join(next(filter(None, found)).split()) for found in _QUOTES.findall(text or '')]


def no_writing(negative: str, words: str) -> bool:
    return bool(re.search(r'\b(text|letters)\b', negative or '')) and not quoted(words)


def with_look(prompt: str, look: str | None, styles: list[str], rng) -> str:
    """The user's words first and unchanged, then the look as a sentence."""
    if look is not None:
        return sentences(prompt, LOOK_SENTENCES[look])
    for style in styles:  # an own mix: these texts were written for SDXL, but they are the only description there is
        if style == random_style_name:
            style = get_random_style(rng)
        if style != fooocus_expansion and style in legal_style_names:
            words, _, holds_prompt = apply_style(style, prompt)
            prompt = ' '.join(words) if holds_prompt else ', '.join(filter(None, [prompt.strip(), ' '.join(words)]))
    return prompt.strip()


def written(prompt: str, look: str | None, styles: list[str], notes: list[str], negative: str, rng, words: str | None = None) -> str:
    """Everything the model reads for one picture. `look` is the name of a built-in look, None for an own mix of styles.

    `words` are the user's own when the prompt was written by the AI.
    """
    text = with_look(LORAS_PROMPT_PATTERN.sub('', prompt), look, styles, rng)  # LoRAs are for SDXL, here the tag would only be read as words
    # it cannot be told what to avoid, except for this one thing that a normal sentence can say
    if no_writing(negative, prompt if words is None else words):
        notes = [*notes, NO_WRITING]
    return sentences(text, *notes)


def reference_note(kind: str, about: str) -> str:
    """What a picture in a project is for. `{n}` becomes its number."""
    about = ' '.join(about.split())
    return {'Character': f'Image {{n}} shows {about}: keep the same face, hair, body and clothes.',
            'Place': f'Image {{n}} shows the place, {about}: keep the same surroundings.',
            'Thing': f'Image {{n}} shows {about}: keep the same shape, material and colours.',
            'Before': 'Image {n} is the scene right before this one: keep the same surroundings, light and colours, but show the new moment.'}[kind]


# ---------- sizes ----------

def fitted(width: int, height: int, pixels: int = PIXELS) -> tuple[int, int]:
    """The same proportions with about this many pixels, in the steps of 16 that both models need."""
    if width % 16 == height % 16 == 0 and 0.9 * pixels <= width * height <= 1.1 * pixels and 0.25 <= width / height <= 4:
        return width, height  # fits as it is, so before and after line up exactly
    ratio = min(max(width / height, 0.25), 4)
    high = math.sqrt(pixels / ratio)
    near = lambda length: (math.floor(length / 16) * 16, math.ceil(length / 16) * 16)
    # of the four sizes around it the one that stretches the picture least
    return min(((w, h) for w in near(high * ratio) for h in near(high)), key=lambda size: abs(math.log(size[0] / size[1] / ratio)))


def resized(image: np.ndarray, size: tuple[int, int]) -> Image.Image:
    return Image.fromarray(np.asarray(image)[:, :, :3]).convert('RGB').resize(size, Image.Resampling.LANCZOS)


# ---------- recipes ----------

def _node(kind: str, **inputs) -> dict:
    return {'class_type': kind, 'inputs': inputs}


def _file(model: str, folder: str) -> str:
    return next(file.rsplit('/', 1)[-1] for kind, _, _, file, _, _ in FILES[model] if kind == folder)


def _start(model: str, prompt: str) -> dict:
    return {'file': _node('UNETLoader', unet_name=_file(model, 'diffusion_models'), weight_dtype='default'),
            'reader': _node('CLIPLoader', clip_name=_file(model, 'text_encoders'), type='lumina2' if model == Z_IMAGE else 'flux2'),
            'vae': _node('VAELoader', vae_name=_file(model, 'vae')),
            'yes': _node('CLIPTextEncode', clip=['reader', 0], text=prompt),
            'no': _node('ConditioningZeroOut', conditioning=['yes', 0])}


_END = {'picture': _node('VAEDecode', samples=['draw', 0], vae=['vae', 0]), 'save': _node('SaveImage', images=['picture', 0], filename_prefix='studio')}


def z_image(prompt: str, width: int, height: int, seed: int, source: str | None = None, strength: float = 1.0) -> dict:
    """With a source file it draws another version of that picture; `strength` says how far it may go."""
    start = _node('EmptySD3LatentImage', width=width, height=height, batch_size=1)
    if source:
        start = _node('VAEEncode', pixels=['before', 0], vae=['vae', 0])
    return _start(Z_IMAGE, prompt) | ({'before': _node('LoadImage', image=source)} if source else {}) | {
        'model': _node('ModelSamplingAuraFlow', model=['file', 0], shift=3.0),
        'size': start,
        'draw': _node('KSampler', model=['model', 0], positive=['yes', 0], negative=['no', 0], latent_image=['size', 0], seed=seed,
                      steps=8, cfg=1.0, sampler_name='res_multistep', scheduler='simple', denoise=strength if source else 1.0),
    } | _END


def flux(prompt: str, width: int, height: int, seed: int, pictures: list[str] = ()) -> dict:
    """With picture files it looks at them: "image 1" in the prompt is the first one."""
    graph, seen = _start(FLUX, prompt), {'yes': ['yes', 0], 'no': ['no', 0]}
    for number, file in enumerate(pictures, start=1):
        graph[f'image_{number}'] = _node('LoadImage', image=file)
        graph[f'latent_{number}'] = _node('VAEEncode', pixels=[f'image_{number}', 0], vae=['vae', 0])
        for name in seen:
            graph[f'{name}_{number}'] = _node('ReferenceLatent', conditioning=seen[name], latent=[f'latent_{number}', 0])
            seen[name] = [f'{name}_{number}', 0]
    return graph | {
        'size': _node('EmptyFlux2LatentImage', width=width, height=height, batch_size=1),
        'steps': _node('Flux2Scheduler', steps=4, width=width, height=height),
        'way': _node('KSamplerSelect', sampler_name='euler'),
        'seed': _node('RandomNoise', noise_seed=seed),
        'guide': _node('CFGGuider', model=['file', 0], positive=seen['yes'], negative=seen['no'], cfg=1.0),
        'draw': _node('SamplerCustomAdvanced', noise=['seed', 0], guider=['guide', 0], sampler=['way', 0], sigmas=['steps', 0], latent_image=['size', 0]),
    } | _END


def writer(model: str, system: str, text: str, length: int, seed: int = 0, temperature: float = 0.3) -> dict:
    """Uses the part that reads prompts, which is a small language model, to answer.

    The loaders of the drawing model stand here unused: what is not part of a job is the first to be thrown out of memory.
    """
    return {name: node for name, node in _start(model, '').items() if name in ('file', 'reader', 'vae')} | {
        'write': _node('TextGenerateV2', clip=['reader', 0], prompt=text, system_prompt=system, max_length=length, thinking=False, use_default_template=True, mtp='off',
                       sampling_mode='on', **{f'sampling_mode.{name}': value for name, value in dict(
                           temperature=temperature, top_k=20, top_p=0.9, min_p=0.0, repetition_penalty=1.05, presence_penalty=0.0, seed=seed).items()}),
        'save': _node('PreviewAny', source=['write', 0])}


# ---------- changing a picture without touching the rest ----------

# how much brightness (0 to 255) counts as a change. The model redraws the whole picture, so everything is a little different.
# ponytail: fixed numbers, measured on nothing but synthetic noise; adjust them here when real changes are missed or patches show
SEEN = 12
NOTHING, EVERYTHING = 0.0003, 0.5  # shares of the picture: one spot of 18 x 18 pixels in a picture of 1024 x 1024 is a change


def painted_box(mask: np.ndarray) -> tuple[int, int, int, int]:
    """The painted area with surroundings (left, top, right, bottom), so the model sees where it belongs."""
    height, width = mask.shape
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    top, bottom, left, right = rows[0], rows[-1] + 1, columns[0], columns[-1] + 1
    side = max(1.8 * (right - left), 1.8 * (bottom - top), 0.4 * min(width, height))

    def around(low, high, length):
        size = min(length, round(max(side, high - low)))
        start = min(max(0, round((low + high - size) / 2)), length - size)
        return int(start), int(start + size)

    (left, right), (top, bottom) = around(left, right, width), around(top, bottom, height)
    return left, top, right, bottom


def blend_painted(before: np.ndarray, after: np.ndarray, mask: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Puts the changed part back. Outside the painted area every pixel stays, and its edge is soft towards the inside."""
    left, top, right, bottom = box
    area = mask[top:bottom, left:right].astype(np.uint8)
    soft = max(1, min(area.shape) // 64)
    framed = cv2.copyMakeBorder(area, soft, soft, soft, soft, cv2.BORDER_REPLICATE)  # the edge of the picture is not an edge of the area
    part = np.clip(cv2.distanceTransform(framed, cv2.DIST_L2, 5)[soft:-soft, soft:-soft] / (soft + 1), 0, 1)[:, :, None]
    result = before.copy()
    new = np.asarray(resized(after, (right - left, bottom - top)), np.float32)
    result[top:bottom, left:right] = np.round(before[top:bottom, left:right] * (1 - part) + new * part)
    return result


def keep_unchanged(before: np.ndarray, after: np.ndarray, least: float = NOTHING) -> tuple[np.ndarray, float]:
    """Takes only the changed parts from the new picture. Returns it and which share of the picture changed.

    When no single spot is larger than `least`, nothing changed.
    """
    smooth = lambda x: cv2.GaussianBlur(x.astype(np.float32), (0, 0), 2.5)  # small noise disappears, real changes stay
    changed = (np.abs(smooth(after) - smooth(before)).max(axis=2) > SEEN).astype(np.uint8)
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    largest = max(cv2.connectedComponentsWithStats(changed)[2][1:, cv2.CC_STAT_AREA], default=0) / changed.size
    share = float(changed.mean()) if largest > least else 0.0
    if not 0 < share < EVERYTHING:
        return after, share
    part = cv2.GaussianBlur(cv2.dilate(changed, np.ones((33, 33), np.uint8)).astype(np.float32), (17, 17), 0)[:, :, None]
    return np.round(before * (1 - part) + after * part).astype(np.uint8), share


# ---------- one task of the worker ----------

class Plan:
    """What the engine has to do for one task: the model, the size, and the pictures it looks at."""

    def __init__(self, task):
        self.model = task.base_model_name
        width, height = re.findall(r'\d+', task.aspect_ratios_selection)[:2]
        width = task.overwrite_width if task.overwrite_width > 0 else int(width)
        height = task.overwrite_height if task.overwrite_height > 0 else int(height)
        self.width, self.height = (max(256, round(x / 16) * 16) for x in (width, height))
        self.strength, self.pictures, self.notes = 1.0, [], []
        self.painted = self.box = self.kept = None  # for changes: what was painted over, the part around it, and the picture to keep
        tab = task.current_tab if task.input_image_checkbox else None
        varies = tab == 'uov' and task.uov_input_image is not None and task.uov_method in VARIATION
        if varies:
            self.width, self.height = fitted(task.uov_input_image.shape[1], task.uov_input_image.shape[0])
        if self.model == Z_IMAGE and varies:
            self.strength = VARIATION[task.uov_method]
            self.pictures = [resized(task.uov_input_image, (self.width, self.height))]
        if self.model == FLUX and task.change and tab == 'inpaint':
            canvas = task.inpaint_input_image
            self.painted, self.kept = canvas['mask'][:, :, 0] > 127, canvas['image'][:, :, :3]
            self.box = left, top, right, bottom = painted_box(self.painted)
            self.width, self.height = fitted(right - left, bottom - top)
            self.pictures = [resized(self.kept[top:bottom, left:right], (self.width, self.height))]
        elif self.model == FLUX:
            given = [task.uov_input_image] if varies else [image for kind in (flags.cn_ip, flags.cn_ip_face) for image, *_ in task.cn_tasks[kind]] if tab == 'ip' else []
            changes = task.change and bool(given)  # the first picture is the one that changes, so it keeps every detail
            if changes and task.keep:
                self.kept = np.asarray(resized(given[0], (self.width, self.height)))
            pictures = (given + [image for _, image in task.references])[:MAX_PICTURES]
            self.pictures = [resized(x, fitted(x.shape[1], x.shape[0], PIXELS if changes and i == 0 else REFERENCE_PIXELS)) for i, x in enumerate(pictures)]
            if given and not changes:
                self.notes.append('Take over the subject and the style of image 1 in a new picture.' if len(given) == 1 else
                                  f'Combine the subjects and styles of images 1 to {min(len(given), MAX_PICTURES)} in one new picture.')
            self.notes += [note.replace('{n}', str(number)) for number, (note, _) in enumerate(task.references, start=len(given) + 1) if number <= MAX_PICTURES]

    def finished(self, image: np.ndarray) -> tuple[np.ndarray, bool]:
        """The drawn picture with everything that had to stay, and whether something is different at all."""
        if self.kept is None:
            return image, True
        if self.painted is None:
            image, share = keep_unchanged(self.kept, image)
            return image, share > 0
        image = blend_painted(self.kept, image, self.painted, self.box)
        return image, keep_unchanged(self.kept, image, min(NOTHING, 0.05 * float(self.painted.mean())))[1] > 0

    def recipe(self, prompt: str, seed: int, files: list[str]) -> dict:
        if self.model == Z_IMAGE:
            return z_image(prompt, self.width, self.height, seed, files[0] if files else None, self.strength)
        return flux(prompt, self.width, self.height, seed, files)


# ---------- parts of the page ----------

def info_html(model: str, state: str) -> str:
    if model not in NAMES:
        return ''
    facts = ''.join(f'<li>{html.escape(x)}</li>' for x in FACTS[model])
    return (f'<div class="model_info"><p class="state{" ready" if state == "Ready" else ""}">{html.escape(state)}</p><ul>{facts}</ul>'
            '<p>Upscaling, erasing, repairs and patterns are still done by SDXL. Changing between models takes about a minute.</p></div>')


def ideas_html() -> str:
    return '<div class="change_ideas">' + ''.join(
        f'<button type="button" data-text="{html.escape(x)}" onclick="studio_write(\'change_text\', this.dataset.text)">{html.escape(name)}</button>' for name, x in CHANGE_IDEAS.items()) + '</div>'
