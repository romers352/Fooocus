"""Logic behind the Studio layout: looks, prompt tools, image actions, multi-run jobs, history, compare.

Nothing in here creates UI components, so it can be tested without starting the app.
"""
import base64
import hashlib
import html
import io
import itertools
import json
import math
import os
import random
import re
import sys
import threading
import time
import urllib.parse
import zipfile
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import modules.config
import modules.flags as flags
from modules import sentence_models
from modules.util import generate_temp_filename

MAX_JOBS = 50
HISTORY_PAGE_SIZE = 40
IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.webp')

VARIATIONS = 'Make variations'
UPSCALE = 'Upscale'
REFERENCE = 'Use as reference'
EDIT = 'Edit part of it'
ERASE = 'Erase something'
FIX = 'Fix face and hands'
EXTEND = 'Extend the edges'
BACKGROUND = 'New background'
BLEND = 'Blend images'
CHANGE = 'Change it with words'
TOGETHER = 'Combine pictures'
# the tools on the right, one group is open at a time: name, what is in it, its actions
TOOL_GROUPS = {
    'change': ('Change', 'With words, as variations, another background', [CHANGE, VARIATIONS, BACKGROUND]),
    'repair': ('Repair', 'Face and hands, paint over a part, erase', [FIX, EDIT, ERASE]),
    'bigger': ('Make bigger', 'Sharper, or more picture around it', [UPSCALE, EXTEND]),
    'new': ('Make a new one from it', 'As a guide, blended, as an example, in words', [REFERENCE, BLEND]),
    'cut': ('Cut out', 'Remove the background', []),
}
ACTIONS = [action for _, _, actions in TOOL_GROUPS.values() for action in actions]
PAINT_ACTIONS = (EDIT, ERASE)

# action -> {option label: value handed to the worker}; the first option is the default
OPTIONS = {
    CHANGE: {'Keep the rest the same': 'Keep everything else the same.', 'Change freely': '', TOGETHER: ''},
    VARIATIONS: {'Subtle': flags.subtle_variation, 'Strong': flags.strong_variation},
    UPSCALE: {'2x': flags.upscale_2, '1.5x': flags.upscale_15, '2x fast': flags.upscale_fast},
    REFERENCE: {'Look and content': flags.cn_ip, 'Outlines': flags.cn_canny, 'Depth and shape': flags.cn_cpds},
    EXTEND: {'All sides': ['Left', 'Right', 'Top', 'Bottom'], 'Left and right': ['Left', 'Right'],
             'Top and bottom': ['Top', 'Bottom']},
    FIX: {'Face and hands': ['face', 'hand'], 'Face': ['face'], 'Hands': ['hand']},
}

HINTS = {
    CHANGE: 'FLUX changes the picture and keeps its shape.',
    VARIATIONS: 'Draws new versions of the picture.',
    UPSCALE: 'Makes the picture larger and sharper.',
    REFERENCE: 'Draws a new picture guided by this one.',
    EDIT: 'Paint over the part in the middle, then write what should be there. The rest stays exactly as it is.',
    ERASE: 'Paint over what should disappear, in the middle.',
    FIX: 'Finds faces or hands and redraws only those with more detail.',
    EXTEND: 'Adds more picture around the edges.',
    BLEND: 'Mixes your picture and the ones you add into a new one, 4 at most.',
    BACKGROUND: 'Keeps the subject and replaces what is behind it.',
}

# action -> label and example of its own field for words. The others need none
TOOL_WORDS = {
    CHANGE: ('What should change?', 'Make the jacket red'),
    EDIT: ('What should be there?', 'A red wool hat'),
    BACKGROUND: ('What should be behind it?', 'A beach at sunset'),
    VARIATIONS: ('What it shows (optional)', 'Empty: the words it was made with'),
    REFERENCE: ('What should the new picture show?', 'Empty: your words on the left'),
    BLEND: ('What should the new picture show?', 'Empty: your words on the left'),
}
_OWN_WORDS = ('What it shows (optional)', 'A cat on a sofa')  # nobody knows what an own picture was made with
TOOL_BUTTONS = {CHANGE: 'Change it', VARIATIONS: 'Draw variations', UPSCALE: 'Upscale it', FIX: 'Repair it', EDIT: 'Change the painted part', ERASE: 'Erase it',
                EXTEND: 'Extend it', BACKGROUND: 'Replace the background', REFERENCE: 'Draw a new picture', BLEND: 'Blend them'}
CHOSEN, OWN = 'The chosen picture', 'My own picture'  # what the tools work on
MAX_EXAMPLES = 4

# who does it while one of the models that read sentences is chosen, everything else is done by SDXL
_DRAWN_BY = {CHANGE: '', VARIATIONS: ' Z-Image draws them.', REFERENCE: ' FLUX does this, outlines and depth are done by SDXL.', BLEND: ' FLUX does this.', EDIT: ' FLUX does this.'}

# closest size SDXL was trained on for each common use
SIZE_PRESETS = {
    'Classic 9:7': '1152*896',
    'Square 1:1': '1024*1024',
    'Post 4:5': '896*1088',
    'Story 9:16': '768*1344',
    'Photo 3:2': '1216*832',
    'Tall 2:3': '832*1216',
    'Wide 16:9': '1344*768',
    'Banner 21:9': '1536*640',
}

# one click sets these styles; the picture of the last style stands for the look
LOOKS = {
    'Natural': None,  # the styles from the config
    'Photo': ['Fooocus V2', 'Fooocus Negative', 'Fooocus Photograph'],
    'Cinematic': ['Fooocus V2', 'Fooocus Cinematic'],
    'Film noir': ['Fooocus V2', 'Photo Film Noir'],
    'Product ad': ['Fooocus V2', 'Ads Advertising'],
    'Food': ['Fooocus V2', 'Ads Food Photography'],
    'Fashion': ['Fooocus V2', 'Ads Fashion Editorial'],
    'Architecture': ['Fooocus V2', 'Misc Architectural'],
    'Anime': ['Fooocus V2', 'Fooocus Masterpiece', 'SAI Anime'],
    'Comic': ['Fooocus V2', 'SAI Comic Book'],
    '3D character': ['Fooocus V2', 'Adorable 3D Character'],
    'Clay': ['Fooocus V2', 'SAI Craft Clay'],
    'Fantasy': ['Fooocus V2', 'SAI Fantasy Art'],
    'Cyberpunk': ['Fooocus V2', 'Futuristic Cyberpunk Cityscape'],
    'Isometric': ['Fooocus V2', 'SAI Isometric'],
    'Pixel art': ['Fooocus V2', 'SAI Pixel Art'],
    'Logo': ['Logo Design'],
    'Sticker': ['Sticker Designs'],
    'Flat vector': ['Simple Vector Art'],
    'Travel poster': ['Mk Vintage Travel Poster'],
    'Watercolour': ['Watercolor 2'],
    'Ink': ['Japanese Ink Drawing'],
    'Pencil': ['Pencil Sketch Drawing'],
    'Paper cut': ['Papercraft Papercut Shadow Box'],
}

# name -> (preset, what it is good at)
MODEL_CARDS = {
    'All-round': ('default', 'People, places, objects'),
    'Photo': ('realistic', 'Looks like a real photo'),
    'Anime': ('anime', 'Drawn characters'),
    'Artistic': ('playground_v2.5', 'Strong light and colour'),
    'SDXL original': ('sai', 'Plain, follows styles well'),
    'Fast': ('lightning', 'Few steps, good quality'),
    'Fastest': ('lcm', 'For quick tries'),
}
OWN_MODEL = 'file:'

EXAMPLE_PROMPTS = [
    ('Photo', 'portrait of an elderly fisherman, weathered face, 85mm photo'),
    ('Product ad', 'a ceramic coffee mug on a wooden table, soft morning light'),
    ('Cinematic', 'a lighthouse on a cliff during a storm, waves crashing'),
    ('Isometric', 'cutaway of a small modern house with a garden'),
    ('Anime', 'a cozy bookshop on a rainy street at night, warm windows'),
    ('3D character', 'a tiny robot watering a plant'),
]

# phrases the prompt builder adds to the end of the prompt
BUILDER = {
    'Light': ['golden hour light', 'soft window light', 'studio lighting', 'neon light', 'moonlight', 'backlit',
              'dramatic shadows', 'overcast light'],
    'Camera': ['close-up', 'wide angle', 'full body shot', 'bird\'s-eye view', 'low angle', 'macro photo',
               'shallow depth of field', 'long exposure'],
    'Mood': ['peaceful', 'mysterious', 'joyful', 'dramatic', 'nostalgic', 'futuristic', 'elegant', 'playful'],
    'Colour': ['muted colours', 'vivid colours', 'pastel colours', 'monochrome', 'warm tones', 'cool tones',
               'black and gold', 'earth tones'],
    'Place': ['in a forest', 'by the sea', 'in a city street', 'in the mountains', 'in a cozy room',
              'plain white background', 'in outer space', 'in a desert'],
}

# label -> phrases for the negative prompt
AVOID = {
    'Text and logos': ['text', 'watermark', 'signature', 'logo'],
    'Bad hands': ['deformed hands', 'extra fingers', 'missing fingers'],
    'Blur': ['blurry', 'out of focus'],
    'Cut-off subject': ['cropped', 'out of frame'],
    'Crowds': ['crowd', 'extra people'],
    'Noise': ['grainy', 'jpeg artifacts'],
}

SURPRISE = (
    ['an old sailor', 'a red fox', 'a glass greenhouse', 'a vintage motorcycle', 'a street musician', 'a paper dragon',
     'a floating island', 'an astronaut', 'a clockmaker', 'a snowy owl', 'a hidden waterfall', 'a ballet dancer',
     'a wooden sailboat', 'a night market stall', 'a sleeping giant', 'a stack of antique books'],
    ['in a misty forest', 'on a quiet beach', 'in a neon-lit alley', 'on a mountain ridge', 'inside a grand library',
     'under a starry sky', 'in a sunflower field', 'on a rainy balcony', 'beside a frozen lake', 'in an old workshop'],
    ['golden hour light', 'soft fog', 'dramatic shadows', 'warm lantern light', 'moonlight', 'vivid colours',
     'muted colours', 'reflections on wet ground'],
)

EDITOR_EMPTY = '<div class="preview empty"><p>Add an image on the left, or open one from Create or History</p></div>'
HISTORY_EMPTY = '<div class="empty"><p>Click an image to see it larger and how it was made</p></div>'

ERASE_PROMPT = 'empty background, seamless continuation of the surroundings'
FIX_DETAILS = {'face': 'detailed face, clear eyes, natural skin', 'hand': 'detailed hand, five fingers'}

# order of the inputs in each of the worker's enhance tabs
ENHANCE_FIELDS = ['enabled', 'find', 'prompt', 'negative_prompt', 'mask_model', 'cloth_category', 'sam_model',
                  'text_threshold', 'box_threshold', 'max_detections', 'disable_initial_latent', 'engine', 'strength',
                  'respective_field', 'erode_or_dilate', 'invert']


class StudioError(ValueError):
    """A problem the user can fix. The message is shown in the UI."""


def option_choices(action) -> list[str]:
    return list(OPTIONS.get(action, {}))


def action_hint(action: str, base_model: str, option: str | None = None) -> str:
    if action == CHANGE and option == TOGETHER:
        return 'Your picture is image 1, the ones you add are image 2 to 4. For example: "Put the hat from image 2 on the person in image 1".'
    return HINTS[action] + (_DRAWN_BY.get(action, ' SDXL does this.') if base_model in sentence_models.NAMES else '')


def size_choices() -> list[str]:
    return [name for name, size in SIZE_PRESETS.items()
            if modules.config.add_ratio(size) in modules.config.available_aspect_ratios_labels]


def size_name(aspect_ratio_label: str) -> str | None:
    return next((name for name in size_choices() if modules.config.add_ratio(SIZE_PRESETS[name]) == aspect_ratio_label), None)


def look_styles(name: str) -> list[str]:
    return list(LOOKS[name] or modules.config.default_styles)


def look_name(styles) -> str | None:
    styles = set(styles or [])
    return next((name for name in LOOKS if set(look_styles(name)) == styles), None)


def look_sample(name: str) -> str:
    """File name of the picture for a look, in sdxl_styles/samples."""
    style = LOOKS[name][-1] if LOOKS[name] else 'Fooocus V2'
    return style.lower().replace(' ', '_') + '.jpg'


def with_phrases(text: str | None, chosen, known) -> str:
    """Puts the chosen phrases at the end of the text and removes the other known ones. The user's words stay as they are."""
    known = {phrase.lower() for phrase in known}
    own = ','.join(part for part in (text or '').split(',') if part.strip().lower() not in known).rstrip(' ,')
    return ', '.join([own] * bool(own) + list(chosen))


def build_prompt(text: str | None, *chosen) -> str:
    return with_phrases(text, itertools.chain(*[x or [] for x in chosen]), itertools.chain(*BUILDER.values()))


def build_negative_prompt(text: str | None, chosen) -> str:
    return with_phrases(text, itertools.chain(*[AVOID[x] for x in chosen or []]), itertools.chain(*AVOID.values()))


def surprise(words: str | None, last: str | None) -> tuple[str, str]:
    """New words, and what of them was made up. Words the user wrote stay, only place and light are added or replaced."""
    words = (words or '').strip()
    own = words.removesuffix(last or '').rstrip(' ,') if last else words
    subject, place, light = (random.choice(options) for options in SURPRISE)
    made_up = f'{place}, {light}' if own else f'{subject} {place}, {light}'
    return f'{own} {made_up}' if own else made_up, made_up


def takes_more(action: str | None, option: str | None) -> bool:
    """Whether several pictures become one."""
    return action == BLEND or action == CHANGE and option == TOGETHER


def tool_field(action: str, own: bool) -> tuple[str, str] | None:
    """Label and example of the field for words, None when the tool needs none. `own` means that the user added the picture."""
    return _OWN_WORDS if own and action in (VARIATIONS, UPSCALE, FIX, EXTEND) else TOOL_WORDS.get(action)


def tool_words(action: str, words: str | None, made_with: str | None, left: str | None, own: bool = False) -> str:
    """The words a tool works with: its own, or those the picture was made with, or those for new pictures."""
    words = ' '.join((words or '').split()) if tool_field(action, own) else ''  # the field of another tool may still hold something
    if action in (EDIT, BACKGROUND) and not words:
        raise StudioError(f'Write first: {TOOL_WORDS[action][0]} For example "{TOOL_WORDS[action][1].lower()}".')
    return words or ((left if action in (REFERENCE, BLEND) else made_with) or '').strip()


@lru_cache(maxsize=None)
def _preset(name: str) -> dict:
    return modules.config.try_get_preset_content(MODEL_CARDS[name][0])


def model_choices() -> list[tuple[str, str]]:
    """The model cards: Fooocus' presets, then every other model file."""
    names = [name for name, (preset, _) in MODEL_CARDS.items() if preset in modules.config.available_presets]
    known = {_preset(name).get('default_model') for name in names}
    return [(name, name) for name in names] + [(os.path.splitext(os.path.basename(x))[0], OWN_MODEL + x) for x in modules.config.model_filenames if x not in known]


def card_model(name: str) -> str | None:
    return _preset(name).get('default_model')


def model_card(base_model: str, performance: str) -> str:
    """The card that belongs to these settings. Three presets use the same file and differ in speed only."""
    names = [name for name, value in model_choices() if name == value and _preset(name).get('default_model') == base_model]
    return next((name for name in names if _preset(name).get('default_performance') == performance), names[0] if names else OWN_MODEL + base_model)


def load_image(path: str) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert('RGB'))


def load_images(paths) -> tuple[list[np.ndarray], list[str]]:
    """Returns the readable images and the names of the files that could not be read."""
    images, failed = [], []
    for path in paths or []:
        try:
            images.append(load_image(path))
        except (OSError, ValueError, Image.DecompressionBombError):
            failed.append(os.path.basename(path))
    return images, failed


def parse_prompt_queue(text: str | None) -> list[str]:
    return [line.strip() for line in (text or '').splitlines() if line.strip()]


_CHOICES = re.compile(r'\{([^{}]*\|[^{}]*)\}')


def mix_prompt(prompt: str) -> dict[str, str]:
    """Writes out every combination of "a {red|blue} car {at dawn|at night}". Returns prompt -> caption."""
    groups = [list(dict.fromkeys(x.strip() for x in group.split('|'))) for group in _CHOICES.findall(prompt)]
    if not groups:
        return {prompt: prompt}
    if math.prod(map(len, groups)) > MAX_JOBS:
        raise StudioError(f'These choices make {math.prod(map(len, groups))} pictures. The limit is {MAX_JOBS} at a time.')
    result = {}
    for words in itertools.product(*groups):
        left = iter(words)
        text = ' '.join(_CHOICES.sub(lambda _: next(left), prompt).split())
        result[re.sub(r'\s+([,.;:!?])', r'\1', text)] = ' · '.join(filter(None, words)) or 'without'
    return result


def cut_out(image: np.ndarray) -> np.ndarray:
    """Returns the image as RGBA with the background made transparent."""
    from rembg import new_session, remove
    return remove(image, session=new_session('isnet-general-use'))


def subject_mask(image: np.ndarray) -> np.ndarray:
    alpha = cut_out(image)[:, :, 3]
    return np.repeat(alpha[:, :, None], 3, axis=2)


def save_cut_out(image: np.ndarray) -> str:
    _, path, _ = generate_temp_filename(folder=modules.config.path_outputs, extension='png')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(cut_out(image)).save(path)
    return path


def has_painted_area(canvas) -> bool:
    return isinstance(canvas, dict) and canvas.get('mask') is not None and bool(np.any(canvas['mask'][:, :, 0] > 127))


def action_overrides(action: str, option: str | None, image: np.ndarray, prompt: str = '') -> dict:
    """Worker inputs that make the chosen action run on this image. Keys are names from the UI's ctrls."""
    options = OPTIONS.get(action, {})
    value = options.get(option, next(iter(options.values()), None))
    base = {'input_image_checkbox': True,
            'mixing_image_prompt_and_vary_upscale': False, 'mixing_image_prompt_and_inpaint': False}

    if action == VARIATIONS:
        return base | {'current_tab': 'uov', 'uov_method': value, 'uov_input_image': image}

    if action == UPSCALE:
        # upscaling the same image again gives practically the same result
        return base | {'current_tab': 'uov', 'uov_method': value, 'uov_input_image': image, 'image_number': 1}

    if action == REFERENCE:
        stop, weight = flags.default_parameters[value]
        return base | {'current_tab': 'ip', 'ip_image': image, 'ip_stop': stop, 'ip_weight': weight, 'ip_type': value}

    if action == EDIT:
        # image and mask come from the paint canvas
        return base | {'current_tab': 'inpaint'}

    if action == ERASE:
        # no styles: they add detail, and the erased spot should stay empty
        return base | {'current_tab': 'inpaint', 'style_selections': [], 'inpaint_additional_prompt': '',
                       'outpaint_selections': [], 'inpaint_engine': modules.config.default_inpaint_engine_version,
                       'inpaint_disable_initial_latent': True, 'inpaint_strength': 1.0,
                       'inpaint_respective_field': 0.618, 'inpaint_advanced_masking_checkbox': False,
                       'invert_mask_checkbox': False, 'inpaint_erode_or_dilate': 8}

    if action == FIX:
        fix = base | {'current_tab': 'enhance', 'enhance_input_image': image, 'enhance_checkbox': True,
                      'enhance_uov_method': flags.disabled, 'image_number': 1}
        for tab in range(modules.config.default_enhance_tabs):
            fix[f'enhance_{tab}_enabled'] = tab < len(value)
        for tab, part in enumerate(value[:modules.config.default_enhance_tabs]):
            # same values as Fooocus' own "Improve Detail" method
            fix |= {f'enhance_{tab}_{name}': setting for name, setting in dict(
                find=part, prompt=', '.join(filter(None, [prompt.strip(), FIX_DETAILS[part]])), negative_prompt='',
                mask_model='sam', disable_initial_latent=False, engine='None', strength=0.5, respective_field=0.0,
                erode_or_dilate=0, invert=False).items()}
        return fix

    canvas = {'image': image, 'mask': np.zeros_like(image)}
    inpaint = base | {'current_tab': 'inpaint', 'inpaint_input_image': canvas, 'inpaint_additional_prompt': '',
                      'inpaint_engine': modules.config.default_inpaint_engine_version, 'inpaint_strength': 1.0,
                      'inpaint_erode_or_dilate': 0}

    if action == EXTEND:
        return inpaint | {'outpaint_selections': list(value), 'inpaint_disable_initial_latent': False,
                          'inpaint_respective_field': 0.618, 'inpaint_advanced_masking_checkbox': False,
                          'invert_mask_checkbox': False}

    if action == BACKGROUND:
        return inpaint | {'outpaint_selections': [], 'inpaint_disable_initial_latent': True,
                          'inpaint_respective_field': 0.0, 'inpaint_advanced_masking_checkbox': True,
                          'inpaint_mask_image': subject_mask(image), 'invert_mask_checkbox': True}

    raise StudioError('Choose what to do with your image.')


def change_prompt(words: str | None, option: str | None) -> str:
    """The sentence FLUX gets."""
    words = ' '.join((words or '').split())
    if not words:
        raise StudioError('Write what should change first, for example "make the jacket red".')
    keep = OPTIONS[CHANGE].get(option, OPTIONS[CHANGE]['Keep the rest the same'])
    return sentence_models.sentences(words, keep)


def change_overrides(images: list[np.ndarray]) -> dict:
    """Changes the first picture, the others are there to take something from."""
    height, width = images[0].shape[:2]
    width, height = sentence_models.fitted(width, height)
    return _picture_slots(images) | {'base_model': sentence_models.FLUX, 'overwrite_width': width, 'overwrite_height': height,
                                     'style_selections': look_styles('Natural'), 'negative_prompt': ''}


def _check_count(name: str, images: list):
    slots = modules.config.default_controlnet_image_count
    if not 2 <= len(images) <= slots:
        raise StudioError(f'"{name}" needs 2 to {slots} images. You added {len(images)}. '
                          'Use "Pictures to add" for the others.')


def blend_overrides(images: list[np.ndarray]) -> dict:
    _check_count(BLEND, images)
    return _picture_slots(images)


def _picture_slots(images: list[np.ndarray]) -> dict:
    slots = modules.config.default_controlnet_image_count
    stop, weight = flags.default_parameters[flags.cn_ip]
    result = {'input_image_checkbox': True, 'current_tab': 'ip',
              'mixing_image_prompt_and_vary_upscale': False, 'mixing_image_prompt_and_inpaint': False}
    for slot in range(slots):
        suffix = f'_{slot}' if slot else ''
        result |= {f'ip_image{suffix}': images[slot] if slot < len(images) else None, f'ip_stop{suffix}': stop,
                   f'ip_weight{suffix}': weight, f'ip_type{suffix}': flags.cn_ip}
    return result


def with_values(args: list, index: dict[str, int], values: dict) -> list:
    """A copy of the worker's arguments with some of them replaced."""
    job = list(args)
    for name, value in values.items():
        job[index[name]] = value
    return job


def build_jobs(args: list, index: dict[str, int], action: str | None, option: str | None,
               image: np.ndarray | None, batch: list[np.ndarray], prompts: list[str], looks=()) -> list[list]:
    """Expands one click on Generate into one argument list per image, look and prompt."""
    images = batch or ([image] if image is not None else [None])
    prompts = prompts or [args[index['prompt']]]
    mixed = {text: len(mix) > 1 for mix in map(mix_prompt, prompts) for text in mix}
    prompts = [text for prompt in prompts for text in mix_prompt(prompt)]
    looks = list(looks or [None])

    if images[0] is not None:
        together = takes_more(action, option)
        if together:
            images = [([image] if image is not None else []) + batch]
        if action == CHANGE:
            looks = [None]  # it keeps the look of the picture
            if together:
                _check_count(TOGETHER, images[0])
        if action == ERASE:
            prompts, looks = [ERASE_PROMPT], [None]
        if action in PAINT_ACTIONS:
            if batch:
                raise StudioError(f'"{action}" works on one image at a time. Remove the extra images first.')
            if not has_painted_area(args[index['inpaint_input_image']]):
                raise StudioError('Paint over the part you want to change first, in the middle.')

    runs = len(images) * len(looks) * len(prompts)
    if runs > MAX_JOBS:
        raise StudioError(f'That is {runs} runs. The limit is {MAX_JOBS} at a time.')

    jobs = []
    for source, look, prompt in itertools.product(images, looks, prompts):
        values = {'prompt': prompt}
        if source is not None:
            values |= blend_overrides(source) if action == BLEND else change_overrides(source if together else [source]) if action == CHANGE \
                else action_overrides(action, option, source, prompt)
        if look is not None:  # every look gets the same seed, so the pictures can be compared
            values |= {'style_selections': look_styles(look), 'image_number': 1}
        if mixed.get(prompt):
            values['image_number'] = 1
        jobs.append(with_values(args, index, values))
    return jobs


def job_label(job: list, index: dict[str, int], prompts, looks) -> str | None:
    """Caption for the results of a job, when one click makes pictures from several looks or prompts."""
    captions = {text: caption for prompt in prompts for text, caption in mix_prompt(prompt).items()}
    parts = [look_name(job[index['style_selections']])] if looks else []
    if len(captions) > 1:
        parts.append(captions.get(job[index['prompt']]))
    return ' · '.join(filter(None, parts)) or None


# worker inputs that make up a look, and the names Fooocus' own logs use for them
_SETTINGS = {'negative_prompt': 'negative_prompt', 'performance_selection': 'performance', 'guidance_scale': 'guidance_scale',
             'sharpness': 'sharpness', 'base_model': 'base_model', 'refiner_model': 'refiner_model', 'refiner_switch': 'refiner_switch',
             'sampler_name': 'sampler', 'scheduler_name': 'scheduler', 'vae_name': 'vae', 'image_number': 'image_number'}


def settings_from_args(args: list, index: dict[str, int], prompt: str) -> dict:
    """The settings in the page, written like in Fooocus' logs, so they can be loaded again later."""
    settings = {name: args[index[key]] for key, name in _SETTINGS.items()}
    width, height = re.findall(r'\d+', args[index['aspect_ratios_selection']])[:2]
    settings |= {'prompt': prompt, 'styles': str(list(args[index['style_selections']])), 'resolution': f'({width}, {height})'}
    for i in range(modules.config.default_max_lora_number):
        enabled, name, weight = (args[index[f'lora_{part}_{i}']] for part in ('enabled', 'model', 'weight'))
        settings[f'lora_combined_{i + 1}'] = f'{bool(enabled)} : {name} : {weight}'
    return settings


# ---------- saved prompts and favourites ----------

_library_lock = threading.Lock()


def _library_path(root: str) -> str:
    return os.path.join(root, 'studio', 'library.json')


def read_library(root: str) -> dict:
    """Saved and last used prompts (newest first), favourites, albums, notes, looks, models and switches. Images are paths inside the outputs folder."""
    library = {'prompts': [], 'recent': [], 'favourites': [], 'albums': {}, 'notes': {}, 'looks': [], 'models': [], 'language': '', 'project': '',
               'understand': True, 'internet': True}
    try:
        with open(_library_path(root), encoding='utf-8') as file:
            stored = json.load(file)
        for key, empty in library.items():
            if not isinstance(stored.get(key, empty), type(empty)):
                raise ValueError(key)
            library[key] = stored.get(key, empty)
        for key in ('prompts', 'recent', 'favourites'):
            library[key] = [x for x in library[key] if isinstance(x, str)]
    except FileNotFoundError:
        pass
    except (ValueError, AttributeError, TypeError):
        # keep the damaged file, so nothing is lost when the next change writes a new one
        os.replace(_library_path(root), f'{_library_path(root)}.damaged-{int(time.time())}')
    return library


def change_library(root: str, update) -> dict:
    with _library_lock:
        library = read_library(root)
        update(library)
        path = _library_path(root)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + '.new', 'w', encoding='utf-8') as file:
            json.dump(library, file, ensure_ascii=False, indent=1)
        os.replace(path + '.new', path)
        return library


def _change_library(root: str, key: str, value: str, keep: bool) -> list[str]:
    return change_library(root, lambda library: library.update({key: [value] * keep + [x for x in library[key] if x != value]}))[key]


def save_prompt(root: str, text: str | None) -> list[str]:
    text = (text or '').strip()
    if not text:
        raise StudioError('Type a prompt first.')
    return _change_library(root, 'prompts', text, True)


def remember_words(root: str, prompts: list[str]):
    """The list "Last used"."""
    new = list(dict.fromkeys(x.strip() for x in prompts if x and x.strip()))[:10]
    if new:
        change_library(root, lambda library: library.update(recent=(new + [x for x in library['recent'] if x not in new])[:10]))


def saved_html(library: dict) -> str:
    """Saved and last used words. One click puts them into the field, that needs no server."""
    use = lambda text: (f'<button type="button" class="words" data-text="{html.escape(text)}" onclick="studio_words(this.dataset.text)" '
                        f'title="{html.escape(text[:600])}">{html.escape(text[:200])}</button>')
    delete = lambda text: (f'<button type="button" class="remove" data-text="{html.escape(text)}" onclick="studio_send(\'words_delete\', this.dataset.text)" '
                           f'aria-label="Delete: {html.escape(text[:60])}" title="Delete"></button>')
    saved, recent = library['prompts'], [x for x in library['recent'] if x not in library['prompts']]
    if not saved and not recent:
        return '<p class="quiet_text">Press Save, and your words wait for you here. The last ones you used are listed too.</p>'
    return ''.join(f'<h4>{title}</h4><ul class="word_list">{"".join(f"<li>{use(x)}{delete(x) if may_delete else str()}</li>" for x in texts)}</ul>'
                   for title, texts, may_delete in (('Saved', saved, True), ('Last used', recent, False)) if texts)


def ideas_html(ideas: list[str]) -> str:
    return '<ul class="word_list">' + ''.join(f'<li><button type="button" class="words" data-text="{html.escape(x)}" onclick="studio_words(this.dataset.text)">{html.escape(x)}</button></li>'
                                              for x in ideas) + '</ul>'


def delete_prompt(root: str, text: str | None) -> list[str]:
    if not text:
        raise StudioError('Choose a saved prompt first.')
    return _change_library(root, 'prompts', text, False)


def _relative(root: str, path: str) -> str:
    """Path inside the outputs folder. Refuses everything outside it and the Studio's own files."""
    relative = os.path.relpath(os.path.realpath(path), os.path.realpath(root)).replace(os.sep, '/')
    if relative.startswith('../') or relative.startswith('studio/') or os.path.isabs(relative):
        raise StudioError('That file is not one of your saved images.')
    return relative


def toggle_favourite(root: str, path: str) -> bool:
    relative = _relative(root, path)
    keep = relative not in read_library(root)['favourites']
    _change_library(root, 'favourites', relative, keep)
    return keep


# ---------- own looks ----------

def save_look(root: str, name: str | None, path: str) -> list[dict]:
    """Keeps the styles, model and settings a picture was made with. The picture becomes the look's card."""
    name = ' '.join((name or '').split())[:30]
    if not name:
        raise StudioError('Give your look a name first.')
    if name in LOOKS:
        raise StudioError(f'There already is a built-in look called {name}.')
    settings = saved_settings(path)
    if not settings:
        raise StudioError('This image has no saved settings.')
    keep = set(_SETTINGS.values()) - {'image_number'} | {'styles', 'adm_guidance', 'refiner_swap_method', 'adaptive_cfg', 'clip_skip', 'freeu'}
    picture = f'studio/looks/{hashlib.sha256((name + str(time.time())).encode()).hexdigest()[:16]}.jpg'
    os.makedirs(os.path.dirname(os.path.join(root, picture)), exist_ok=True)
    with Image.open(path) as image:
        ImageOps.fit(image.convert('RGB'), (256, 256)).save(os.path.join(root, picture), quality=88)
    look = {'name': name, 'picture': picture, 'settings': {k: str(v) for k, v in settings.items() if k in keep or k.startswith('lora_combined_')}}
    return change_library(root, lambda library: library.update(looks=[look] + [x for x in library['looks'] if x.get('name') != name]))['looks']


def own_looks_html(root: str, chosen: str | None = '') -> str:
    link = lambda look: html.escape('file=' + urllib.parse.quote(os.path.abspath(os.path.join(root, look['picture'])).replace(os.sep, '/')))
    cards = ''.join(f'<button type="button" class="own_look{" selected" if x["name"] == chosen else ""}" data-name="{html.escape(x["name"])}" '
                    f'onclick="studio_send(\'look_pick\', this.dataset.name)"><img src="{link(x)}" alt=""><span>{html.escape(x["name"])}</span></button>'
                    for x in read_library(root)['looks'])
    return f'<p class="label">My looks</p><div class="own_looks">{cards}</div>' if cards else ''


def own_look(root: str, name: str | None) -> dict:
    look = next((x for x in read_library(root)['looks'] if x.get('name') == name), None)
    if look is None:
        raise StudioError('Choose one of your looks first.')
    return look


def delete_look(root: str, name: str | None) -> list[dict]:
    own_look(root, name)
    return change_library(root, lambda library: library.update(looks=[x for x in library['looks'] if x.get('name') != name]))['looks']


# ---------- albums and notes ----------

def add_to_album(root: str, name: str | None, paths: list[str]) -> int:
    """Creates the album when it is new. Returns how many pictures it holds."""
    name = ' '.join((name or '').split())[:40]
    if not name:
        raise StudioError('Type a name for the album first.')
    if name == ALL_PICTURES or name.startswith(PROJECT_ALBUM):
        raise StudioError('Please choose another name for this album.')
    if not paths:
        raise StudioError('Choose at least one image first.')
    new = [_relative(root, path) for path in paths]
    update = lambda library: library['albums'].update({name: new + [x for x in library['albums'].get(name, []) if x not in new]})
    return len(change_library(root, update)['albums'][name])


def remove_from_album(root: str, name: str, paths: list[str]):
    """Takes pictures out of an album. An album without pictures disappears, the pictures stay in the history."""
    gone = {_relative(root, path) for path in paths}

    def update(library):
        if name not in library['albums']:
            raise StudioError('Open one of your albums first.')
        library['albums'][name] = [x for x in library['albums'][name] if x not in gone]
        if not library['albums'][name]:
            del library['albums'][name]

    change_library(root, update)


def delete_album(root: str, name: str):
    def update(library):
        if library['albums'].pop(name, None) is None:
            raise StudioError('Open one of your albums first.')

    change_library(root, update)


def save_note(root: str, path: str, text: str | None):
    relative, text = _relative(root, path), (text or '').strip()[:2000]
    change_library(root, lambda library: library['notes'].update({relative: text}) if text else library['notes'].pop(relative, None))


# ---------- history ----------

ALL_PICTURES = 'All pictures'
PROJECT_ALBUM = 'Project: '

def list_outputs(root: str) -> list[str]:
    """All saved images, newest first. File names start with the date and time."""
    own = os.path.join(root, 'studio')
    found = [os.path.join(folder, name) for folder, _, names in os.walk(root) for name in names
             if name.lower().endswith(IMAGE_EXTENSIONS) and not (folder + os.sep).startswith(own + os.sep)]
    return sorted(found, key=os.path.basename, reverse=True)


def find_outputs(root: str, query: str | None = '', favourites_only: bool = False, album: list[str] | None = None) -> list[str]:
    """Saved images whose prompt, styles, model, note or date contain every word of the query."""
    outputs = list_outputs(root)
    if album is not None:
        album = set(album)
        outputs = [path for path in outputs if _relative(root, path) in album]
    if favourites_only:
        favourites = set(read_library(root)['favourites'])
        outputs = [path for path in outputs if _relative(root, path) in favourites]
    words = (query or '').lower().split()
    if words:
        notes = read_library(root)['notes']
        outputs = [path for path in outputs if all(word in _searchable(path, notes.get(_relative(root, path), '')) for word in words)]
    return outputs


def _searchable(path: str, note: str) -> str:
    settings = _logged_settings(path) or {}
    return ' '.join([os.path.basename(path), note] + [str(settings.get(key, '')) for key in ('prompt', 'styles', 'base_model')]).lower()


def frame_numbers(root: str) -> dict[str, int]:
    """Numbers the saved images like frames on a film, oldest first."""
    return {path: number for number, path in enumerate(reversed(list_outputs(root)), start=1)}


def trash_output(root: str, path: str) -> str:
    """Moves an image to studio/trash inside the outputs folder and returns its new path."""
    target = os.path.join(root, 'studio', 'trash', _relative(root, path))
    if not os.path.exists(path):
        raise StudioError('That image file no longer exists.')
    os.makedirs(os.path.dirname(target), exist_ok=True)
    os.replace(path, target)
    return target


def restore_output(root: str, trashed: str) -> str:
    target = os.path.join(root, os.path.relpath(trashed, os.path.join(root, 'studio', 'trash')))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    os.replace(trashed, target)
    return target


def zip_images(paths: list[str]) -> str:
    if not paths:
        raise StudioError('There are no images to put in the ZIP file.')
    target = os.path.join(modules.config.temp_path, 'exports', f'fooocus-images-{time.strftime("%Y-%m-%d_%H-%M-%S")}.zip')
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_STORED) as archive:  # images are compressed already
        for path in paths:
            archive.write(path, os.path.basename(path))
    return target


def contact_sheet(root: str, paths: list[str], cell: int = 480) -> str:
    """Saves one picture that shows up to MAX_JOBS images in a grid, with their frame numbers."""
    if not paths:
        raise StudioError('There are no images for a contact sheet.')
    paths, numbers = paths[:MAX_JOBS], frame_numbers(root)
    columns = math.ceil(math.sqrt(len(paths)))
    gap, label = cell // 24, cell // 12
    width, height = cell + gap, cell + label + gap
    sheet = Image.new('RGB', (columns * width + gap, -(-len(paths) // columns) * height + gap), '#141415')
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(label * 0.7)
    for i, path in enumerate(paths):
        x, y = gap + i % columns * width, gap + i // columns * height
        with Image.open(path) as image:
            image = ImageOps.contain(image.convert('RGB'), (cell, cell))
        sheet.paste(image, (x + (cell - image.width) // 2, y + (cell - image.height) // 2))
        draw.text((x, y + cell + label // 6), f'{numbers.get(path, 0):03d}', fill='#ff7a45', font=font)
    _, target, _ = generate_temp_filename(folder=root, extension='jpg')
    os.makedirs(os.path.dirname(target), exist_ok=True)
    sheet.save(target, quality=92)
    return target


def thumbnail(path: str, size: int = 384) -> str:
    """Small cached copy, so a history page does not send full-size images through the share link."""
    key = hashlib.sha256(f'{os.path.abspath(path)}{os.path.getmtime(path)}{size}'.encode()).hexdigest()[:24]
    target = os.path.join(modules.config.temp_path, 'thumbnails', f'{key}.webp')
    if not os.path.exists(target):
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with Image.open(path) as image:
            image.thumbnail((size, size))
            image.save(target, quality=80)
    return target


def history_page(root: str, page: int, query: str | None = '', favourites_only: bool = False, album: list[str] | None = None) -> tuple[list[str], list[str], int, int]:
    """Returns (paths, thumbnails, page, number of pages). The page is moved into the valid range."""
    outputs = find_outputs(root, query, favourites_only, album)
    pages = max(1, -(-len(outputs) // HISTORY_PAGE_SIZE))
    page = min(max(int(page), 0), pages - 1)
    paths, thumbnails = [], []
    for path in itertools.islice(outputs, page * HISTORY_PAGE_SIZE, (page + 1) * HISTORY_PAGE_SIZE):
        try:
            thumbnails.append(thumbnail(path))
            paths.append(path)
        except OSError:
            print(f'[History] Skipped unreadable image {path}')
    return paths, thumbnails, page, pages


@lru_cache(maxsize=64)
def _log_entries(log_path: str, modified: float) -> dict[str, dict]:
    with open(log_path, encoding='utf-8') as file:
        log = file.read()
    entries = {}
    for block in log.split('<div id="')[1:]:
        div_id = block.partition('"')[0]
        match = re.search(r"to_clipboard\('([^']*)'\)", block)
        if match:
            try:
                entries[div_id] = json.loads(urllib.parse.unquote(match.group(1)))
            except ValueError:
                pass
    return entries


def _logged_settings(path: str) -> dict | None:
    log_path = os.path.join(os.path.dirname(path), 'log.html')
    if not os.path.exists(log_path):
        return None
    return _log_entries(log_path, os.path.getmtime(log_path)).get(os.path.basename(path).replace('.', '_'))


def saved_settings(path: str) -> dict | None:
    """Finds the settings an image was made with, first in Fooocus' log, then inside the image itself."""
    logged = _logged_settings(path)
    if logged:
        return logged

    from modules.meta_parser import get_metadata_parser, read_info_from_image
    try:
        with Image.open(path) as image:
            parameters, scheme = read_info_from_image(image)
        if parameters is not None and scheme is not None:
            return get_metadata_parser(scheme).to_json(parameters)
    except (OSError, ValueError, KeyError):
        pass
    return None


def describe_settings(settings: dict | None) -> str:
    if not settings:
        return 'No saved settings were found for this image.'
    lines = [settings.get('prompt') or '(no prompt)']
    for label, key in (('Styles', 'styles'), ('Quality', 'performance'), ('Size', 'resolution'),
                       ('Seed', 'seed'), ('Model', 'base_model')):
        if settings.get(key):
            # lists and sizes are saved as Python text, like "['Fooocus V2', 'Fooocus Sharp']" and "(1152, 896)"
            value = str(settings[key]).strip('[]()').replace("'", '')
            look = look_name(value.split(', ')) if key == 'styles' and settings.get('base_model') in sentence_models.NAMES else None
            if look:  # these models get the look as a sentence, the styles behind it are only for SDXL
                label, value = 'Look', look
            lines.append(f'{label}: ' + (value.replace(', ', ' × ') if key == 'resolution' else value))
    return '\n'.join(lines)


def details_html(settings: dict | None) -> str:
    """The words, model, size and seed of the chosen picture."""
    if not settings:
        return '<p class="quiet_text">Put together here, not drawn by a model</p>'
    rows = [line.split(': ', 1) for line in describe_settings(settings | {'prompt': '-'}).splitlines()[1:]]
    words = html.escape(str(settings.get('prompt') or ''))
    return (f'<p class="made_with" title="{words}">{words}</p>' if words else '') + '<dl class="details">' + ''.join(f'<dt>{html.escape(label)}</dt><dd>{html.escape(value)}</dd>' for label, value in rows) + '</dl>'


def works_on_html(path: str | None) -> str:
    """The picture the tools on the right will change."""
    if not path or not os.path.exists(path):
        return '<p class="quiet_text">No picture yet. Make one, or use your own.</p>'
    with Image.open(path) as image:
        size = f'{image.width} × {image.height}'
        return f'<div class="works_on"><img src="{_data_uri(image, 144)}" alt="The chosen picture"><p>Chosen in the middle<br><span>{size}</span></p></div>'


# ---------- example pictures ----------

def add_example(examples: list[dict], image: np.ndarray, title: str = '', credit: str = '') -> list[dict]:
    if len(examples) >= MAX_EXAMPLES:
        raise StudioError(f'{MAX_EXAMPLES} example pictures are the most. Remove one first.')
    return [*examples, {'image': image, 'title': title or 'Your picture', 'credit': credit}]


def examples_html(examples: list[dict]) -> str:
    """The strip under the words: what the next picture is guided by."""
    if not examples:
        return ''
    tiles = ''.join(
        f'<li><img src="{_data_uri(Image.fromarray(x["image"]), 160)}" alt="{html.escape(x["title"])}" title="{html.escape(" - ".join(filter(None, [x["title"], x["credit"]])))}">'
        f'<button type="button" class="remove" onclick="studio_send(\'example_remove\', {number})" aria-label="Remove example {number + 1}" title="Remove"></button></li>'
        for number, x in enumerate(examples))
    text = 'The new picture follows this example' if len(examples) == 1 else f'The new picture mixes these {len(examples)} examples'
    return f'<p>{text}</p><ul class="examples">{tiles}</ul>'


def found_html(found: list[dict]) -> str:
    """Pictures from the internet to choose from, with who made them."""
    if not found:
        return ''
    tiles = ''.join(
        f'<li><button type="button" data-link="{html.escape(x["url"])}" onclick="studio_send(\'example_link\', this.dataset.link)" title="Use as an example" '
        f'aria-label="Use {html.escape(x["title"])} as an example"><img src="{html.escape(x["thumbnail"])}" alt="" loading="lazy" referrerpolicy="no-referrer"></button>'
        f'<a href="{html.escape(x["page"])}" target="_blank" rel="noopener noreferrer" title="{html.escape(x["title"])}">{html.escape(x["by"])}, {html.escape(x["licence"])}</a></li>' for x in found)
    return f'<ul class="found">{tiles}</ul>'


def page_html(title: str, about: str) -> str:
    """What a web page is about, to add to the words."""
    text = '. '.join(filter(None, [title, about]))
    return (f'<div class="page_text"><p><b>{html.escape(title)}</b> {html.escape(about)}</p>'
            f'<button type="button" class="tool" data-text="{html.escape(text[:400])}" onclick="studio_words(this.dataset.text, true)">Add this to my words</button></div>') if text else ''


def drawn_by_html(model: str) -> str:
    name = model if model in sentence_models.NAMES else sentence_models.SDXL
    return f'<button type="button" onclick="studio_tools(\'Settings\')" title="Change the model">Drawn by <b>{html.escape(name)}</b></button>'


VIEW_SWITCH = '<div role="group" aria-label="What to show">' + ''.join(
    f'<button type="button" data-view="{view}" aria-pressed="{str(view == "words").lower()}" onclick="studio_show(\'{view}\')">{name}</button>'
    for view, name in (('words', 'Words'), ('picture', 'Picture'), ('tools', 'Tools'))) + '</div>'


def _data_uri(image: Image.Image, size: int = 1536) -> str:
    image = image.convert('RGB')
    image.thumbnail((size, size))
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=88)
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()


def picture_html(path: str, caption: str) -> str:
    """Larger preview of a saved image with a link to the original file."""
    with Image.open(path) as image:
        source, size = _data_uri(image, 900), f'{image.width} × {image.height}'
    link = html.escape('file=' + urllib.parse.quote(os.path.abspath(path).replace(os.sep, '/')))
    return (f'<figure class="picture"><img src="{html.escape(source)}" alt="{html.escape(caption)}">'
            f'<figcaption><span>{html.escape(caption)}</span><span>{size}</span>'
            f'<a href="{link}" download="{html.escape(os.path.basename(path))}">Download original</a></figcaption></figure>')


def image_html(image: Image.Image) -> str:
    return f'<div class="preview"><img src="{html.escape(_data_uri(image))}" alt="Preview of the edited image"></div>'


def problems_html(problems: list[str]) -> str:
    return f'<div class="problems" role="alert">{"".join(f"<p>{html.escape(x)}</p>" for x in problems)}</div>'


def note_html(text: str) -> str:
    """Short confirmation. gr.Info only works for events in Gradio's queue, which waits while images are being made."""
    return f'<p class="note" data-time="{time.time()}">{html.escape(text)}</p>'  # the time restarts the animation


def header_html() -> str:
    from modules.translate import LANGUAGES
    data = {'look-samples': {name: look_sample(name) for name in LOOKS}, 'model-notes': {name: note for name, (_, note) in MODEL_CARDS.items()} | sentence_models.NOTES,
            'speech': {name: speech for name, (_, speech) in LANGUAGES.items()}, 'groups': {key: actions for key, (_, _, actions) in TOOL_GROUPS.items()}}
    attributes = ' '.join(f'data-{name}="{html.escape(json.dumps(value))}"' for name, value in data.items())
    return (f'<div id="studio_header" {attributes}><span class="wordmark">F<b>ooo</b>cus</span><span>'
            '<button type="button" class="keys" onclick="studio_help()" aria-label="Shortcuts and alerts" title="Shortcuts and alerts"></button>'
            '<button type="button" class="theme" onclick="studio_theme()" aria-label="Switch between light and dark" title="Light or dark"></button></span></div>')


def group_html(key: str) -> str:
    name, about, _ = TOOL_GROUPS[key]
    return (f'<button type="button" class="group" data-group="{key}" aria-expanded="false" onclick="studio_group_clicked(this.dataset.group)">'
            f'<b>{name}</b><small>{about}</small></button>')


def start_html(samples: str) -> str:
    """The contact sheet shown before the first image. `samples` is the web path of the style pictures."""
    frames = ''.join(
        f'<button type="button" class="frame" data-look="{html.escape(name)}" onclick="studio_pick(this.dataset.look)">'
        f'<img src="{html.escape(samples + look_sample(name))}" alt="" width="128" height="128"><span>{html.escape(name)}</span><i>{number:02d}</i></button>'
        for number, name in enumerate(LOOKS, start=1))
    ideas = ''.join(
        f'<button type="button" class="idea" data-look="{html.escape(look)}" data-prompt="{html.escape(prompt)}" '
        f'onclick="studio_pick(this.dataset.look, this.dataset.prompt)"><span>{html.escape(prompt)}</span><i>{html.escape(look)}</i></button>'
        for look, prompt in EXAMPLE_PROMPTS)
    return (f'<div class="start"><h2>One cat, {len(LOOKS)} looks</h2><p>Pick the look you want, then describe your picture</p>'
            f'<div class="sheet">{frames}</div><h3>Or start from an idea</h3><div class="ideas">{ideas}</div></div>')


def mix_html(prompt: str | None) -> str:
    """How many pictures the choices in a prompt make."""
    try:
        captions = [caption for caption in mix_prompt(prompt or '').values()]
    except StudioError as e:
        return f'<p class="quiet_text">{html.escape(str(e))}</p>'
    if len(captions) < 2:
        return '<p class="quiet_text">Example: a {red|blue|green} car {at dawn|at night} makes 6 pictures</p>'
    return f'<p class="quiet_text">Makes {len(captions)} pictures</p><ul class="mix">{"".join(f"<li>{html.escape(x)}</li>" for x in captions)}</ul>'


def add_choices(prompt: str | None, words: str | None) -> str:
    """Turns "red, blue" into {red|blue} at the end of the prompt."""
    words = list(dict.fromkeys(re.sub(r'[{}|]', ' ', x).strip() for x in re.split(r'[,\n]', words or '') if x.strip()))
    if len(words) < 2:
        raise StudioError('Write at least two choices, with a comma between them.')
    return f'{(prompt or "").strip()} {{{"|".join(words)}}}'.strip()


def compare_html(before: np.ndarray, after_path: str) -> str:
    before_image = Image.fromarray(before)
    with Image.open(after_path) as opened:
        after_image = opened.convert('RGB')
    same_shape = abs(before_image.width / before_image.height - after_image.width / after_image.height) < 0.03
    first, second = html.escape(_data_uri(before_image)), html.escape(_data_uri(after_image))

    if not same_shape:
        return (f'<div class="compare side"><figure><img src="{first}" alt="Before"><figcaption>Before</figcaption></figure>'
                f'<figure><img src="{second}" alt="After"><figcaption>After</figcaption></figure></div>')

    return (f'<div class="compare"><img src="{second}" alt="After"><img class="before" src="{first}" alt="Before">'
            '<span class="tag left">Before</span><span class="tag right">After</span>'
            '<input type="range" min="0" max="100" value="50" aria-label="Move between before and after" '
            'oninput="this.parentNode.style.setProperty(\'--cut\', this.value + \'%\')"></div>')


_own_expansion = None


def improve_prompt(prompt: str, seed: int) -> str:
    """Adds detail to a short prompt with the same model the Fooocus V2 style uses."""
    global _own_expansion
    prompt = (prompt or '').strip()
    if not prompt:
        raise StudioError('Type a short prompt first.')

    if 'modules.default_pipeline' in sys.modules:
        pipeline = sys.modules['modules.default_pipeline']
        expansion = getattr(pipeline, 'final_expansion', None)
        if expansion is None:
            if not hasattr(pipeline, 'release'):  # that file defines it after the first models are loaded
                raise StudioError('The models are still loading. Try again in a moment.')
            from extras.expansion import FooocusExpansion  # it was let go to make room for the other engine
            expansion = pipeline.final_expansion = FooocusExpansion()
    else:
        if _own_expansion is None:
            from extras.expansion import FooocusExpansion
            _own_expansion = FooocusExpansion()
        expansion = _own_expansion
    return expansion(prompt, seed)
