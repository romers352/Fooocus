import collections
import functools
import html
import re
import threading
import types
import gradio as gr
import random
import os
import json
import time
import shared
import modules.config
import fooocus_version
import modules.html
import modules.internet as internet
import modules.async_worker as worker
import modules.constants as constants
import modules.flags as flags
import modules.gradio_hijack as grh
import modules.style_sorter as style_sorter
import modules.meta_parser
import modules.studio as studio
import modules.studio_pages as pages
import modules.studio_run as studio_run
import modules.layers as layers
import modules.makers as makers
import modules.model_links as model_links
import modules.projects as projects
import modules.sentence_engine as sentence_engine
import modules.sentence_models as sentence_models
import modules.translate as translate
import modules.understanding as understanding
import args_manager
import copy
import launch
from PIL import Image
from starlette.middleware import Middleware
from extras.inpaint_mask import SAMOptions

from modules.sdxl_styles import legal_style_names
from modules.private_logger import get_current_html_path
from modules.ui_gradio_extensions import CompressText, reload_javascript
from modules.auth import auth_enabled, check_auth
from modules.util import is_json
from modules.studio_queue import Batch, StudioQueue

OUTPUTS = modules.config.path_outputs
KEEP_RESULTS = 1800  # seconds a finished run is still shown to a page that is opened again
FIRST_MODEL = sentence_models.Z_IMAGE if args_manager.args.new_models else modules.config.default_base_model_name
FIRST_IS_SDXL = FIRST_MODEL not in sentence_models.NAMES
gpu_lock = threading.Lock()


def interrupt():
    import ldm_patched.modules.model_management as model_management
    model_management.interrupt_current_processing()


def clear_interrupt():
    import ldm_patched.modules.model_management as model_management
    with gpu_lock, model_management.interrupt_processing_mutex:  # waits until a tool that uses the graphics memory is finished
        model_management.interrupt_processing = False


runner = StudioQueue(submit=lambda task: worker.async_tasks.append(task), interrupt=interrupt, reset=clear_interrupt,
                     sort=lambda images, task: images if args_manager.args.disable_enhance_output_sorting else sort_enhance_images(images, task))


def when_free(function, second_engine=False):
    """For tools that use the same graphics memory as the images. Only a tool of the second engine lets that engine keep it."""
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        with gpu_lock:
            if runner.active:
                raise gr.Error('Wait until the current images are finished.')
            if not second_engine:
                sentence_engine.stop()
            return function(*args, **kwargs)
    return wrapped


def sort_enhance_images(images, task):
    if not task.should_enhance or len(images) <= task.images_to_enhance_count:
        return images

    sorted_images = []
    walk_index = task.images_to_enhance_count

    for index, enhanced_img in enumerate(images[:task.images_to_enhance_count]):
        sorted_images.append(enhanced_img)
        if index not in task.enhance_stats:
            continue
        target_index = walk_index + task.enhance_stats[index]
        if walk_index < len(images) and target_index <= len(images):
            sorted_images += images[walk_index:target_index]
        walk_index += task.enhance_stats[index]

    return sorted_images


def inpaint_mode_change(mode, inpaint_engine_version):
    assert mode in modules.flags.inpaint_options

    # inpaint_additional_prompt, outpaint_selections, example_inpaint_prompts,
    # inpaint_disable_initial_latent, inpaint_engine,
    # inpaint_strength, inpaint_respective_field

    if mode == modules.flags.inpaint_option_detail:
        return [
            gr.update(visible=True), gr.update(visible=False, value=[]),
            gr.Dataset.update(visible=True, samples=modules.config.example_inpaint_prompts),
            False, 'None', 0.5, 0.0
        ]

    if inpaint_engine_version == 'empty':
        inpaint_engine_version = modules.config.default_inpaint_engine_version

    if mode == modules.flags.inpaint_option_modify:
        return [
            gr.update(visible=True), gr.update(visible=False, value=[]),
            gr.Dataset.update(visible=False, samples=modules.config.example_inpaint_prompts),
            True, inpaint_engine_version, 1.0, 0.0
        ]

    return [
        gr.update(visible=False, value=''), gr.update(visible=True),
        gr.Dataset.update(visible=False, samples=modules.config.example_inpaint_prompts),
        False, inpaint_engine_version, 1.0, 0.618
    ]


reload_javascript()

title = f'Fooocus {fooocus_version.version}'

if isinstance(args_manager.args.preset, str):
    title += ' ' + args_manager.args.preset

# watching a run takes one of these, so a click still gets through while images are being made
shared.gradio_root = gr.Blocks(title=title, analytics_enabled=False).queue(concurrency_count=8)

with shared.gradio_root:
    inpaint_engine_state = gr.State('empty')
    gr.HTML(studio.header_html(), elem_id='studio_top')
    note = gr.HTML(elem_id='studio_note')
    workspace = gr.Tabs(elem_id='workspace')
    with workspace, gr.Tab(label='Create', id='create'), gr.Row(elem_id='studio', elem_classes='studio_row'):
        gr.HTML(studio.VIEW_SWITCH, elem_id='view_switch')
        studio_panel = gr.Column(scale=1, elem_id='studio_panel', elem_classes='side_panel')
        studio_canvas = gr.Column(scale=2, elem_id='studio_canvas', elem_classes='canvas')
        with gr.Column(scale=1, elem_id='tools_panel', elem_classes='side_panel'):
            tool_tabs = gr.Tabs(elem_id='tool_tabs')
            with tool_tabs:
                tools_tab, settings_tab = gr.Tab(label='Tools'), gr.Tab(label='Settings', elem_id='settings_tab')

        # left: what the next picture shows
        with studio_panel:
            with gr.Column(elem_classes='section', elem_id='words_section'):
                on_create = types.SimpleNamespace(project_id=gr.Textbox(visible=False, elem_id='project_id'))
                on_create.choice = gr.Dropdown(label='Project', choices=[pages.NO_PROJECT], value=pages.NO_PROJECT, elem_id='project_choice')
                with gr.Column(visible=False, elem_id='project_tools') as on_create.tools:
                    on_create.mentions = gr.HTML(elem_id='mentions')
                    with gr.Row(elem_id='follow_row'):
                        on_create.follow = gr.Checkbox(label='Carry on from the last picture', value=False, container=False, elem_id='follow',
                                                       info='Keeps surroundings, light and colours')
                        on_create.follow_card = gr.HTML(elem_id='follow_card')
                prompt = gr.Textbox(label='Words', placeholder='Describe your picture in your own words, in any language', elem_id='positive_prompt',
                                    autofocus=True, lines=3)

                default_prompt = modules.config.default_prompt
                if isinstance(default_prompt, str) and default_prompt != '':
                    shared.gradio_root.load(lambda: default_prompt, outputs=prompt)

                with gr.Row(elem_classes='tools', elem_id='word_tools'):
                    surprise_button = gr.Button(value='Surprise me', size='sm', elem_id='surprise_button')
                    improve_button = gr.Button(value='Improve', size='sm', elem_id='improve_button')
                    undo_words_button = gr.Button(value='Undo', size='sm', visible=False, elem_id='undo_words')
                    save_prompt_button = gr.Button(value='Save', size='sm', elem_id='save_prompt_button')
                words_status = gr.HTML(elem_id='words_status')
                with gr.Row(elem_id='reading_row'):
                    understand_words = gr.Checkbox(label='Understand my words', value=True, container=False, elem_id='understand_words')
                    use_internet = gr.Checkbox(label='Use the internet', value=True, container=False, elem_id='use_internet')
                example_view = gr.HTML(elem_id='example_view')
                words_delete, example_link, example_remove = map(pages.command_box, ('words_delete', 'example_link', 'example_remove'))
                word_tabs = gr.Tabs(elem_id='word_tabs', elem_classes='folded')
                with word_tabs:
                    with gr.Tab(label='Saved', id='saved'):
                        saved_view = gr.HTML(studio.saved_html({'prompts': [], 'recent': []}), elem_id='saved_view')
                    with gr.Tab(label='Ideas', id='ideas'):
                        with gr.Row(elem_classes='tools field_row'):
                            idea_topic = gr.Textbox(show_label=False, container=False, label='Topic for ideas', placeholder='A topic, or empty for today', lines=1, max_lines=1, elem_id='idea_topic')
                            idea_button = gr.Button(value='Get ideas', size='sm', elem_id='idea_button')
                        idea_view = gr.HTML(elem_id='idea_view')
                    with gr.Tab(label='Examples', id='examples'):
                        with gr.Row(elem_classes='tools field_row'):
                            example_words = gr.Textbox(show_label=False, container=False, label='Find example pictures, or paste a link', placeholder='Search pictures, or paste a link',
                                                       lines=1, max_lines=1, elem_id='example_words')
                            example_button = gr.Button(value='Find', size='sm', elem_id='example_button')
                        example_upload = gr.UploadButton(label='Add your own picture', file_types=['image'], file_count='multiple', size='sm', elem_id='example_upload')
                        found_view = gr.HTML(elem_id='found_view')
                    with gr.Tab(label='More', id='more'):
                        with gr.Accordion(label='Several prompts at once', open=False, elem_classes='quiet'):
                            prompt_queue = gr.Textbox(label='One prompt per line', lines=4,
                                                      info='When filled in, these run one after another instead of the words above')
                        with gr.Accordion(label='Mix choices into many pictures', open=False, elem_classes='quiet', elem_id='mixer_section'):
                            choices = gr.Textbox(label='Choices, with a comma between them', lines=1, placeholder='red, blue, green', elem_id='choices')
                            choices_button = gr.Button(value='Add to the prompt', size='sm', elem_id='choices_button')
                            mix_view = gr.HTML(studio.mix_html(''), elem_id='mix_view')
                        with gr.Accordion(label='Prompt builder', open=False, elem_classes='quiet'):
                            builder_groups = [gr.CheckboxGroup(label=name, choices=phrases, elem_classes='chips')
                                              for name, phrases in studio.BUILDER.items()]
                            avoid_group = gr.CheckboxGroup(label='Avoid', choices=list(studio.AVOID), elem_classes='chips')
                        with gr.Accordion(label='Speak or translate', open=False, elem_classes='quiet', elem_id='language_section'):
                            language = gr.Dropdown(label='Language', choices=list(translate.LANGUAGES), value=None, elem_id='language')
                            foreign = gr.Textbox(label='Your words', lines=2, elem_id='foreign')
                            with gr.Row(elem_classes='tools'):
                                gr.HTML('<button type="button" id="speak" class="tool" onclick="studio_speak()">Speak</button>', elem_id='speak_box')
                                translate_button = gr.Button(value='Turn into a prompt', size='sm', elem_id='translate_button')
                            gr.HTML('<p class="quiet_text">Downloads a translator of about 900 MB the first time. Its licence does not allow commercial use. '
                                    'Speaking uses the speech service of your browser.</p>')

            with gr.Column(elem_classes='section', elem_id='look_section'):
                look = gr.Radio(label='Look', choices=list(studio.LOOKS), value=studio.look_name(modules.config.default_styles),
                                elem_id='look')
                gr.HTML(f'<button type="button" class="more" aria-expanded="false" onclick="studio_all_looks(this)">All {len(studio.LOOKS)} looks</button>', elem_id='all_looks')
                own_looks = gr.HTML(elem_id='own_looks')
                with gr.Row(visible=False, elem_classes='tools') as look_tools:
                    delete_look_button = gr.Button(value='Delete this look', size='sm', elem_id='delete_look')
                look_pick, look_chosen = pages.command_box('look_pick'), gr.Textbox(visible=False)
                with gr.Accordion(label='Compare looks side by side', open=False, elem_classes='quiet', elem_id='compare_section'):
                    compare_looks = gr.CheckboxGroup(label='One image in each look, all with the same seed', choices=list(studio.LOOKS),
                                                     elem_id='compare_looks', elem_classes='chips')

            with gr.Column(elem_classes='section', elem_id='shape_section'):
                size_preset = gr.Radio(label='Shape', choices=studio.size_choices(),
                                       value=studio.size_name(modules.config.default_aspect_ratio), elem_id='size_preset')
                image_number = gr.Slider(label='Number of images', minimum=1, maximum=modules.config.default_max_image_number, step=1, value=modules.config.default_image_number)
                seamless = gr.Checkbox(label='Seamless pattern', value=False, container=False, elem_id='seamless',
                                       info='Repeats without visible edges, for fabric, wallpaper or games')

        # right: what to do with a picture that is there
        with tool_tabs, tools_tab:
            with gr.Column(elem_classes='section', elem_id='tool_section'):
                tool_on = gr.Radio(label='Work on', choices=[studio.CHOSEN, studio.OWN], value=studio.OWN, elem_id='tool_on', elem_classes='segments')
                works_on = gr.HTML(visible=False, elem_id='works_on')
                with gr.Column(elem_id='own_picture') as own_picture:
                    studio_image = grh.Image(label='Your picture', source='upload', type='numpy', height=160, elem_id='studio_image')
                    with gr.Accordion(label='Many pictures at once', open=False, elem_classes='quiet', elem_id='batch_section'):
                        batch_files = gr.File(label='The tool runs on every picture', file_count='multiple',
                                              file_types=['image'], elem_id='batch_files')
                    with gr.Accordion(label='Draw a sketch', open=False, elem_classes='quiet', elem_id='sketch_section'):
                        sketch = grh.Image(label='Sketch', show_label=False, source='canvas', tool='color-sketch', type='numpy', height=280,
                                           shape=(768, 768), brush_radius=8, elem_id='sketch')
                        sketch_button = gr.Button(value='Use my sketch', size='sm', elem_id='sketch_button')
            with gr.Column(elem_id='tool_groups'):  # studio.js opens one group, and the styles put the form right under its name
                for key in studio.TOOL_GROUPS:
                    gr.HTML(studio.group_html(key), elem_id=f'group_{key}', elem_classes='group_name')
                with gr.Column(elem_id='tool_form'):
                    image_action = gr.Radio(label='What should happen', show_label=False, choices=studio.ACTIONS, value=studio.CHANGE, elem_id='image_action')
                    change_text = gr.Textbox(label=studio.TOOL_WORDS[studio.CHANGE][0], placeholder=studio.TOOL_WORDS[studio.CHANGE][1], lines=2, elem_id='change_text')
                    change_ideas = gr.HTML(sentence_models.ideas_html(), elem_id='change_ideas')
                    image_option = gr.Radio(label='How', choices=studio.option_choices(studio.CHANGE),
                                            value=studio.option_choices(studio.CHANGE)[0], elem_id='image_option', elem_classes='segments')
                    add_files = gr.File(label='Pictures to add', file_count='multiple', file_types=['image'], visible=False, elem_id='add_files')
                    tool_go = gr.Button(value=studio.TOOL_BUTTONS[studio.CHANGE], elem_id='tool_go')
                    image_hint = gr.Markdown(studio.action_hint(studio.CHANGE, FIRST_MODEL), elem_id='image_hint')
                with gr.Column(elem_id='new_tools'):
                    use_example_button = gr.Button(value='Use as an example on the left', size='sm', elem_id='use_example')
                    describe_quick_button = gr.Button(value='Describe it in words', size='sm', elem_id='describe_quick_button')
                with gr.Column(elem_id='cut_tools'):
                    cut_out_button = gr.Button(value='Remove background', size='sm', elem_id='cut_out_button')
        with studio_canvas, gr.Column(visible=False, elem_id='paint_area') as paint_area:
            inpaint_input_image = grh.Image(label='Paint over the part to change', source='upload', type='numpy', tool='sketch', height=560, brush_color="#FFFFFF", elem_id='inpaint_canvas')
            gr.Button(value='Continue in Tools', elem_id='paint_next').click(None, _js="() => studio_show('tools')", queue=False)  # only on a phone, where the tools are another view

        with tool_tabs, settings_tab:
            with gr.Column(elem_classes='section', elem_id='model_choice'):
                model_choice = gr.Radio(label='Model', choices=[*sentence_models.NAMES, sentence_models.SDXL], value=sentence_models.SDXL if FIRST_IS_SDXL else FIRST_MODEL, elem_id='engine')
                engine_info = gr.HTML(sentence_models.info_html(FIRST_MODEL, ''), visible=not FIRST_IS_SDXL, elem_id='engine_info')
                last_sdxl = gr.Textbox(visible=False, value=modules.config.default_base_model_name)
                with gr.Accordion(label='SDXL model', open=False, visible=FIRST_IS_SDXL, elem_classes='quiet', elem_id='model_section') as sdxl_section:
                    model_card = gr.Radio(label='What the pictures are made with', choices=studio.model_choices(), elem_id='model_cards',
                                          value=studio.model_card(modules.config.default_base_model_name, modules.config.default_performance),
                                          info='A model you have not used yet is downloaded first, about 6.5 GB')
                    with gr.Accordion(label='Add a model from a link', open=False, elem_classes='quiet', elem_id='link_section'):
                        model_link = gr.Textbox(label='Link from civitai.com or huggingface.co', lines=1, max_lines=1, elem_id='model_link',
                                                info='SDXL models and LoRAs, as safetensors files')
                        model_key = gr.Textbox(label='Your Civitai key (only if Civitai asks for it, it is not saved)', type='password', lines=1, max_lines=1, elem_id='model_key')
                        earlier_models = gr.Dropdown(label='Added earlier', choices=[], value=None, visible=False, elem_id='earlier_models')
                        model_link_button = gr.Button(value='Add model', size='sm', elem_id='model_link_button')
                        model_status = gr.HTML(elem_id='model_status')
                performance_selection = gr.Radio(label='Speed or quality',
                                                 choices=flags.Performance.values(),
                                                 value=modules.config.default_performance, visible=FIRST_IS_SDXL,
                                                 elem_id='performance', elem_classes=['performance_selection', 'segments'])
            expert = gr.Accordion(label='Expert settings', open=False, elem_classes='quiet', elem_id='expert')
        with expert:
            gr.HTML('<p class="quiet_text">Everything of the original Fooocus. The tools do most of this for you.</p>')
            settings_place = gr.Column()
            advanced_checkbox = gr.Checkbox(label='Settings', value=True, visible=False)  # only because Fooocus' own loader sets it
            with gr.Row(elem_classes='advanced_check_row'):
                input_image_checkbox = gr.Checkbox(label='All image tools', value=modules.config.default_image_prompt_checkbox, container=False, elem_classes='min_check')
                enhance_checkbox = gr.Checkbox(label='Enhance', value=modules.config.default_enhance_checkbox, visible=FIRST_IS_SDXL, container=False, elem_classes='min_check')
            with gr.Row(visible=modules.config.default_image_prompt_checkbox, elem_id='image_tools') as image_input_panel:
                with gr.Tabs(selected=modules.config.default_selected_image_input_tab_id) as image_input_tabs:
                    with gr.Tab(label='Upscale or Variation', id='uov_tab') as uov_tab:
                        with gr.Row():
                            with gr.Column():
                                uov_input_image = grh.Image(label='Image', source='upload', type='numpy', show_label=False)
                            with gr.Column():
                                uov_method = gr.Radio(label='Upscale or Variation:', choices=flags.uov_list, value=modules.config.default_uov_method)
                                gr.HTML('<a href="https://github.com/lllyasviel/Fooocus/discussions/390" target="_blank">\U0001F4D4 Documentation</a>')
                    with gr.Tab(label='Image Prompt', id='ip_tab') as ip_tab:
                        with gr.Row():
                            ip_images = []
                            ip_types = []
                            ip_stops = []
                            ip_weights = []
                            ip_ctrls = []
                            ip_ad_cols = []
                            for image_count in range(modules.config.default_controlnet_image_count):
                                image_count += 1
                                with gr.Column():
                                    ip_image = grh.Image(label='Image', source='upload', type='numpy', show_label=False, height=300, value=modules.config.default_ip_images[image_count])
                                    ip_images.append(ip_image)
                                    ip_ctrls.append(ip_image)
                                    with gr.Column(visible=modules.config.default_image_prompt_advanced_checkbox) as ad_col:
                                        with gr.Row():
                                            ip_stop = gr.Slider(label='Stop At', minimum=0.0, maximum=1.0, step=0.001, value=modules.config.default_ip_stop_ats[image_count])
                                            ip_stops.append(ip_stop)
                                            ip_ctrls.append(ip_stop)

                                            ip_weight = gr.Slider(label='Weight', minimum=0.0, maximum=2.0, step=0.001, value=modules.config.default_ip_weights[image_count])
                                            ip_weights.append(ip_weight)
                                            ip_ctrls.append(ip_weight)

                                        ip_type = gr.Radio(label='Type', choices=flags.ip_list, value=modules.config.default_ip_types[image_count], container=False)
                                        ip_types.append(ip_type)
                                        ip_ctrls.append(ip_type)

                                        ip_type.change(lambda x: flags.default_parameters[x], inputs=[ip_type], outputs=[ip_stop, ip_weight], queue=False, show_progress=False)
                                    ip_ad_cols.append(ad_col)
                        ip_advanced = gr.Checkbox(label='Advanced', value=modules.config.default_image_prompt_advanced_checkbox, container=False)
                        gr.HTML('* \"Image Prompt\" is powered by Fooocus Image Mixture Engine (v1.0.1). <a href="https://github.com/lllyasviel/Fooocus/discussions/557" target="_blank">\U0001F4D4 Documentation</a>')

                        def ip_advance_checked(x):
                            return [gr.update(visible=x)] * len(ip_ad_cols) + \
                                [flags.default_ip] * len(ip_types) + \
                                [flags.default_parameters[flags.default_ip][0]] * len(ip_stops) + \
                                [flags.default_parameters[flags.default_ip][1]] * len(ip_weights)

                        ip_advanced.change(ip_advance_checked, inputs=ip_advanced,
                                           outputs=ip_ad_cols + ip_types + ip_stops + ip_weights,
                                           queue=False, show_progress=False)

                    with gr.Tab(label='Inpaint or Outpaint', id='inpaint_tab') as inpaint_tab:
                        with gr.Row():
                            with gr.Column():
                                gr.HTML('<p class="quiet_text">Add and paint your picture in the middle</p>')
                                inpaint_advanced_masking_checkbox = gr.Checkbox(label='Enable Advanced Masking Features', value=modules.config.default_inpaint_advanced_masking_checkbox)
                                inpaint_mode = gr.Dropdown(choices=modules.flags.inpaint_options, value=modules.config.default_inpaint_method, label='Method')
                                inpaint_additional_prompt = gr.Textbox(placeholder="Describe what you want to inpaint.", elem_id='inpaint_additional_prompt', label='Inpaint Additional Prompt', visible=False)
                                outpaint_selections = gr.CheckboxGroup(choices=['Left', 'Right', 'Top', 'Bottom'], value=[], label='Outpaint Direction')
                                example_inpaint_prompts = gr.Dataset(samples=modules.config.example_inpaint_prompts,
                                                                     label='Additional Prompt Quick List',
                                                                     components=[inpaint_additional_prompt],
                                                                     visible=False)
                                gr.HTML('* Powered by Fooocus Inpaint Engine <a href="https://github.com/lllyasviel/Fooocus/discussions/414" target="_blank">\U0001F4D4 Documentation</a>')
                                example_inpaint_prompts.click(lambda x: x[0], inputs=example_inpaint_prompts, outputs=inpaint_additional_prompt, show_progress=False, queue=False)

                            with gr.Column(visible=modules.config.default_inpaint_advanced_masking_checkbox) as inpaint_mask_generation_col:
                                inpaint_mask_image = grh.Image(label='Mask Upload', source='upload', type='numpy', tool='sketch', height=500, brush_color="#FFFFFF", mask_opacity=1, elem_id='inpaint_mask_canvas')
                                invert_mask_checkbox = gr.Checkbox(label='Invert Mask When Generating', value=modules.config.default_invert_mask_checkbox)
                                inpaint_mask_model = gr.Dropdown(label='Mask generation model',
                                                                 choices=flags.inpaint_mask_models,
                                                                 value=modules.config.default_inpaint_mask_model)
                                inpaint_mask_cloth_category = gr.Dropdown(label='Cloth category',
                                                             choices=flags.inpaint_mask_cloth_category,
                                                             value=modules.config.default_inpaint_mask_cloth_category,
                                                             visible=False)
                                inpaint_mask_dino_prompt_text = gr.Textbox(label='Detection prompt', value='', visible=False, info='Use singular whenever possible', placeholder='Describe what you want to detect.')
                                example_inpaint_mask_dino_prompt_text = gr.Dataset(
                                    samples=modules.config.example_enhance_detection_prompts,
                                    label='Detection Prompt Quick List',
                                    components=[inpaint_mask_dino_prompt_text],
                                    visible=modules.config.default_inpaint_mask_model == 'sam')
                                example_inpaint_mask_dino_prompt_text.click(lambda x: x[0],
                                                                            inputs=example_inpaint_mask_dino_prompt_text,
                                                                            outputs=inpaint_mask_dino_prompt_text,
                                                                            show_progress=False, queue=False)

                                with gr.Accordion("Advanced options", visible=False, open=False) as inpaint_mask_advanced_options:
                                    inpaint_mask_sam_model = gr.Dropdown(label='SAM model', choices=flags.inpaint_mask_sam_model, value=modules.config.default_inpaint_mask_sam_model)
                                    inpaint_mask_box_threshold = gr.Slider(label="Box Threshold", minimum=0.0, maximum=1.0, value=0.3, step=0.05)
                                    inpaint_mask_text_threshold = gr.Slider(label="Text Threshold", minimum=0.0, maximum=1.0, value=0.25, step=0.05)
                                    inpaint_mask_sam_max_detections = gr.Slider(label="Maximum number of detections", info="Set to 0 to detect all", minimum=0, maximum=10, value=modules.config.default_sam_max_detections, step=1, interactive=True)
                                generate_mask_button = gr.Button(value='Generate mask from image')

                                def generate_mask(image, mask_model, cloth_category, dino_prompt_text, sam_model, box_threshold, text_threshold, sam_max_detections, dino_erode_or_dilate, dino_debug):
                                    from extras.inpaint_mask import generate_mask_from_image

                                    extras = {}
                                    sam_options = None
                                    if mask_model == 'u2net_cloth_seg':
                                        extras['cloth_category'] = cloth_category
                                    elif mask_model == 'sam':
                                        sam_options = SAMOptions(
                                            dino_prompt=dino_prompt_text,
                                            dino_box_threshold=box_threshold,
                                            dino_text_threshold=text_threshold,
                                            dino_erode_or_dilate=dino_erode_or_dilate,
                                            dino_debug=dino_debug,
                                            max_detections=sam_max_detections,
                                            model_type=sam_model
                                        )

                                    mask, _, _, _ = generate_mask_from_image(image, mask_model, extras, sam_options)

                                    return mask


                                inpaint_mask_model.change(lambda x: [gr.update(visible=x == 'u2net_cloth_seg')] +
                                                                    [gr.update(visible=x == 'sam')] * 2 +
                                                                    [gr.Dataset.update(visible=x == 'sam',
                                                                                       samples=modules.config.example_enhance_detection_prompts)],
                                                          inputs=inpaint_mask_model,
                                                          outputs=[inpaint_mask_cloth_category,
                                                                   inpaint_mask_dino_prompt_text,
                                                                   inpaint_mask_advanced_options,
                                                                   example_inpaint_mask_dino_prompt_text],
                                                          queue=False, show_progress=False)

                    with gr.Tab(label='Describe', id='describe_tab') as describe_tab:
                        with gr.Row():
                            with gr.Column():
                                describe_input_image = grh.Image(label='Image', source='upload', type='numpy', show_label=False)
                            with gr.Column():
                                describe_methods = gr.CheckboxGroup(
                                    label='Content Type',
                                    choices=flags.describe_types,
                                    value=modules.config.default_describe_content_type)
                                describe_apply_styles = gr.Checkbox(label='Apply Styles', value=modules.config.default_describe_apply_prompts_checkbox)
                                describe_btn = gr.Button(value='Describe this Image into Prompt')
                                describe_image_size = gr.Textbox(label='Image Size and Recommended Size', elem_id='describe_image_size', visible=False)
                                gr.HTML('<a href="https://github.com/lllyasviel/Fooocus/discussions/1363" target="_blank">\U0001F4D4 Documentation</a>')

                                def trigger_show_image_properties(image):
                                    value = modules.util.get_image_size_info(image, modules.flags.sdxl_aspect_ratios)
                                    return gr.update(value=value, visible=True)

                                describe_input_image.upload(trigger_show_image_properties, inputs=describe_input_image,
                                                            outputs=describe_image_size, show_progress=False, queue=False)

                    with gr.Tab(label='Enhance', id='enhance_tab') as enhance_tab:
                        with gr.Row():
                            with gr.Column():
                                enhance_input_image = grh.Image(label='Use with Enhance, skips image generation', source='upload', type='numpy')
                                gr.HTML('<a href="https://github.com/lllyasviel/Fooocus/discussions/3281" target="_blank">\U0001F4D4 Documentation</a>')

                    with gr.Tab(label='Metadata', id='metadata_tab') as metadata_tab:
                        with gr.Column():
                            metadata_input_image = grh.Image(label='For images created by Fooocus', source='upload', type='pil')
                            metadata_json = gr.JSON(label='Metadata')
                            metadata_import_button = gr.Button(value='Apply Metadata')

                        def trigger_metadata_preview(file):
                            parameters, metadata_scheme = modules.meta_parser.read_info_from_image(file)

                            results = {}
                            if parameters is not None:
                                results['parameters'] = parameters

                            if isinstance(metadata_scheme, flags.MetadataScheme):
                                results['metadata_scheme'] = metadata_scheme.value

                            return results

                        metadata_input_image.upload(trigger_metadata_preview, inputs=metadata_input_image,
                                                    outputs=metadata_json, queue=False, show_progress=True)

            with gr.Row(visible=modules.config.default_enhance_checkbox) as enhance_input_panel:
                with gr.Tabs():
                    with gr.Tab(label='Upscale or Variation'):
                        with gr.Row():
                            with gr.Column():
                                enhance_uov_method = gr.Radio(label='Upscale or Variation:', choices=flags.uov_list,
                                                              value=modules.config.default_enhance_uov_method)
                                enhance_uov_processing_order = gr.Radio(label='Order of Processing',
                                                                        info='Use before to enhance small details and after to enhance large areas.',
                                                                        choices=flags.enhancement_uov_processing_order,
                                                                        value=modules.config.default_enhance_uov_processing_order)
                                enhance_uov_prompt_type = gr.Radio(label='Prompt',
                                                                   info='Choose which prompt to use for Upscale or Variation.',
                                                                   choices=flags.enhancement_uov_prompt_types,
                                                                   value=modules.config.default_enhance_uov_prompt_type,
                                                                   visible=modules.config.default_enhance_uov_processing_order == flags.enhancement_uov_after)

                                enhance_uov_processing_order.change(lambda x: gr.update(visible=x == flags.enhancement_uov_after),
                                                                    inputs=enhance_uov_processing_order,
                                                                    outputs=enhance_uov_prompt_type,
                                                                    queue=False, show_progress=False)
                                gr.HTML('<a href="https://github.com/lllyasviel/Fooocus/discussions/3281" target="_blank">\U0001F4D4 Documentation</a>')
                    enhance_ctrls = []
                    enhance_inpaint_mode_ctrls = []
                    enhance_inpaint_engine_ctrls = []
                    enhance_inpaint_update_ctrls = []
                    for index in range(modules.config.default_enhance_tabs):
                        with gr.Tab(label=f'#{index + 1}') as enhance_tab_item:
                            enhance_enabled = gr.Checkbox(label='Enable', value=False, elem_classes='min_check',
                                                          container=False)

                            enhance_mask_dino_prompt_text = gr.Textbox(label='Detection prompt',
                                                                       info='Use singular whenever possible',
                                                                       placeholder='Describe what you want to detect.',
                                                                       interactive=True,
                                                                       visible=modules.config.default_enhance_inpaint_mask_model == 'sam')
                            example_enhance_mask_dino_prompt_text = gr.Dataset(
                                samples=modules.config.example_enhance_detection_prompts,
                                label='Detection Prompt Quick List',
                                components=[enhance_mask_dino_prompt_text],
                                visible=modules.config.default_enhance_inpaint_mask_model == 'sam')
                            example_enhance_mask_dino_prompt_text.click(lambda x: x[0],
                                                                        inputs=example_enhance_mask_dino_prompt_text,
                                                                        outputs=enhance_mask_dino_prompt_text,
                                                                        show_progress=False, queue=False)

                            enhance_prompt = gr.Textbox(label="Enhancement positive prompt",
                                                        placeholder="Uses original prompt instead if empty.",
                                                        elem_id='enhance_prompt')
                            enhance_negative_prompt = gr.Textbox(label="Enhancement negative prompt",
                                                                 placeholder="Uses original negative prompt instead if empty.",
                                                                 elem_id='enhance_negative_prompt')

                            with gr.Accordion("Detection", open=False):
                                enhance_mask_model = gr.Dropdown(label='Mask generation model',
                                                                 choices=flags.inpaint_mask_models,
                                                                 value=modules.config.default_enhance_inpaint_mask_model)
                                enhance_mask_cloth_category = gr.Dropdown(label='Cloth category',
                                                                          choices=flags.inpaint_mask_cloth_category,
                                                                          value=modules.config.default_inpaint_mask_cloth_category,
                                                                          visible=modules.config.default_enhance_inpaint_mask_model == 'u2net_cloth_seg',
                                                                          interactive=True)

                                with gr.Accordion("SAM Options",
                                                  visible=modules.config.default_enhance_inpaint_mask_model == 'sam',
                                                  open=False) as sam_options:
                                    enhance_mask_sam_model = gr.Dropdown(label='SAM model',
                                                                         choices=flags.inpaint_mask_sam_model,
                                                                         value=modules.config.default_inpaint_mask_sam_model,
                                                                         interactive=True)
                                    enhance_mask_box_threshold = gr.Slider(label="Box Threshold", minimum=0.0,
                                                                           maximum=1.0, value=0.3, step=0.05,
                                                                           interactive=True)
                                    enhance_mask_text_threshold = gr.Slider(label="Text Threshold", minimum=0.0,
                                                                            maximum=1.0, value=0.25, step=0.05,
                                                                            interactive=True)
                                    enhance_mask_sam_max_detections = gr.Slider(label="Maximum number of detections",
                                                                                info="Set to 0 to detect all",
                                                                                minimum=0, maximum=10,
                                                                                value=modules.config.default_sam_max_detections,
                                                                                step=1, interactive=True)

                            with gr.Accordion("Inpaint", visible=True, open=False):
                                enhance_inpaint_mode = gr.Dropdown(choices=modules.flags.inpaint_options,
                                                                   value=modules.config.default_inpaint_method,
                                                                   label='Method', interactive=True)
                                enhance_inpaint_disable_initial_latent = gr.Checkbox(
                                    label='Disable initial latent in inpaint', value=False)
                                enhance_inpaint_engine = gr.Dropdown(label='Inpaint Engine',
                                                                     value=modules.config.default_inpaint_engine_version,
                                                                     choices=flags.inpaint_engine_versions,
                                                                     info='Version of Fooocus inpaint model. If set, use performance Quality or Speed (no performance LoRAs) for best results.')
                                enhance_inpaint_strength = gr.Slider(label='Inpaint Denoising Strength',
                                                                     minimum=0.0, maximum=1.0, step=0.001,
                                                                     value=1.0,
                                                                     info='Same as the denoising strength in A1111 inpaint. '
                                                                          'Only used in inpaint, not used in outpaint. '
                                                                          '(Outpaint always use 1.0)')
                                enhance_inpaint_respective_field = gr.Slider(label='Inpaint Respective Field',
                                                                             minimum=0.0, maximum=1.0, step=0.001,
                                                                             value=0.618,
                                                                             info='The area to inpaint. '
                                                                                  'Value 0 is same as "Only Masked" in A1111. '
                                                                                  'Value 1 is same as "Whole Image" in A1111. '
                                                                                  'Only used in inpaint, not used in outpaint. '
                                                                                  '(Outpaint always use 1.0)')
                                enhance_inpaint_erode_or_dilate = gr.Slider(label='Mask Erode or Dilate',
                                                                            minimum=-64, maximum=64, step=1, value=0,
                                                                            info='Positive value will make white area in the mask larger, '
                                                                                 'negative value will make white area smaller. '
                                                                                 '(default is 0, always processed before any mask invert)')
                                enhance_mask_invert = gr.Checkbox(label='Invert Mask', value=False)

                            gr.HTML('<a href="https://github.com/lllyasviel/Fooocus/discussions/3281" target="_blank">\U0001F4D4 Documentation</a>')

                        enhance_ctrls += [
                            enhance_enabled,
                            enhance_mask_dino_prompt_text,
                            enhance_prompt,
                            enhance_negative_prompt,
                            enhance_mask_model,
                            enhance_mask_cloth_category,
                            enhance_mask_sam_model,
                            enhance_mask_text_threshold,
                            enhance_mask_box_threshold,
                            enhance_mask_sam_max_detections,
                            enhance_inpaint_disable_initial_latent,
                            enhance_inpaint_engine,
                            enhance_inpaint_strength,
                            enhance_inpaint_respective_field,
                            enhance_inpaint_erode_or_dilate,
                            enhance_mask_invert
                        ]

                        enhance_inpaint_mode_ctrls += [enhance_inpaint_mode]
                        enhance_inpaint_engine_ctrls += [enhance_inpaint_engine]

                        enhance_inpaint_update_ctrls += [[
                            enhance_inpaint_mode, enhance_inpaint_disable_initial_latent, enhance_inpaint_engine,
                            enhance_inpaint_strength, enhance_inpaint_respective_field
                        ]]

                        enhance_inpaint_mode.change(inpaint_mode_change, inputs=[enhance_inpaint_mode, inpaint_engine_state], outputs=[
                            inpaint_additional_prompt, outpaint_selections, example_inpaint_prompts,
                            enhance_inpaint_disable_initial_latent, enhance_inpaint_engine,
                            enhance_inpaint_strength, enhance_inpaint_respective_field
                        ], show_progress=False, queue=False)

                        enhance_mask_model.change(
                            lambda x: [gr.update(visible=x == 'u2net_cloth_seg')] +
                                      [gr.update(visible=x == 'sam')] * 2 +
                                      [gr.Dataset.update(visible=x == 'sam',
                                                         samples=modules.config.example_enhance_detection_prompts)],
                            inputs=enhance_mask_model,
                            outputs=[enhance_mask_cloth_category, enhance_mask_dino_prompt_text, sam_options,
                                     example_enhance_mask_dino_prompt_text],
                            queue=False, show_progress=False)

            switch_js = "(x) => {if(x){viewer_to_bottom(100);viewer_to_bottom(500);}else{viewer_to_top();} return x;}"
            down_js = "() => {viewer_to_bottom();}"

            input_image_checkbox.change(lambda x: gr.update(visible=x), inputs=input_image_checkbox,
                                        outputs=image_input_panel, queue=False, show_progress=False, _js=switch_js)
            ip_advanced.change(lambda: None, queue=False, show_progress=False, _js=down_js)

            current_tab = gr.Textbox(value='uov', visible=False)
            uov_tab.select(lambda: 'uov', outputs=current_tab, queue=False, _js=down_js, show_progress=False)
            inpaint_tab.select(lambda: 'inpaint', outputs=current_tab, queue=False, _js=down_js, show_progress=False)
            ip_tab.select(lambda: 'ip', outputs=current_tab, queue=False, _js=down_js, show_progress=False)
            describe_tab.select(lambda: 'desc', outputs=current_tab, queue=False, _js=down_js, show_progress=False)
            enhance_tab.select(lambda: 'enhance', outputs=current_tab, queue=False, _js=down_js, show_progress=False)
            metadata_tab.select(lambda: 'metadata', outputs=current_tab, queue=False, _js=down_js, show_progress=False)
            enhance_checkbox.change(lambda x: gr.update(visible=x), inputs=enhance_checkbox,
                                        outputs=enhance_input_panel, queue=False, show_progress=False, _js=switch_js)

        with settings_place:
            with gr.Tab(label='Settings'):
                if not args_manager.args.disable_preset_selection:
                    preset_selection = gr.Dropdown(label='Preset',
                                                   choices=modules.config.available_presets,
                                                   value=args_manager.args.preset if args_manager.args.preset else "initial",
                                                   interactive=True)

                with gr.Accordion(label='Aspect Ratios', open=False, elem_id='aspect_ratios_accordion', elem_classes='quiet') as aspect_ratios_accordion:
                    aspect_ratios_selection = gr.Radio(label='Aspect Ratios', show_label=False,
                                                       choices=modules.config.available_aspect_ratios_labels,
                                                       value=modules.config.default_aspect_ratio,
                                                       info='width × height',
                                                       elem_classes='aspect_ratios')

                    aspect_ratios_selection.change(lambda x: None, inputs=aspect_ratios_selection, queue=False, show_progress=False, _js='(x)=>{refresh_aspect_ratios_label(x);}')
                    shared.gradio_root.load(lambda x: None, inputs=aspect_ratios_selection, queue=False, show_progress=False, _js='(x)=>{refresh_aspect_ratios_label(x);}')

                output_format = gr.Radio(label='Output Format',
                                         choices=flags.OutputFormat.list(),
                                         value=modules.config.default_output_format)

                negative_prompt = gr.Textbox(label='Negative Prompt', show_label=True, placeholder="Type prompt here.",
                                             info='Describing what you do not want to see.', lines=2,
                                             elem_id='negative_prompt',
                                             value=modules.config.default_prompt_negative)
                seed_random = gr.Checkbox(label='Random', value=True)
                image_seed = gr.Textbox(label='Seed', value=0, max_lines=1, visible=False) # workaround for https://github.com/gradio-app/gradio/issues/5354

                def random_checked(r):
                    return gr.update(visible=not r)

                def refresh_seed(r, seed_string):
                    if r:
                        return random.randint(constants.MIN_SEED, constants.MAX_SEED)
                    else:
                        try:
                            seed_value = int(seed_string)
                            if constants.MIN_SEED <= seed_value <= constants.MAX_SEED:
                                return seed_value
                        except ValueError:
                            pass
                        return random.randint(constants.MIN_SEED, constants.MAX_SEED)

                seed_random.change(random_checked, inputs=[seed_random], outputs=[image_seed],
                                   queue=False, show_progress=False)

                def update_history_link():
                    if args_manager.args.disable_image_log:
                        return gr.update(value='')

                    return gr.update(value=f'<a href="file={get_current_html_path(output_format)}" target="_blank">Open the full history log</a>')

                history_link = gr.HTML()
                shared.gradio_root.load(update_history_link, outputs=history_link, queue=False, show_progress=False)

            with gr.Tab(label='Styles', elem_classes=['style_selections_tab']):
                style_sorter.try_load_sorted_styles(
                    style_names=legal_style_names,
                    default_selected=modules.config.default_styles)

                style_search_bar = gr.Textbox(show_label=False, container=False,
                                              placeholder="\U0001F50E Type here to search styles ...",
                                              value="",
                                              label='Search Styles')
                style_selections = gr.CheckboxGroup(show_label=False, container=False,
                                                    choices=copy.deepcopy(style_sorter.all_styles),
                                                    value=copy.deepcopy(modules.config.default_styles),
                                                    label='Selected Styles',
                                                    elem_classes=['style_selections'])
                gradio_receiver_style_selections = gr.Textbox(elem_id='gradio_receiver_style_selections', visible=False)

                shared.gradio_root.load(lambda: gr.update(choices=copy.deepcopy(style_sorter.all_styles)),
                                        outputs=style_selections)

                style_search_bar.change(style_sorter.search_styles,
                                        inputs=[style_selections, style_search_bar],
                                        outputs=style_selections,
                                        queue=False,
                                        show_progress=False).then(
                    lambda: None, _js='()=>{refresh_style_localization();}')

                gradio_receiver_style_selections.input(style_sorter.sort_styles,
                                                       inputs=style_selections,
                                                       outputs=style_selections,
                                                       queue=False,
                                                       show_progress=False).then(
                    lambda: None, _js='()=>{refresh_style_localization();}')

            with gr.Tab(label='Models'):
                with gr.Group():
                    with gr.Row():
                        base_model = gr.Dropdown(label='Base Model', choices=[*sentence_models.NAMES, *modules.config.model_filenames], value=FIRST_MODEL, show_label=True)
                        refiner_model = gr.Dropdown(label='Refiner (SDXL or SD 1.5)', choices=['None'] + modules.config.model_filenames, value=modules.config.default_refiner_model_name, show_label=True)

                    refiner_switch = gr.Slider(label='Refiner Switch At', minimum=0.1, maximum=1.0, step=0.0001,
                                               info='Use 0.4 for SD1.5 realistic models; '
                                                    'or 0.667 for SD1.5 anime models; '
                                                    'or 0.8 for XL-refiners; '
                                                    'or any value for switching two SDXL models.',
                                               value=modules.config.default_refiner_switch,
                                               visible=modules.config.default_refiner_model_name != 'None')

                    refiner_model.change(lambda x: gr.update(visible=x != 'None'),
                                         inputs=refiner_model, outputs=refiner_switch, show_progress=False, queue=False)

                with gr.Group():
                    lora_ctrls = []

                    for i, (enabled, filename, weight) in enumerate(modules.config.default_loras):
                        with gr.Row():
                            lora_enabled = gr.Checkbox(label='Enable', value=enabled,
                                                       elem_classes=['lora_enable', 'min_check'], scale=1)
                            lora_model = gr.Dropdown(label=f'LoRA {i + 1}',
                                                     choices=['None'] + modules.config.lora_filenames, value=filename,
                                                     elem_classes='lora_model', scale=5)
                            lora_weight = gr.Slider(label='Weight', minimum=modules.config.default_loras_min_weight,
                                                    maximum=modules.config.default_loras_max_weight, step=0.01, value=weight,
                                                    elem_classes='lora_weight', scale=5)
                            lora_ctrls += [lora_enabled, lora_model, lora_weight]

                with gr.Row():
                    refresh_files = gr.Button(label='Refresh', value='\U0001f504 Refresh All Files', variant='secondary', elem_classes='refresh_button')
            with gr.Tab(label='Advanced'):
                guidance_scale = gr.Slider(label='Guidance Scale', minimum=1.0, maximum=30.0, step=0.01,
                                           value=modules.config.default_cfg_scale,
                                           info='Higher value means style is cleaner, vivider, and more artistic.')
                sharpness = gr.Slider(label='Image Sharpness', minimum=0.0, maximum=30.0, step=0.001,
                                      value=modules.config.default_sample_sharpness,
                                      info='Higher value means image and texture are sharper.')
                gr.HTML('<a href="https://github.com/lllyasviel/Fooocus/discussions/117" target="_blank">\U0001F4D4 Documentation</a>')
                dev_mode = gr.Checkbox(label='Developer Debug Mode', value=modules.config.default_developer_debug_mode_checkbox, container=False)

                with gr.Column(visible=modules.config.default_developer_debug_mode_checkbox) as dev_tools:
                    with gr.Tab(label='Debug Tools'):
                        adm_scaler_positive = gr.Slider(label='Positive ADM Guidance Scaler', minimum=0.1, maximum=3.0,
                                                        step=0.001, value=1.5, info='The scaler multiplied to positive ADM (use 1.0 to disable). ')
                        adm_scaler_negative = gr.Slider(label='Negative ADM Guidance Scaler', minimum=0.1, maximum=3.0,
                                                        step=0.001, value=0.8, info='The scaler multiplied to negative ADM (use 1.0 to disable). ')
                        adm_scaler_end = gr.Slider(label='ADM Guidance End At Step', minimum=0.0, maximum=1.0,
                                                   step=0.001, value=0.3,
                                                   info='When to end the guidance from positive/negative ADM. ')

                        refiner_swap_method = gr.Dropdown(label='Refiner swap method', value=flags.refiner_swap_method,
                                                          choices=['joint', 'separate', 'vae'])

                        adaptive_cfg = gr.Slider(label='CFG Mimicking from TSNR', minimum=1.0, maximum=30.0, step=0.01,
                                                 value=modules.config.default_cfg_tsnr,
                                                 info='Enabling Fooocus\'s implementation of CFG mimicking for TSNR '
                                                      '(effective when real CFG > mimicked CFG).')
                        clip_skip = gr.Slider(label='CLIP Skip', minimum=1, maximum=flags.clip_skip_max, step=1,
                                                 value=modules.config.default_clip_skip,
                                                 info='Bypass CLIP layers to avoid overfitting (use 1 to not skip any layers, 2 is recommended).')
                        sampler_name = gr.Dropdown(label='Sampler', choices=flags.sampler_list,
                                                   value=modules.config.default_sampler)
                        scheduler_name = gr.Dropdown(label='Scheduler', choices=flags.scheduler_list,
                                                     value=modules.config.default_scheduler)
                        vae_name = gr.Dropdown(label='VAE', choices=[modules.flags.default_vae] + modules.config.vae_filenames,
                                                     value=modules.config.default_vae, show_label=True)

                        generate_image_grid = gr.Checkbox(label='Generate Image Grid for Each Batch',
                                                          info='(Experimental) This may cause performance problems on some computers and certain internet conditions.',
                                                          value=False)

                        overwrite_step = gr.Slider(label='Forced Overwrite of Sampling Step',
                                                   minimum=-1, maximum=200, step=1,
                                                   value=modules.config.default_overwrite_step,
                                                   info='Set as -1 to disable. For developer debugging.')
                        overwrite_switch = gr.Slider(label='Forced Overwrite of Refiner Switch Step',
                                                     minimum=-1, maximum=200, step=1,
                                                     value=modules.config.default_overwrite_switch,
                                                     info='Set as -1 to disable. For developer debugging.')
                        overwrite_width = gr.Slider(label='Forced Overwrite of Generating Width',
                                                    minimum=-1, maximum=2048, step=1, value=-1,
                                                    info='Set as -1 to disable. For developer debugging. '
                                                         'Results will be worse for non-standard numbers that SDXL is not trained on.')
                        overwrite_height = gr.Slider(label='Forced Overwrite of Generating Height',
                                                     minimum=-1, maximum=2048, step=1, value=-1,
                                                     info='Set as -1 to disable. For developer debugging. '
                                                          'Results will be worse for non-standard numbers that SDXL is not trained on.')
                        overwrite_vary_strength = gr.Slider(label='Forced Overwrite of Denoising Strength of "Vary"',
                                                            minimum=-1, maximum=1.0, step=0.001, value=-1,
                                                            info='Set as negative number to disable. For developer debugging.')
                        overwrite_upscale_strength = gr.Slider(label='Forced Overwrite of Denoising Strength of "Upscale"',
                                                               minimum=-1, maximum=1.0, step=0.001,
                                                               value=modules.config.default_overwrite_upscale,
                                                               info='Set as negative number to disable. For developer debugging.')

                        disable_preview = gr.Checkbox(label='Disable Preview', value=modules.config.default_black_out_nsfw,
                                                      interactive=not modules.config.default_black_out_nsfw,
                                                      info='Disable preview during generation.')
                        disable_intermediate_results = gr.Checkbox(label='Disable Intermediate Results',
                                                      value=flags.Performance.has_restricted_features(modules.config.default_performance),
                                                      info='Disable intermediate results during generation, only show final gallery.')

                        disable_seed_increment = gr.Checkbox(label='Disable seed increment',
                                                             info='Disable automatic seed increment when image number is > 1.',
                                                             value=False)
                        read_wildcards_in_order = gr.Checkbox(label="Read wildcards in order", value=False)

                        black_out_nsfw = gr.Checkbox(label='Black Out NSFW', value=modules.config.default_black_out_nsfw,
                                                     interactive=not modules.config.default_black_out_nsfw,
                                                     info='Use black image if NSFW is detected.')

                        black_out_nsfw.change(lambda x: gr.update(value=x, interactive=not x),
                                              inputs=black_out_nsfw, outputs=disable_preview, queue=False,
                                              show_progress=False)

                        if not args_manager.args.disable_image_log:
                            save_final_enhanced_image_only = gr.Checkbox(label='Save only final enhanced image',
                                                                         value=modules.config.default_save_only_final_enhanced_image)

                        if not args_manager.args.disable_metadata:
                            save_metadata_to_images = gr.Checkbox(label='Save Metadata to Images', value=modules.config.default_save_metadata_to_images,
                                                                  info='Adds parameters to generated images allowing manual regeneration.')
                            metadata_scheme = gr.Radio(label='Metadata Scheme', choices=flags.metadata_scheme, value=modules.config.default_metadata_scheme,
                                                       info='Image Prompt parameters are not included. Use png and a1111 for compatibility with Civitai.',
                                                       visible=modules.config.default_save_metadata_to_images)

                            save_metadata_to_images.change(lambda x: gr.update(visible=x), inputs=[save_metadata_to_images], outputs=[metadata_scheme],
                                                           queue=False, show_progress=False)

                    with gr.Tab(label='Control'):
                        debugging_cn_preprocessor = gr.Checkbox(label='Debug Preprocessors', value=False,
                                                                info='See the results from preprocessors.')
                        skipping_cn_preprocessor = gr.Checkbox(label='Skip Preprocessors', value=False,
                                                               info='Do not preprocess images. (Inputs are already canny/depth/cropped-face/etc.)')

                        mixing_image_prompt_and_vary_upscale = gr.Checkbox(label='Mixing Image Prompt and Vary/Upscale',
                                                                           value=False)
                        mixing_image_prompt_and_inpaint = gr.Checkbox(label='Mixing Image Prompt and Inpaint',
                                                                      value=False)

                        controlnet_softness = gr.Slider(label='Softness of ControlNet', minimum=0.0, maximum=1.0,
                                                        step=0.001, value=0.25,
                                                        info='Similar to the Control Mode in A1111 (use 0.0 to disable). ')

                        with gr.Tab(label='Canny'):
                            canny_low_threshold = gr.Slider(label='Canny Low Threshold', minimum=1, maximum=255,
                                                            step=1, value=64)
                            canny_high_threshold = gr.Slider(label='Canny High Threshold', minimum=1, maximum=255,
                                                             step=1, value=128)

                    with gr.Tab(label='Inpaint'):
                        debugging_inpaint_preprocessor = gr.Checkbox(label='Debug Inpaint Preprocessing', value=False)
                        debugging_enhance_masks_checkbox = gr.Checkbox(label='Debug Enhance Masks', value=False,
                                                                       info='Show enhance masks in preview and final results')
                        debugging_dino = gr.Checkbox(label='Debug GroundingDINO', value=False,
                                                     info='Use GroundingDINO boxes instead of more detailed SAM masks')
                        inpaint_disable_initial_latent = gr.Checkbox(label='Disable initial latent in inpaint', value=False)
                        inpaint_engine = gr.Dropdown(label='Inpaint Engine',
                                                     value=modules.config.default_inpaint_engine_version,
                                                     choices=flags.inpaint_engine_versions,
                                                     info='Version of Fooocus inpaint model. If set, use performance Quality or Speed (no performance LoRAs) for best results.')
                        inpaint_strength = gr.Slider(label='Inpaint Denoising Strength',
                                                     minimum=0.0, maximum=1.0, step=0.001, value=1.0,
                                                     info='Same as the denoising strength in A1111 inpaint. '
                                                          'Only used in inpaint, not used in outpaint. '
                                                          '(Outpaint always use 1.0)')
                        inpaint_respective_field = gr.Slider(label='Inpaint Respective Field',
                                                             minimum=0.0, maximum=1.0, step=0.001, value=0.618,
                                                             info='The area to inpaint. '
                                                                  'Value 0 is same as "Only Masked" in A1111. '
                                                                  'Value 1 is same as "Whole Image" in A1111. '
                                                                  'Only used in inpaint, not used in outpaint. '
                                                                  '(Outpaint always use 1.0)')
                        inpaint_erode_or_dilate = gr.Slider(label='Mask Erode or Dilate',
                                                            minimum=-64, maximum=64, step=1, value=0,
                                                            info='Positive value will make white area in the mask larger, '
                                                                 'negative value will make white area smaller. '
                                                                 '(default is 0, always processed before any mask invert)')
                        dino_erode_or_dilate = gr.Slider(label='GroundingDINO Box Erode or Dilate',
                                                         minimum=-64, maximum=64, step=1, value=0,
                                                         info='Positive value will make white area in the mask larger, '
                                                              'negative value will make white area smaller. '
                                                              '(default is 0, processed before SAM)')

                        inpaint_mask_color = gr.ColorPicker(label='Inpaint brush color', value='#FFFFFF', elem_id='inpaint_brush_color')

                        inpaint_ctrls = [debugging_inpaint_preprocessor, inpaint_disable_initial_latent, inpaint_engine,
                                         inpaint_strength, inpaint_respective_field,
                                         inpaint_advanced_masking_checkbox, invert_mask_checkbox, inpaint_erode_or_dilate]

                        inpaint_advanced_masking_checkbox.change(lambda x: [gr.update(visible=x)] * 2,
                                                                 inputs=inpaint_advanced_masking_checkbox,
                                                                 outputs=[inpaint_mask_image, inpaint_mask_generation_col],
                                                                 queue=False, show_progress=False)

                        inpaint_mask_color.change(lambda x: gr.update(brush_color=x), inputs=inpaint_mask_color,
                                                  outputs=inpaint_input_image,
                                                  queue=False, show_progress=False)

                    with gr.Tab(label='FreeU'):
                        freeu_enabled = gr.Checkbox(label='Enabled', value=False)
                        freeu_b1 = gr.Slider(label='B1', minimum=0, maximum=2, step=0.01, value=1.01)
                        freeu_b2 = gr.Slider(label='B2', minimum=0, maximum=2, step=0.01, value=1.02)
                        freeu_s1 = gr.Slider(label='S1', minimum=0, maximum=4, step=0.01, value=0.99)
                        freeu_s2 = gr.Slider(label='S2', minimum=0, maximum=4, step=0.01, value=0.95)
                        freeu_ctrls = [freeu_enabled, freeu_b1, freeu_b2, freeu_s1, freeu_s2]

                def dev_mode_checked(r):
                    return gr.update(visible=r)

                dev_mode.change(dev_mode_checked, inputs=[dev_mode], outputs=[dev_tools],
                                queue=False, show_progress=False)

                def refresh_files_clicked():
                    modules.config.update_files()
                    results = [gr.update(choices=[*sentence_models.NAMES, *modules.config.model_filenames])]
                    results += [gr.update(choices=['None'] + modules.config.model_filenames)]
                    results += [gr.update(choices=[flags.default_vae] + modules.config.vae_filenames)]
                    if not args_manager.args.disable_preset_selection:
                        results += [gr.update(choices=modules.config.available_presets)]
                    for i in range(modules.config.default_max_lora_number):
                        results += [gr.update(interactive=True),
                                    gr.update(choices=['None'] + modules.config.lora_filenames), gr.update()]
                    return results

                refresh_files_output = [base_model, refiner_model, vae_name]
                if not args_manager.args.disable_preset_selection:
                    refresh_files_output += [preset_selection]
                refresh_files.click(refresh_files_clicked, [], refresh_files_output + lora_ctrls,
                                    queue=False, show_progress=False)

        with studio_panel:
            with gr.Row(elem_id='generate_bar'):
                drawn_by = gr.HTML(studio.drawn_by_html(FIRST_MODEL), elem_id='drawn_by')
                generate_button = gr.Button(label="Generate", value="Generate", elem_classes='type_row', elem_id='generate_button', visible=True)
                reset_button = gr.Button(label="Reconnect", value="Reconnect", elem_classes='type_row', elem_id='reset_button', visible=False)
                load_parameter_button = gr.Button(label="Load Parameters", value="Load Parameters", elem_classes='type_row', elem_id='load_parameter_button', visible=False)
                skip_button = gr.Button(label="Skip", value="Skip", elem_classes='type_row_half', elem_id='skip_button', visible=False)
                stop_button = gr.Button(label="Stop", value="Stop", elem_classes='type_row_half', elem_id='stop_button', visible=False)

                stop_button.click(runner.stop, queue=False, show_progress=False, _js='cancelGenerateForever')
                skip_button.click(runner.skip, queue=False, show_progress=False)

        with studio_canvas:
            start_view = gr.HTML(studio.start_html('file=sdxl_styles/samples/'), elem_id='start_view')
            with gr.Row():
                progress_window = grh.Image(label='Preview', show_label=True, visible=False, height=768,
                                            elem_classes=['main_view'])
                progress_gallery = gr.Gallery(label='Finished Images', show_label=True, object_fit='contain',
                                              height=768, visible=False, elem_classes=['main_view', 'image_gallery'])
            progress_html = gr.HTML(value=modules.html.make_progress_html(32, 'Progress 32%'), visible=False,
                                    elem_id='progress-bar', elem_classes='progress-bar')
            queue_list = gr.HTML(visible=False, elem_id='queue_list')
            queue_command, run_started = pages.command_box('queue_command'), gr.Textbox(visible=False, elem_id='run_started')
            gallery = gr.Gallery(label='Gallery', show_label=False, object_fit='contain', visible=True, height=768, preview=True,
                                 elem_classes=['main_view', 'final_gallery', 'image_gallery'], elem_id='final_gallery')
            compare_view = gr.HTML(visible=False, elem_id='compare_view')
            with gr.Column(elem_id='result_tools'):
                with gr.Row(elem_id='change_bar'):
                    quick_text = gr.Textbox(show_label=False, container=False, label='Change this picture with words', lines=1, max_lines=1, elem_id='quick_text',
                                            placeholder='Change this picture: make it evening, remove the car, ...')
                    quick_button = gr.Button(value='Change it', size='sm', elem_id='quick_change')
                with gr.Row(elem_id='quick_actions', elem_classes='tools'):
                    result_compare_button = gr.Button(value='Before and after', size='sm', elem_id='result_compare')
                    result_favourite_button = gr.Button(value='Favourite', size='sm', elem_id='result_favourite')
                    result_editor_button = gr.Button(value='Photo editor', size='sm', elem_id='result_editor')
                    result_reuse_button = gr.Button(value='Use its settings', size='sm', elem_id='result_reuse')
                    gr.HTML('<button type="button" id="result_more" class="tool" aria-expanded="false" aria-controls="result_section" onclick="studio_more(this)">More</button>')
                with gr.Column(elem_id='result_section'):
                    with gr.Row(elem_classes='tools', elem_id='result_actions'):
                        result_tiled_button = gr.Button(value='See it repeated', size='sm', elem_id='result_tiled')
                        result_look_button = gr.Button(value='Save as my look', size='sm', elem_id='result_look')
                        result_follow_button = gr.Button(value='Continue from this', size='sm', elem_id='result_follow')
                        result_project_button = gr.Button(value='Add to project', size='sm', elem_id='result_project')
                    with gr.Row(visible=False, elem_classes='tools', elem_id='look_form') as look_form:
                        look_name = gr.Textbox(label='Name of your look', show_label=False, container=False, placeholder='Name of your look', lines=1, max_lines=1, elem_id='look_name')
                        look_save_button = gr.Button(value='Save look', size='sm', elem_id='look_save')
                    result_details = gr.HTML(elem_id='result_details')
                result_files = gr.File(label='Ready to download', visible=False, elem_id='result_files')
            with gr.Column(visible=False, elem_id='understood') as understood_card:
                understood_view = gr.HTML(elem_id='understood_view')
                understood_text = gr.Textbox(label='What the picture is made from', lines=3, elem_id='understood_text')
                with gr.Row(elem_classes='tools'):
                    draw_this_button = gr.Button(value='Draw this text', size='sm', elem_id='draw_this')
                    gr.HTML('<p class="quiet_text">Something wrong? Correct the text, then draw it exactly as it says.</p>')

        with workspace, gr.Tab(label='Projects', id='projects') as projects_tab:
            on_projects = pages.projects_page()
        with workspace, gr.Tab(label='Make', id='make') as make_tab:
            on_make = pages.make_page()
        with workspace, gr.Tab(label='Photo editor', id='editor'):
            editor = pages.editor_page()

        with workspace, gr.Tab(label='History', id='history') as history_tab:
            with gr.Row(elem_id='history_bar', elem_classes='tools'):
                history_search = gr.Textbox(show_label=False, container=False, label='Search', placeholder='Search prompts, styles or dates', elem_id='history_search')
                history_album = gr.Dropdown(show_label=False, container=False, label='Album', choices=[studio.ALL_PICTURES], value=studio.ALL_PICTURES, elem_id='history_album')
                history_favourites = gr.Checkbox(label='Favourites only', value=False, container=False, elem_id='history_favourites')
                gr.HTML('<button type="button" id="history_select" class="tool" aria-pressed="false" onclick="history_selecting()">Select</button>', elem_id='history_select_box')
                history_zip_button = gr.Button(value='Download all', size='sm', elem_id='history_zip')
                history_sheet_button = gr.Button(value='Contact sheet', size='sm', elem_id='history_sheet')
            with gr.Row(elem_id='history_bulk', elem_classes='tools'):
                gr.HTML('<span id="marked_count" aria-live="polite">Click the pictures you want</span>', elem_id='marked_box')
                album_name = gr.Dropdown(show_label=False, container=False, label='Album', choices=[], value=None, allow_custom_value=True, elem_id='album_name')
                album_add_button = gr.Button(value='Add to album', size='sm', elem_id='album_add')
                album_remove_button = gr.Button(value='Take out of this album', size='sm', visible=False, elem_id='album_remove')
                marked_zip_button = gr.Button(value='Download', size='sm', elem_id='marked_zip')
                marked_favourite_button = gr.Button(value='Favourite', size='sm', elem_id='marked_favourite')
                marked_delete_button = gr.Button(value='Delete', size='sm', elem_id='marked_delete')
                history_marked = gr.Textbox(visible=False, elem_id='history_marked')
            history_file = gr.File(label='Ready to download', visible=False, elem_id='history_file')
            with gr.Row(elem_id='history_row'):
                history_nothing = gr.HTML(visible=False, elem_id='history_nothing')
                history_gallery = gr.Gallery(label='History', show_label=False, object_fit='cover', columns=6,
                                             height='auto', allow_preview=False, elem_id='history_gallery')
                with gr.Column(elem_id='history_side'):
                    history_picture = gr.HTML(studio.HISTORY_EMPTY, elem_id='history_picture')
                    with gr.Column(visible=False) as history_tools:
                        history_details = gr.Textbox(label='How it was made', lines=5, interactive=False, show_copy_button=True, elem_id='history_details')
                        history_note = gr.Textbox(label='Note', lines=2, placeholder='Your own words, you can search for them', elem_id='history_note')
                        with gr.Row(elem_classes='tools'):
                            history_reuse_button = gr.Button(value='Reuse settings', size='sm', elem_id='history_reuse')
                            history_input_button = gr.Button(value='Use in Create', size='sm', elem_id='history_input')
                            history_change_button = gr.Button(value='Change it with words', size='sm', elem_id='history_change')
                            history_editor_button = gr.Button(value='Photo editor', size='sm', elem_id='history_editor')
                            history_favourite_button = gr.Button(value='Favourite', size='sm', elem_id='history_favourite')
                            history_delete_button = gr.Button(value='Delete', size='sm', elem_id='history_delete')
                    history_undo_button = gr.Button(value='Undo delete', size='sm', visible=False, elem_id='history_undo')
            with gr.Row(elem_id='history_pages', elem_classes='tools'):
                history_newer_button = gr.Button(value='Newer', size='sm', elem_id='history_newer')
                history_position = gr.Markdown('', elem_id='history_position')
                history_older_button = gr.Button(value='Older', size='sm', elem_id='history_older')

        state_is_generating = gr.State(False)
        results_state = gr.State([])
        source_state = gr.State({})  # result -> the image it was made from

        load_data_outputs = [advanced_checkbox, image_number, prompt, negative_prompt, style_selections,
                             performance_selection, overwrite_step, overwrite_switch, aspect_ratios_selection,
                             overwrite_width, overwrite_height, guidance_scale, sharpness, adm_scaler_positive,
                             adm_scaler_negative, adm_scaler_end, refiner_swap_method, adaptive_cfg, clip_skip,
                             base_model, refiner_model, refiner_switch, sampler_name, scheduler_name, vae_name,
                             seed_random, image_seed, inpaint_engine, inpaint_engine_state,
                             inpaint_mode] + enhance_inpaint_mode_ctrls + [generate_button,
                             load_parameter_button] + freeu_ctrls + lora_ctrls

        if not args_manager.args.disable_preset_selection:
            def preset_selection_change(preset, is_generating, inpaint_mode):
                preset_content = modules.config.try_get_preset_content(preset) if preset != 'initial' else {}
                preset_prepared = modules.meta_parser.parse_meta_from_preset(preset_content)

                default_model = preset_prepared.get('base_model')
                previous_default_models = preset_prepared.get('previous_default_models', [])
                checkpoint_downloads = preset_prepared.get('checkpoint_downloads', {})
                embeddings_downloads = preset_prepared.get('embeddings_downloads', {})
                lora_downloads = preset_prepared.get('lora_downloads', {})
                vae_downloads = preset_prepared.get('vae_downloads', {})

                preset_prepared['base_model'], preset_prepared['checkpoint_downloads'] = launch.download_models(
                    default_model, previous_default_models, checkpoint_downloads, embeddings_downloads, lora_downloads,
                    vae_downloads)

                if 'prompt' in preset_prepared and preset_prepared.get('prompt') == '':
                    del preset_prepared['prompt']

                return modules.meta_parser.load_parameter_button_click(json.dumps(preset_prepared), is_generating, inpaint_mode)


            def inpaint_engine_state_change(inpaint_engine_version, *args):
                if inpaint_engine_version == 'empty':
                    inpaint_engine_version = modules.config.default_inpaint_engine_version

                result = []
                for inpaint_mode in args:
                    if inpaint_mode != modules.flags.inpaint_option_detail:
                        result.append(gr.update(value=inpaint_engine_version))
                    else:
                        result.append(gr.update())

                return result

            preset_selection.change(preset_selection_change, inputs=[preset_selection, state_is_generating, inpaint_mode], outputs=load_data_outputs, queue=True, show_progress=True) \
                .then(fn=style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False) \
                .then(lambda: None, _js='()=>{refresh_style_localization();}') \
                .then(inpaint_engine_state_change, inputs=[inpaint_engine_state] + enhance_inpaint_mode_ctrls, outputs=enhance_inpaint_engine_ctrls, queue=False, show_progress=False)

        performance_selection.change(lambda x: [gr.update(interactive=not flags.Performance.has_restricted_features(x))] * 11 +
                                               [gr.update(visible=not flags.Performance.has_restricted_features(x))] * 1 +
                                               [gr.update(value=flags.Performance.has_restricted_features(x))] * 1,
                                     inputs=performance_selection,
                                     outputs=[
                                         guidance_scale, sharpness, adm_scaler_end, adm_scaler_positive,
                                         adm_scaler_negative, refiner_switch, refiner_model, sampler_name,
                                         scheduler_name, adaptive_cfg, refiner_swap_method, negative_prompt, disable_intermediate_results
                                     ], queue=False, show_progress=False)

        output_format.input(lambda x: gr.update(output_format=x), inputs=output_format)

        inpaint_mode.change(inpaint_mode_change, inputs=[inpaint_mode, inpaint_engine_state], outputs=[
            inpaint_additional_prompt, outpaint_selections, example_inpaint_prompts,
            inpaint_disable_initial_latent, inpaint_engine,
            inpaint_strength, inpaint_respective_field
        ], show_progress=False, queue=False)

        # load configured default_inpaint_method
        default_inpaint_ctrls = [inpaint_mode, inpaint_disable_initial_latent, inpaint_engine, inpaint_strength, inpaint_respective_field]
        for mode, disable_initial_latent, engine, strength, respective_field in [default_inpaint_ctrls] + enhance_inpaint_update_ctrls:
            shared.gradio_root.load(inpaint_mode_change, inputs=[mode, inpaint_engine_state], outputs=[
                inpaint_additional_prompt, outpaint_selections, example_inpaint_prompts, disable_initial_latent,
                engine, strength, respective_field
            ], show_progress=False, queue=False)

        generate_mask_button.click(fn=when_free(generate_mask),
                                   inputs=[inpaint_input_image, inpaint_mask_model, inpaint_mask_cloth_category,
                                           inpaint_mask_dino_prompt_text, inpaint_mask_sam_model,
                                           inpaint_mask_box_threshold, inpaint_mask_text_threshold,
                                           inpaint_mask_sam_max_detections, dino_erode_or_dilate, debugging_dino],
                                   outputs=inpaint_mask_image, show_progress=True, queue=True)

        ctrls = [generate_image_grid]
        ctrls += [
            prompt, negative_prompt, style_selections,
            performance_selection, aspect_ratios_selection, image_number, output_format, image_seed,
            read_wildcards_in_order, sharpness, guidance_scale
        ]

        ctrls += [base_model, refiner_model, refiner_switch] + lora_ctrls
        ctrls += [input_image_checkbox, current_tab]
        ctrls += [uov_method, uov_input_image]
        ctrls += [outpaint_selections, inpaint_input_image, inpaint_additional_prompt, inpaint_mask_image]
        ctrls += [disable_preview, disable_intermediate_results, disable_seed_increment, black_out_nsfw]
        ctrls += [adm_scaler_positive, adm_scaler_negative, adm_scaler_end, adaptive_cfg, clip_skip]
        ctrls += [sampler_name, scheduler_name, vae_name]
        ctrls += [overwrite_step, overwrite_switch, overwrite_width, overwrite_height, overwrite_vary_strength]
        ctrls += [overwrite_upscale_strength, mixing_image_prompt_and_vary_upscale, mixing_image_prompt_and_inpaint]
        ctrls += [debugging_cn_preprocessor, skipping_cn_preprocessor, canny_low_threshold, canny_high_threshold]
        ctrls += [refiner_swap_method, controlnet_softness]
        ctrls += freeu_ctrls
        ctrls += inpaint_ctrls

        if not args_manager.args.disable_image_log:
            ctrls += [save_final_enhanced_image_only]

        if not args_manager.args.disable_metadata:
            ctrls += [save_metadata_to_images, metadata_scheme]

        ctrls += ip_ctrls
        ctrls += [debugging_dino, dino_erode_or_dilate, debugging_enhance_masks_checkbox,
                  enhance_input_image, enhance_checkbox, enhance_uov_method, enhance_uov_processing_order,
                  enhance_uov_prompt_type]
        ctrls += enhance_ctrls

        studio_ctrls = dict(prompt=prompt, image_number=image_number, input_image_checkbox=input_image_checkbox, current_tab=current_tab,
                            uov_method=uov_method, uov_input_image=uov_input_image,
                            outpaint_selections=outpaint_selections, inpaint_input_image=inpaint_input_image,
                            inpaint_additional_prompt=inpaint_additional_prompt, inpaint_mask_image=inpaint_mask_image,
                            mixing_image_prompt_and_vary_upscale=mixing_image_prompt_and_vary_upscale,
                            mixing_image_prompt_and_inpaint=mixing_image_prompt_and_inpaint,
                            inpaint_disable_initial_latent=inpaint_disable_initial_latent,
                            inpaint_engine=inpaint_engine, inpaint_strength=inpaint_strength,
                            inpaint_respective_field=inpaint_respective_field,
                            inpaint_advanced_masking_checkbox=inpaint_advanced_masking_checkbox,
                            invert_mask_checkbox=invert_mask_checkbox, inpaint_erode_or_dilate=inpaint_erode_or_dilate,
                            style_selections=style_selections, enhance_input_image=enhance_input_image,
                            negative_prompt=negative_prompt, performance_selection=performance_selection, aspect_ratios_selection=aspect_ratios_selection,
                            image_seed=image_seed, sharpness=sharpness, guidance_scale=guidance_scale, base_model=base_model, refiner_model=refiner_model,
                            refiner_switch=refiner_switch, sampler_name=sampler_name, scheduler_name=scheduler_name, vae_name=vae_name,
                            overwrite_width=overwrite_width, overwrite_height=overwrite_height,
                            enhance_checkbox=enhance_checkbox, enhance_uov_method=enhance_uov_method)
        for slot, inputs in enumerate(zip(ip_images, ip_stops, ip_weights, ip_types)):
            studio_ctrls |= {name + (f'_{slot}' if slot else ''): x for name, x in zip(('ip_image', 'ip_stop', 'ip_weight', 'ip_type'), inputs)}
        for i, x in enumerate(enhance_ctrls):
            tab, field = divmod(i, len(studio.ENHANCE_FIELDS))
            studio_ctrls[f'enhance_{tab}_{studio.ENHANCE_FIELDS[field]}'] = x
        for i, x in enumerate(lora_ctrls):
            studio_ctrls[f'lora_{("enabled", "model", "weight")[i % 3]}_{i // 3}'] = x
        studio_ctrl_index = {name: next(i for i, c in enumerate(ctrls) if c is ctrl) for name, ctrl in studio_ctrls.items()}  # positions in the worker's arguments

        def parse_meta(raw_prompt_txt, is_generating):
            loaded_json = None
            if is_json(raw_prompt_txt):
                loaded_json = json.loads(raw_prompt_txt)

            if loaded_json is None:
                if is_generating:
                    return gr.update(), gr.update(), gr.update()
                else:
                    return gr.update(), gr.update(visible=True), gr.update(visible=False)

            return json.dumps(loaded_json), gr.update(visible=False), gr.update(visible=True)

        prompt.input(parse_meta, inputs=[prompt, state_is_generating], outputs=[prompt, generate_button, load_parameter_button], queue=False, show_progress=False)

        load_parameter_button.click(modules.meta_parser.load_parameter_button_click, inputs=[prompt, state_is_generating, inpaint_mode], outputs=load_data_outputs, queue=False, show_progress=False)

        def trigger_metadata_import(file, state_is_generating):
            parameters, metadata_scheme = modules.meta_parser.read_info_from_image(file)
            if parameters is None:
                print('Could not find metadata in the image!')
                parsed_parameters = {}
            else:
                metadata_parser = modules.meta_parser.get_metadata_parser(metadata_scheme)
                parsed_parameters = metadata_parser.to_json(parameters)

            return modules.meta_parser.load_parameter_button_click(parsed_parameters, state_is_generating, inpaint_mode)

        metadata_import_button.click(trigger_metadata_import, inputs=[metadata_input_image, state_is_generating], outputs=load_data_outputs, queue=False, show_progress=True) \
            .then(style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False)

        def result_info(path):
            """Everything on the page that is about the chosen picture: details, what was understood."""
            if not path:
                return ['', *understood_parts(None)]
            return [studio.details_html(studio.saved_settings(path)), *understood_parts(runner.state().understood.get(path))]

        def understood_parts(found):
            shown = found is not None and bool(found.wish or found.note)
            return [gr.update(visible=shown), understanding.understood_html(found, pictures=studio.read_library(OUTPUTS)['internet']), found.text if shown else '', found]

        project_id, to_create = on_create.project_id, gr.Tabs.update(selected='create')

        def current_project(chosen):
            return projects.load(OUTPUTS, chosen) if chosen else None

        def start_run(jobs, labels, title, project, source=None, finish=None, expand=True, sdxl=None, **more):
            """Puts the jobs in the queue. `sdxl` does what the newer models cannot do. Returns the values for run_started and note."""
            for job in jobs:
                job[studio_ctrl_index['base_model']] = sentence_models.model_for(lambda name: job[studio_ctrl_index[name]], sdxl, more.get('seamless'), more.get('action') in studio_run.TOLD)
            copies = [list(job) for job in jobs]  # a task takes its job apart
            tasks = studio_run.make_tasks(worker.AsyncTask, studio_ctrl_index, jobs, labels, OUTPUTS, project if expand else None, **more)
            for task, job in zip(tasks, copies):
                task.again = (job, source, more) if task.change else None
            last_step = finish and (lambda results: finish(tasks, results))
            models = [task.base_model_name for task in tasks]  # changing the model takes a while, so each one does all its pictures in one go
            in_line = sorted(tasks, key=lambda task: models.index(task.base_model_name))
            started = runner.add(Batch(title[:90], in_line, source, studio_run.finish_in_project(OUTPUTS, project, last_step)))
            return str(runner.number), gr.update() if started else studio.note_html('Added to the queue')

        # what every button that makes pictures reads, after the worker's own inputs
        Shared = collections.namedtuple('Shared', 'project follow seamless random_seed sdxl understand internet')
        shared_inputs = [project_id, on_create.follow, seamless, seed_random, last_sdxl, understand_words, use_internet]

        def read_inputs(values):
            """The worker's inputs with a fresh seed, the shared ones, and the rest."""
            args, rest = list(values[:len(ctrls)]), values[len(ctrls):]
            common = Shared(*rest[:len(shared_inputs)])
            args[studio_ctrl_index['image_seed']] = refresh_seed(common.random_seed, args[studio_ctrl_index['image_seed']])
            return args, common, rest[len(shared_inputs):]

        @pages.show_errors
        def generate(*values):
            """New pictures from the words on the left, guided by the example pictures if there are some."""
            args, common, (queue_text, looks, examples) = read_inputs(values)
            index, prompts, images = studio_ctrl_index, studio.parse_prompt_queue(queue_text), [x['image'] for x in examples]
            project, raw = current_project(common.project), args[index['prompt']]
            if project is None and re.search(r'(?<!\w)@\w', ' '.join(prompts or [raw])):
                gr.Warning('@Names only work inside a project. Choose one above your words.')
            action = None if not images else studio.REFERENCE if len(images) == 1 else studio.BLEND
            jobs = studio.build_jobs(args, index, action, None, images[0] if len(images) == 1 else None, images if len(images) > 1 else [], prompts, looks)
            result = start_run(jobs, [studio.job_label(job, index, prompts or [raw], looks) for job in jobs], (prompts[0] if prompts else raw) or 'Without words', project,
                               action=action, follow=common.follow and project is not None, seamless=common.seamless, sdxl=common.sdxl,
                               understand=common.understand, internet=common.internet)
            studio.remember_words(OUTPUTS, prompts or [raw])
            if project is not None:
                projects.change(OUTPUTS, project['id'], lambda p: p.update(settings=studio.settings_from_args(args, index, raw)))
            return *result, args[index['image_seed']], studio.saved_html(studio.read_library(OUTPUTS))

        def use_tool(values, on, action, option, words, path, image=None, files=(), added=()):
            """Works on the chosen result or on the user's own pictures. Nothing of it stays for the next new picture."""
            args, common, _ = read_inputs(values)
            index, found, about, made_with = studio_ctrl_index, None, '', ''
            own = on == studio.OWN
            images, failed = studio.load_images([file.name for file in [*(files or [] if own else []), *(added or [] if studio.takes_more(action, option) else [])]])
            if failed:
                gr.Warning(f'Could not read: {", ".join(failed)}')
            if not own:
                image, settings = studio.load_image(existing_result(path)), studio.saved_settings(path) or {}
                found = runner.state().understood.get(path)
                about = understanding.shows(found, str(settings.get('prompt') or ''))
                made_with = found.text if found and not found.change else about
            elif image is None and action in studio.PAINT_ACTIONS:  # it can also be put right into the paint area
                image = (args[index['inpaint_input_image']] or {}).get('image')
            if image is None and not images:
                raise studio.StudioError('Add your picture first.')
            canvas = args[index['inpaint_input_image']]
            if action in studio.PAINT_ACTIONS and canvas and canvas['mask'] is not None and image is not None and canvas['mask'].shape[:2] == image.shape[:2]:
                args[index['inpaint_input_image']] = {'image': image, 'mask': canvas['mask']}  # the page only has a JPEG copy
            if action == studio.CHANGE:
                words = studio.change_prompt(words, option)
            else:
                words = studio.tool_words(action, words, made_with, args[index['prompt']], own)
            same = found if words == made_with else None  # the new picture shows the same as this one
            args[index['prompt']] = words
            jobs = studio.build_jobs(args, index, action, option, image, images, [], [])
            result = start_run(jobs, [studio.job_label(job, index, [words], []) for job in jobs], ': '.join(filter(None, [action, words])), current_project(common.project),
                               None if own and images else image, action=action, seamless=common.seamless and action != studio.CHANGE, sdxl=common.sdxl,
                               understand=common.understand, internet=common.internet, about=about,
                               keep=action == studio.CHANGE and option in (None, 'Keep the rest the same'),
                               own_words=same.words if same and not same.change else None, reading=same)
            return *result, args[index['image_seed']]

        def existing_result(path):
            if not path:
                raise studio.StudioError('Create an image first.')
            if not os.path.exists(path):
                raise studio.StudioError('That image file no longer exists.')
            return path

        @when_free
        def describe_member(image):
            if image is None:
                raise studio.StudioError('Add a picture first.')
            from extras.interrogate import default_interrogator
            return default_interrogator(image)

        pages.connect_projects(on_projects, on_create, note, workspace, studio_image, tool_on, editor, describe_member)

        result_path = gr.Textbox(visible=False, elem_id='result_path')  # the chosen picture, empty as long as there is none
        understood_state = gr.State(None)
        understood_card_parts = [understood_card, understood_view, understood_text, understood_state]

        run_outputs = [progress_html, progress_window, progress_gallery, gallery, generate_button, stop_button, skip_button, queue_list,
                       *understood_card_parts, results_state, source_state, compare_view, result_details, result_files, result_path, tool_on]

        def watch(token):
            """Shows what the runner does. Many changes in a short time become one, which helps slow connections."""
            seen, preview, shots, reading = None, None, None, None
            while True:
                state = runner.state()
                if not state.active:
                    break
                if state.version != seen:
                    seen, (number, total), (percentage, text) = state.version, state.position, state.progress
                    waiting = runner.html()
                    yield [gr.update(visible=True, value=modules.html.make_progress_html(percentage, (f'{number}/{total} - ' if total > 1 else '') + text)),
                           gr.update(visible=True) if state.preview is preview else gr.update(visible=True, value=state.preview),
                           gr.update() if state.shots == shots else gr.update(visible=bool(state.shots), value=state.shots),
                           gr.update(visible=False), gr.update(value='Add to queue'), gr.update(visible=True), gr.update(visible=True),
                           gr.update(visible=bool(waiting), value=waiting),
                           *([gr.update()] * 4 if state.reading == reading else understood_parts(state.reading))] + [gr.update()] * (len(run_outputs) - 12)
                    preview, shots, reading = state.preview, state.shots, state.reading
                time.sleep(0.05)
            shots = [(x, caption) for x, caption in state.shots if not isinstance(x, str) or os.path.exists(x)]
            paths = [x for x, _ in shots if isinstance(x, str)]
            chosen = paths[0] if paths and not args_manager.args.disable_image_log else ''
            details, *understood = result_info(paths[0] if paths else None)
            if not paths and reading is not None:
                understood = [gr.update()] * 4  # stopped: it can still be corrected and drawn
            # gr.Warning finds no page from inside a generator, so problems take the place of the progress bar until the next run
            yield [gr.update(visible=bool(state.problems), value=studio.problems_html(state.problems)), gr.update(visible=False, value=None), gr.update(visible=False, value=None), gr.update(visible=True, value=shots),
                   gr.update(value='Generate'), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False, value=''),
                   *understood, [] if args_manager.args.disable_image_log else paths, state.sources, gr.update(visible=False), details,
                   gr.update(visible=bool(state.files), value=state.files or None), chosen, studio.CHOSEN if chosen else gr.update()]
            if args_manager.args.disable_image_log:  # only the copies for the page are kept
                for path in filter(os.path.exists, paths):
                    os.remove(path)

        def attach():
            """For a page that was opened, or lost its connection, while images were being made."""
            recent = runner.active or runner.done and time.time() - runner.finished_at < KEEP_RESULTS
            return f'{runner.number}:{time.time()}' if recent else gr.update()

        example_pictures = gr.State([])
        def light(**more):
            """The browser leaves out the pictures the pressed button does not use. A painted phone photo would travel with every click."""
            at = {'pictures': [i for i, x in enumerate(ctrls) if isinstance(x, grh.Image)], 'old': [ctrls.index(input_image_checkbox), ctrls.index(enhance_checkbox)],
                  'paint': studio_ctrl_index['inpaint_input_image'], 'action': -1, 'on': -1, 'own': -1} | more
            return f'(...values) => studio_light(values, {json.dumps(at)})'

        generate_button.click(generate, inputs=ctrls + shared_inputs + [prompt_queue, compare_looks, example_pictures], _js=light(),
                              outputs=[run_started, note, image_seed, saved_view], show_progress=False) \
            .then(None, _js='studio_taken', queue=False)  # without a function, a call to the server could itself be on its way and be dropped
        show_state = dict(fn=lambda model: sentence_models.info_html(model, sentence_engine.state(model) if model in sentence_models.NAMES else ''),
                          inputs=base_model, outputs=engine_info, queue=False, show_progress=False)
        run_started.change(None, _js='studio_run_started', queue=False)
        run_started.change(watch, inputs=run_started, outputs=run_outputs, show_progress=False) \
            .then(**on_projects.refresh) \
            .then(**show_state) \
            .then(fn=update_history_link, outputs=history_link, queue=False) \
            .then(fn=lambda: None, _js='studio_finished')
        queue_command.change(lambda command: runner.change(pages.said(command)), inputs=queue_command, queue=False, show_progress=False)
        shared.gradio_root.load(attach, outputs=run_started, queue=False, show_progress=False)
        reset_button.click(lambda: f'{runner.number}:{time.time()}', outputs=run_started, queue=False, show_progress=False) \
            .success(lambda: None, _js='studio_reconnected', queue=False)

        # Studio: projects and makers
        def load_settings(settings):
            """Like Fooocus' own loader, but the settings panel and the number of images stay as they are."""
            loaded = modules.meta_parser.load_parameter_button_click(settings, False, inpaint_mode.value) if settings else [gr.update()] * len(load_data_outputs)
            return [gr.update()] + ([] if settings.get('image_number') else [gr.update()]) + loaded[1 if settings.get('image_number') else 2:]

        sort_styles = dict(fn=style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False)

        projects_tab.select(**on_projects.refresh)
        shared.gradio_root.load(lambda: on_projects.show(studio.read_library(OUTPUTS)['project']), outputs=on_projects.everything, queue=False, show_progress=False)
        on_projects.resume.click(pages.show_errors(lambda chosen: load_settings(projects.load(OUTPUTS, chosen)['settings']) + [to_create]), inputs=project_id,
                                 outputs=load_data_outputs + [workspace], queue=False, show_progress=False).then(**sort_styles)

        def maker(function):
            """A button that makes pictures from its own form, with the other settings of the Create page."""
            @pages.show_errors
            def wrapped(*values):
                args, common, form = read_inputs(values)
                project = current_project(common.project)
                runs, title, options = function(project, *form)
                plain = {'input_image_checkbox': False, 'overwrite_width': -1, 'overwrite_height': -1}
                own = args[studio_ctrl_index['negative_prompt']]  # what you never want stays, a maker only adds to it
                avoid = lambda changes: {'negative_prompt': ', '.join(filter(None, [own, changes['negative_prompt']]))} if 'negative_prompt' in changes else {}
                jobs = [studio.with_values(args, studio_ctrl_index, plain | changes | avoid(changes)) for _, changes in runs]
                return *start_run(jobs, [label for label, _ in runs], title, project, sdxl=common.sdxl, understand=common.understand, internet=common.internet, **options), to_create
            return wrapped

        def design_runs(project, name, subject, headline, line, extra, count):
            design = makers.design_layers(name, headline, line, extra)
            return [(None, makers.design_run(name, subject, count))], f'{name}: {headline or subject}', \
                {'finish': lambda tasks, results: studio_run.finish_designs(OUTPUTS, name, design, results)}

        def product_runs(project, image, cut, about, scenes, own, shape, size, lower, count):
            if image is None:
                raise studio.StudioError('Add a photo of your product first.')
            picture, mask = makers.place_product(cut if cut is not None else studio.cut_out(image), shape, size, lower)
            return makers.product_runs(picture, mask, shape, about, scenes, own, count), f'Product photos: {about or "your product"}', {'action': studio.BACKGROUND}

        def story_runs(project, headline, text, layout, story_look, follow, again):
            if project is None and re.search(r'(?<!\w)@\w', text or ''):
                raise studio.StudioError('@Names only work inside a project. Choose or create one first.')
            scenes, kept, drawn = studio_run.story_plan(OUTPUTS, project, text, story_look, again)
            runs = [(f'Scene {i}', {'prompt': scene, 'image_number': 1, 'style_selections': studio.look_styles(story_look),
                                    'aspect_ratios_selection': modules.config.add_ratio(studio.SIZE_PRESETS[projects.LAYOUTS[layout]])})
                    for i, scene in ((1 + [x for x, _ in scenes].index(scene), scene) for scene in drawn)]
            finish = functools.partial(studio_run.finish_story, OUTPUTS, project, headline, text, story_look, layout, scenes, kept, drawn)
            return runs, f'Story: {headline or scenes[0][0]}', {'follow': follow, 'follow_project': False, 'before': studio_run.scene_before(scenes, kept, drawn), 'finish': finish}

        def setting_runs(project, text, across, across_values, down, down_values, chosen, sdxl):
            runs, columns, rows = makers.test_runs(text, across, across_values, down, down_values)
            if chosen in sentence_models.NAMES and makers.needs_sdxl(across, down):
                runs = [(label, changes | {'base_model': sdxl}) for label, changes in runs]
            return runs, f'Settings test: {text}', {'finish': functools.partial(studio_run.finish_test, columns, rows), 'keep_models': 'Model' in (across, down)}

        def member_runs(project, member_id, kind, name, about, image, always):
            if not (about or '').strip():
                raise studio.StudioError('Describe how it looks first.')
            member_id = projects.save_member(OUTPUTS, project['id'], member_id or None, kind, name, about, image, always, studio.cut_out)

            def finish(tasks, results):
                entry = projects.member(projects.load(OUTPUTS, project['id']), member_id)
                path = next((path for _, paths in results for path in paths), None)
                if path and entry and not entry['picture']:  # the first one becomes the picture that everything else follows
                    projects.save_member(OUTPUTS, project['id'], member_id, entry['kind'], entry['name'], entry['about'], studio.load_image(path), entry['always'], studio.cut_out)
                return []

            return [(name, {'prompt': f'{about.strip()}, {projects.PORTRAITS[kind]}', 'image_number': 2})], f'Draw {name}', {'finish': finish, 'expand': False}

        form = on_projects
        for button, function, inputs in (
            (on_make.design_go, design_runs, [on_make.template, on_make.subject, on_make.title, on_make.line, on_make.extra, on_make.design_count]),
            (on_make.product_go, product_runs, [on_make.product_image, on_make.product_cut, on_make.product_about, on_make.scenes, on_make.own_scenes,
                                                on_make.product_shape, on_make.product_size, on_make.product_lower, on_make.product_count]),
            (on_make.story_go, story_runs, [on_make.story_title, on_make.story_text, on_make.story_layout, on_make.story_look, on_make.story_follow, on_make.story_again]),
            (on_make.test_go, setting_runs, [on_make.test_prompt, on_make.across, on_make.across_values, on_make.down, on_make.down_values, base_model, last_sdxl]),
            (form.member_draw, member_runs, [form.member_id, form.kind, form.member_name, form.about, form.member_image, form.always])
        ):
            button.click(maker(function), inputs=ctrls + shared_inputs + inputs, outputs=[run_started, note, workspace], show_progress=False, _js=light()) \
                .success(**on_projects.refresh)
        make_tab.select(pages.first_view, inputs=[on_make.cards, on_make.template, on_make.title, on_make.line, on_make.extra], outputs=[on_make.cards, on_make.preview],
                        queue=False, show_progress=False).then(**on_make.check)

        # Studio: the tools on the right
        def source_changed(on, action, path, classic, classic_tab):
            paints = action in studio.PAINT_ACTIONS and (on == studio.OWN or bool(path))
            return gr.update(visible=on == studio.CHOSEN, value=studio.works_on_html(path) if on == studio.CHOSEN else ''), gr.update(visible=on == studio.OWN), \
                gr.update(visible=paints or classic and classic_tab == 'inpaint')

        def action_changed(on, action, option, model):
            choices, words = studio.option_choices(action), studio.tool_field(action, on == studio.OWN)
            option = option if option in choices else next(iter(choices), None)
            label, example = words or ('', '')
            return gr.update(choices=choices, value=option, visible=len(choices) > 0), studio.action_hint(action, model, option), \
                gr.update(visible=words is not None, label=label, placeholder=example), gr.update(visible=action == studio.CHANGE), studio.TOOL_BUTTONS[action], \
                gr.update(visible=studio.takes_more(action, option))

        def load_paint_area(action, on, path, image):
            if action not in studio.PAINT_ACTIONS:
                return gr.update()
            return studio.load_image(path) if on == studio.CHOSEN and path and os.path.exists(path) else image if on == studio.OWN else None

        source_events = [x.change(action_changed, inputs=[tool_on, image_action, image_option, base_model],
                                  outputs=[image_option, image_hint, change_text, change_ideas, tool_go, add_files], queue=False, show_progress=False) for x in (image_action, tool_on)]
        source_events.append(result_path.change(lambda: None, queue=False, show_progress=False))
        source_events.append(studio_image.change(None, _js=f'(image, files, path) => !image && !files?.length && path ? {studio.CHOSEN!r} : {studio.OWN!r}',  # the picture need not travel
                                                 inputs=[studio_image, batch_files, result_path], outputs=tool_on, queue=False, show_progress=False))
        show_source = dict(fn=source_changed, inputs=[tool_on, image_action, result_path, input_image_checkbox, current_tab], outputs=[works_on, own_picture, paint_area],
                           queue=False, show_progress=False)
        for event in source_events:
            # Gradio ignores painting on an image that was loaded while the canvas was hidden, so the script waits
            event.then(**show_source).then(load_paint_area, inputs=[image_action, tool_on, result_path, studio_image], outputs=inpaint_input_image,
                                           queue=False, show_progress=False, _js='wait_for_paint_area')
        for x in (input_image_checkbox, current_tab):
            x.change(**show_source)

        def use_sketch(drawing):
            if drawing is None:
                raise gr.Error('Draw something first.')
            return drawing, studio.OWN, studio.REFERENCE, gr.update(choices=studio.option_choices(studio.REFERENCE), value='Outlines')

        # a picture that is put in again does not count as a change of its field, so these also say what to work on
        sketch_button.click(use_sketch, inputs=sketch, outputs=[studio_image, tool_on, image_action, image_option], queue=False, show_progress=False)

        tool_inputs = [tool_on, image_action, image_option, change_text, result_path, studio_image, batch_files, add_files]
        tool_outputs = [run_started, note, image_seed]

        @pages.show_errors
        def tool_clicked(*values):
            on, action, *form = values[-len(tool_inputs):]
            return *use_tool(values, on, action, *form), studio.FIX if action in studio.PAINT_ACTIONS else gr.update()  # closes the paint area, so the result can be seen

        first = len(ctrls + shared_inputs)
        tool_go.click(tool_clicked, inputs=ctrls + shared_inputs + tool_inputs, outputs=tool_outputs + [image_action], show_progress=False,
                      _js=light(on=first, action=first + 1, own=first + tool_inputs.index(studio_image)))
        image_action.change(None, _js='studio_group_of', inputs=image_action, queue=False)

        @pages.show_errors
        def change_result(*values):
            return *use_tool(values, studio.CHOSEN, studio.CHANGE, None, values[-1], values[-2]), ''

        for event in (quick_button.click, quick_text.submit):
            event(change_result, inputs=ctrls + shared_inputs + [result_path, quick_text], outputs=tool_outputs + [quick_text], show_progress=False, _js=light())

        @pages.show_errors
        def draw_this(*values):
            """The corrected text, exactly as it is. A change is made again from the picture it started with, with the same paint and options."""
            args, common, (text, found) = read_inputs(values)
            text, seed = (text or '').strip(), args[studio_ctrl_index['image_seed']]
            if not text:
                raise studio.StudioError('Write what the picture should show first.')
            understanding.draw_exactly(text)
            image, more = None, {'seamless': common.seamless}
            if found and found.change:
                if found.again is None:
                    raise studio.StudioError('The picture before this change is not here any more. Use "Change it" on a picture instead.')
                args, image, more = found.again
                before = args[studio_ctrl_index['prompt']]
                text = sentence_models.sentences(text, understanding.KEEP if before.endswith(understanding.KEEP) else '')
                args = [text if isinstance(x, str) and x and x == before else x for x in args]  # painting with SDXL has the words in two places
            args[studio_ctrl_index['prompt']], args[studio_ctrl_index['image_seed']] = text, seed
            result = start_run([args], [None], text, current_project(common.project), image, sdxl=common.sdxl,
                               **more | dict(understand=True, internet=common.internet, cast=found.cast if found else None))
            return *result, seed

        draw_this_button.click(draw_this, inputs=ctrls + shared_inputs + [understood_text, understood_state], outputs=tool_outputs, show_progress=False, _js=light())

        # Studio: looks, shapes and prompt tools
        look.input(studio.look_styles, inputs=look, outputs=style_selections, queue=False, show_progress=False) \
            .then(style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False)
        style_selections.change(studio.look_name, inputs=style_selections, outputs=look, queue=False, show_progress=False)
        size_preset.input(lambda name: modules.config.add_ratio(studio.SIZE_PRESETS[name]), inputs=size_preset,
                          outputs=aspect_ratios_selection, queue=False, show_progress=False)
        aspect_ratios_selection.change(studio.size_name, inputs=aspect_ratios_selection, outputs=size_preset, queue=False, show_progress=False)
        for group in builder_groups:
            group.input(studio.build_prompt, inputs=[prompt] + builder_groups, outputs=prompt, queue=False, show_progress=False)
        avoid_group.input(studio.build_negative_prompt, inputs=[negative_prompt, avoid_group], outputs=negative_prompt, queue=False, show_progress=False)

        made_up = gr.State('')

        def surprise_clicked(words, last):
            words, last = studio.surprise(words, last)
            return words, last, studio.look_styles(random.choice(list(studio.LOOKS)))

        surprise_button.click(surprise_clicked, inputs=[prompt, made_up], outputs=[prompt, made_up, style_selections], queue=False, show_progress=False) \
            .success(None, _js='studio_generate', queue=False)

        show_errors = pages.show_errors

        def save_prompt_clicked(text):
            studio.save_prompt(OUTPUTS, text)
            return studio.saved_html(studio.read_library(OUTPUTS)), gr.Tabs.update(selected='saved'), studio.note_html('Saved, it is in the list below')

        def delete_words(command):
            studio.delete_prompt(OUTPUTS, pages.said(command))
            return studio.saved_html(studio.read_library(OUTPUTS))

        def load_words():
            library = studio.read_library(OUTPUTS)
            return studio.saved_html(library), library['understand'], library['internet']

        shared.gradio_root.load(load_words, outputs=[saved_view, understand_words, use_internet], queue=False, show_progress=False)
        save_prompt_button.click(show_errors(save_prompt_clicked), inputs=prompt, outputs=[saved_view, word_tabs, note], queue=False, show_progress=False) \
            .success(None, _js='() => { studio_fold(false); }', queue=False)
        words_delete.change(show_errors(delete_words), inputs=words_delete, outputs=saved_view, queue=False, show_progress=False)
        for switch, key in ((understand_words, 'understand'), (use_internet, 'internet')):
            switch.input(lambda on, key=key: studio.change_library(OUTPUTS, lambda library: library.update({key: bool(on)})) and None, inputs=switch, queue=False, show_progress=False)

        # Improve writes the full description into the field. It can take a while, so the page says what happens
        words_before, words_clicked, words_after = gr.State(''), gr.State(''), gr.State('')

        def improve(text, before, after, model, web, progress=gr.Progress()):
            text = (text or '').strip()
            if not text:
                raise studio.StudioError('Write a few words first.')
            say = lambda percentage, news: progress(percentage / 100, desc=news)
            if model in sentence_models.NAMES:
                say(1, 'Starting ...')
                sentence_engine.prepare(model, say)  # can take minutes, and pictures must not wait for it
            own = before if before and text == after else text  # pressed again: another version of the own words, and Undo goes back to them
            found = improve_now(own, model, web, say)
            return own, text, found.text, understanding.understood_html(found, pictures=web) if found.facts or found.note else ''

        def improved(now, clicked, after):
            if (now or '').strip() != clicked:
                return gr.update(), gr.update(), studio.note_html('You changed your words in the meantime, so they stay as they are')
            return after, gr.update(visible=True), gr.update()

        def improve_with(text, model, web, say):
            seed = random.randrange(2 ** 31)  # every press writes something new
            if model not in sentence_models.NAMES:
                sentence_engine.stop()
                return understanding.as_written(studio.improve_prompt(text, seed))
            write = lambda system, words, length: sentence_engine.write(model, system, words, length, preparing=say, seed=seed, temperature=0.6)
            return understanding.understand(text, write, internet.look_up_all if web else None, say=lambda news: say(50, news), new=True)

        improve_now = when_free(improve_with, second_engine=True)
        improve_button.click(show_errors(improve), inputs=[prompt, words_before, words_after, base_model, use_internet], outputs=[words_before, words_clicked, words_after, words_status]) \
            .success(improved, inputs=[prompt, words_clicked, words_after], outputs=[prompt, undo_words_button, note], queue=False, show_progress=False)
        undo_words_button.click(lambda text: (text, gr.update(visible=False), ''), inputs=words_before, outputs=[prompt, undo_words_button, words_status], queue=False, show_progress=False)

        # example pictures and ideas from the internet
        found_pictures = gr.State([])

        def needs_internet(on):
            if not on:
                raise studio.StudioError('Turn on "Use the internet" first.')

        def find_examples(text, on, examples):
            needs_internet(on)
            text = (text or '').strip()
            if not text:
                raise studio.StudioError('Write what to look for, or paste a link.')
            if not internet.is_link(text):
                found = internet.find_pictures(text)
                return studio.found_html(found), found, examples, studio.examples_html(examples), text
            opened = internet.open_link(text)
            if opened['picture'] is not None:
                examples = studio.add_example(examples, opened['picture'], opened['title'] or 'Picture from your link', opened['url'])
            return studio.page_html(opened['title'], opened['about']), [], examples, studio.examples_html(examples), ''

        def add_found(command, found, on, examples):
            needs_internet(on)
            link = pages.said(command)
            known = next((x for x in found if x['url'] == link), {})
            examples = studio.add_example(examples, internet.get_picture(link), known.get('title') or 'From the internet', ', '.join(filter(None, [known.get('by'), known.get('licence')])))
            return examples, studio.examples_html(examples), studio.note_html('Added as an example')

        def add_uploaded(files, examples):
            images, failed = studio.load_images([file.name for file in files or []])
            if failed:
                gr.Warning(f'Could not read: {", ".join(failed)}')
            for image in images:
                examples = studio.add_example(examples, image)
            return examples, studio.examples_html(examples)

        def remove_example(command, examples):
            gone = pages.said(command)
            examples = [x for i, x in enumerate(examples) if str(i) != gone]
            return examples, studio.examples_html(examples)

        def get_ideas(topic, on, model, progress=gr.Progress()):
            needs_internet(on)
            progress(0.1, desc='Looking what is popular ...')
            topic = ' '.join((topic or '').split())
            notes, write = internet.popular(topic), None
            if model in sentence_models.NAMES and sentence_engine.ready(model) and not runner.active:
                progress(0.4, desc='Thinking of pictures ...')
                write = when_free(lambda system, text, length: sentence_engine.write(model, system, text, length, temperature=0.8, seed=random.randrange(2 ** 31)), second_engine=True)
            try:
                return studio.ideas_html(understanding.new_ideas(topic, notes, write))
            except (sentence_engine.EngineError, gr.Error):  # pictures are being made: the notes alone are ideas too
                return studio.ideas_html(understanding.new_ideas(topic, notes))

        example_parts = [example_pictures, example_view]
        for event in (example_button.click, example_words.submit):
            event(show_errors(find_examples), inputs=[example_words, use_internet, example_pictures], outputs=[found_view, found_pictures, *example_parts, example_words])
        example_link.change(show_errors(add_found), inputs=[example_link, found_pictures, use_internet, example_pictures], outputs=[*example_parts, note])
        example_upload.upload(show_errors(add_uploaded), inputs=[example_upload, example_pictures], outputs=example_parts)
        example_remove.change(remove_example, inputs=[example_remove, example_pictures], outputs=example_parts, queue=False, show_progress=False)
        for event in (idea_button.click, idea_topic.submit):
            event(show_errors(get_ideas), inputs=[idea_topic, use_internet, base_model], outputs=idea_view)

        def translate_clicked(text, chosen, progress=gr.Progress()):
            english = translate.to_english(text, chosen, progress)
            studio.change_library(OUTPUTS, lambda library: library.update(language=chosen))
            return english

        translate_button.click(show_errors(translate_clicked), inputs=[foreign, language], outputs=prompt)
        shared.gradio_root.load(lambda: studio.read_library(OUTPUTS)['language'] or None, outputs=language, queue=False, show_progress=False)
        show_mix = dict(fn=studio.mix_html, inputs=prompt, outputs=mix_view, queue=False, show_progress=False)
        prompt.blur(**show_mix)
        for event in (choices_button.click, choices.submit):
            event(show_errors(lambda text, words: (studio.add_choices(text, words), '')), inputs=[prompt, choices], outputs=[prompt, choices], queue=False, show_progress=False).success(**show_mix)

        # Studio: models
        def model_picked(card):
            if card.startswith(studio.OWN_MODEL):
                return gr.update(), card.removeprefix(studio.OWN_MODEL)
            file = studio.card_model(card)  # chosen here too: the preset does nothing when it is the one from before
            return studio.MODEL_CARDS[card][0], file if file in modules.config.model_filenames else gr.update()

        def model_changed(model, performance, action, option, last):
            is_sdxl = model not in sentence_models.NAMES
            return (studio.drawn_by_html(model), sentence_models.SDXL if is_sdxl else model, model if is_sdxl else last, studio.model_card(model, performance) if is_sdxl else gr.update(),
                    gr.update(visible=not is_sdxl), studio.action_hint(action, model, option), *[gr.update(visible=is_sdxl)] * 3)

        def earlier_choices():
            missing = [x['link'] for x in studio.read_library(OUTPUTS)['models'] if x['file'] not in modules.config.model_filenames + modules.config.lora_filenames]
            return gr.update(choices=missing, value=None, visible=bool(missing))

        def add_model(link, key, progress=gr.Progress(), *loras):  # Gradio puts the progress at its position in this list
            found = model_links.look_up(link, key)
            name = model_links.install(found, modules.config.paths_checkpoints[0], modules.config.paths_loras[0], progress)
            modules.config.update_files()
            entry = {'link': found['link'], 'file': name, 'kind': found['kind']}
            studio.change_library(OUTPUTS, lambda library: library.update(models=[entry] + [x for x in library['models'] if x['file'] != name]))
            slots, status = [gr.update(choices=['None'] + modules.config.lora_filenames) for _ in loras], f'{name} is ready and chosen'
            if found['kind'] == model_links.LORA and name not in loras:
                free = next((i for i, x in enumerate(loras) if x == 'None'), None)
                if free is None:
                    status = f'{name} is ready. All LoRA places are taken, choose it under Settings, Models'
                else:
                    slots[free] = gr.update(choices=['None'] + modules.config.lora_filenames, value=name)
                    status += f' as LoRA {free + 1}, under Settings, Models'
            chosen = {'value': name} if found['kind'] == model_links.CHECKPOINT else {}
            return [gr.update(choices=[*sentence_models.NAMES, *modules.config.model_filenames], **chosen), gr.update(choices=['None'] + modules.config.model_filenames),
                    gr.update(choices=studio.model_choices()), earlier_choices(), f'<p class="quiet_text">{html.escape(status)}</p>', ''] + slots

        lora_models = lora_ctrls[1::3]
        if args_manager.args.disable_preset_selection:
            model_card.input(lambda card: model_picked(card)[1], inputs=model_card, outputs=base_model, queue=False, show_progress=False)
        else:
            model_card.input(model_picked, inputs=model_card, outputs=[preset_selection, base_model], queue=False, show_progress=False)
        performance_selection.change(lambda model, performance: gr.update() if model in sentence_models.NAMES else studio.model_card(model, performance),
                                     inputs=[base_model, performance_selection], outputs=model_card, queue=False, show_progress=False)
        model_choice.input(lambda name, last: last if name == sentence_models.SDXL else name, inputs=[model_choice, last_sdxl], outputs=base_model, queue=False, show_progress=False)
        option_event = image_option.change(lambda action, model, option: (studio.action_hint(action, model, option), gr.update(visible=studio.takes_more(action, option))),
                                           inputs=[image_action, base_model, image_option], outputs=[image_hint, add_files], queue=False, show_progress=False)
        for event in (source_events[0], option_event):  # the field for more pictures opens behind the fixed button
            event.then(None, _js="() => { document.getElementById('add_files')?.scrollIntoView({block: 'nearest'}); }", queue=False)  # braces: newer browsers return something here
        base_model.change(model_changed, inputs=[base_model, performance_selection, image_action, image_option, last_sdxl],
                          outputs=[drawn_by, model_choice, last_sdxl, model_card, engine_info, image_hint, sdxl_section, performance_selection, enhance_checkbox], queue=False, show_progress=False) \
            .then(**show_state)
        shared.gradio_root.load(**show_state)
        model_link_button.click(show_errors(add_model), inputs=[model_link, model_key] + lora_models,
                                outputs=[base_model, refiner_model, model_card, earlier_models, model_status, model_link] + lora_models)
        earlier_models.input(lambda link: link, inputs=earlier_models, outputs=model_link, queue=False, show_progress=False)
        shared.gradio_root.load(earlier_choices, outputs=earlier_models, queue=False, show_progress=False)

        # Studio: own looks
        def look_picked(command):
            name = pages.said(command)
            return load_settings(studio.own_look(OUTPUTS, name)['settings']) + [name, studio.own_looks_html(OUTPUTS, name), gr.update(visible=True)]

        def delete_look(name):
            studio.delete_look(OUTPUTS, name)
            return '', studio.own_looks_html(OUTPUTS), gr.update(visible=False), studio.note_html('Look deleted')

        look_pick.change(show_errors(look_picked), inputs=look_pick, outputs=load_data_outputs + [look_chosen, own_looks, look_tools], queue=False, show_progress=False).then(**sort_styles)
        delete_look_button.click(show_errors(delete_look), inputs=look_chosen, outputs=[look_chosen, own_looks, look_tools, note], queue=False, show_progress=False)
        shared.gradio_root.load(lambda: studio.own_looks_html(OUTPUTS), outputs=own_looks, queue=False, show_progress=False)

        # Studio: results
        def image_selected(results, evt: gr.SelectData):
            path = results[evt.index] if evt.index < len(results) else ''
            return path, *result_info(path)

        def show_comparison(path, source):
            if existing_result(path) not in source:
                raise studio.StudioError('There is no "before" picture. Change a picture first.')
            return gr.update(visible=True, value=studio.compare_html(source[path], path))

        def show_repeated(path):
            with Image.open(existing_result(path)) as image:
                return gr.update(visible=True, value=studio.image_html(layers.tiled(image.convert('RGB'), 3)))

        def save_look(path, name):
            studio.save_look(OUTPUTS, name, existing_result(path))
            return studio.own_looks_html(OUTPUTS), '', gr.update(visible=False), studio.note_html('Look saved, it is next to the built-in ones')

        def add_to_project(path, chosen):
            existing_result(path)
            if not chosen:
                raise studio.StudioError('Choose a project first, above your words.')
            projects.add_pictures(OUTPUTS, chosen, [path])
            return studio.note_html('Added to the project')

        def follow_result(path, chosen):
            add_to_project(path, chosen)
            return on_projects.continue_from(chosen, path)

        def tool_images(on, path, image, files):
            """The pictures the tools on the right work on."""
            if on == studio.CHOSEN:
                return [studio.load_image(existing_result(path))]
            images, failed = studio.load_images([file.name for file in files or []])
            if failed:
                gr.Warning(f'Could not read: {", ".join(failed)}')
            images = images or ([image] if image is not None else [])
            if not images:
                raise studio.StudioError('Add your picture first.')
            return images

        @show_errors
        def cut_out_clicked(chosen, *source):
            images = tool_images(*source)
            return start_run([], [], 'Remove background', current_project(chosen), images[0] if len(images) == 1 else None,
                             lambda tasks, results: [(studio.save_cut_out(x), 'Without background') for x in images[:studio.MAX_JOBS]])

        @show_errors
        def use_as_example(examples, *source):
            for image in tool_images(*source):
                examples = studio.add_example(examples, image)
            return examples, studio.examples_html(examples), studio.note_html('Added as an example on the left')

        gallery.select(image_selected, inputs=results_state, outputs=[result_path, result_details, *understood_card_parts], queue=False, show_progress=False)
        tool_source = [tool_on, result_path, studio_image, batch_files]
        cut_out_button.click(cut_out_clicked, inputs=[project_id] + tool_source, outputs=[run_started, note], show_progress=False)
        use_example_button.click(use_as_example, inputs=[example_pictures] + tool_source, outputs=[*example_parts, note], queue=False, show_progress=False)
        to_view = "() => { setTimeout(() => document.querySelector('#compare_view .compare, #compare_view .preview')?.scrollIntoView({block: 'center'}), 100); studio_show('picture'); }"
        result_compare_button.click(show_errors(show_comparison), inputs=[result_path, source_state], outputs=compare_view, queue=False, show_progress=False) \
            .success(lambda: None, _js=to_view, queue=False, show_progress=False)
        result_tiled_button.click(show_errors(show_repeated), inputs=result_path, outputs=compare_view, queue=False, show_progress=False) \
            .success(lambda: None, _js=to_view, queue=False, show_progress=False)
        result_look_button.click(lambda: gr.update(visible=True), outputs=look_form, queue=False, show_progress=False) \
            .then(lambda: None, _js="() => { setTimeout(() => document.querySelector('#look_name textarea, #look_name input').focus(), 100); }", queue=False)
        for event in (look_save_button.click, look_name.submit):
            event(show_errors(save_look), inputs=[result_path, look_name], outputs=[own_looks, look_name, look_form, note], queue=False, show_progress=False)
        result_project_button.click(show_errors(add_to_project), inputs=[result_path, project_id], outputs=note, queue=False, show_progress=False) \
            .success(**on_projects.refresh)
        result_follow_button.click(show_errors(follow_result), inputs=[result_path, project_id],
                                   outputs=on_projects.refresh['outputs'] + [on_create.follow, workspace, note], queue=False, show_progress=False)

        def favourite(path):
            added = studio.toggle_favourite(OUTPUTS, path)
            return studio.note_html('Added to favourites' if added else 'Removed from favourites')

        result_favourite_button.click(show_errors(lambda path: favourite(existing_result(path))), inputs=result_path, outputs=note, queue=False, show_progress=False)

        # Studio: photo editor
        pages.connect_editor(editor, note)
        editor.input.click(lambda source, *values: (editor.finished_image(source, *values), studio.OWN, to_create), inputs=[editor.source] + editor.inputs,
                           outputs=[studio_image, tool_on, workspace], queue=False, show_progress=False)
        opened_editor = [editor.image, editor.is_design] + editor.inputs + [workspace]

        def to_editor(path, was_design):
            return pages.open_in_editor(editor, path, was_design) + [gr.Tabs.update(selected='editor')]

        result_editor_button.click(show_errors(lambda path, was_design: to_editor(existing_result(path), was_design)),
                                   inputs=[result_path, editor.is_design], outputs=opened_editor, queue=False, show_progress=False)

        # Studio: history
        history_paths = gr.State([])
        history_page_state = gr.State(0)
        history_shown = gr.Textbox(visible=False)  # filters of the visible page, see editor.shown
        history_selected = gr.State(None)
        history_trashed = gr.State([])

        def album_pictures(album):
            """Paths inside the outputs folder, or None for all pictures."""
            if album.startswith(studio.PROJECT_ALBUM):
                project = projects.by_name(OUTPUTS, album.removeprefix(studio.PROJECT_ALBUM))
                return project['pictures'] if project else []
            return None if album == studio.ALL_PICTURES else studio.read_library(OUTPUTS)['albums'].get(album, [])

        def album_choices(chosen):
            albums = list(studio.read_library(OUTPUTS)['albums'])
            names = [studio.ALL_PICTURES] + albums + [studio.PROJECT_ALBUM + x['name'] for x in projects.all_projects(OUTPUTS)]
            return gr.update(choices=names, value=chosen if chosen in names else studio.ALL_PICTURES), gr.update(choices=albums)

        def load_history(page, query, album, favourites_only):
            paths, thumbnails, page, last = studio.history_page(OUTPUTS, page, query, favourites_only, album_pictures(album or studio.ALL_PICTURES))
            numbers, favourites = studio.frame_numbers(OUTPUTS), set(studio.find_outputs(OUTPUTS, '', True))
            captions = [f'{numbers[path]:03d}' + (' · favourite' if path in favourites else '') for path in paths]
            title, text = ('Nothing matches', 'Try other words, another album, or turn off Favourites only') if query or favourites_only or album != studio.ALL_PICTURES \
                else ('No images yet', 'Every picture you make is kept here, with the words and settings it was made with')
            return gr.update(value=list(zip(thumbnails, captions)), visible=bool(paths)), paths, page, f'Page {page + 1} of {last}' if paths else title, \
                repr((query, album, favourites_only)), '', gr.update(visible=not paths, value=f'<div class="empty tall"><h2>{title}</h2><p>{text}</p></div>')

        def reload_outdated(shown, *filters):
            # a slow answer can arrive after a newer one and replace it
            return load_history(0, *filters) if shown != repr(filters) else [gr.update()] * len(history_outputs)

        def existing(path):
            if not path or not os.path.exists(path):
                raise gr.Error('Choose an image first.')
            return path

        def history_clicked(paths, evt: gr.SelectData):
            path = existing(paths[evt.index] if evt.index < len(paths) else None)
            return path, studio.picture_html(path, f'{studio.frame_numbers(OUTPUTS)[path]:03d}'), studio.describe_settings(studio.saved_settings(path)), \
                gr.update(visible=True), studio.read_library(OUTPUTS)['notes'].get(studio._relative(OUTPUTS, path), '')

        def history_reuse(path, mode):
            settings = studio.saved_settings(path) if path else None
            if not settings:
                raise gr.Error('This image has no saved settings.')
            return modules.meta_parser.load_parameter_button_click(settings, False, mode) + [to_create]

        def history_delete(paths):
            trashed = [studio.trash_output(OUTPUTS, existing(path)) for path in paths]
            return trashed, None, studio.HISTORY_EMPTY, gr.update(visible=False), gr.update(visible=True), \
                studio.note_html('Moved to the folder studio/trash in your outputs')

        def history_undo(trashed):
            for path in filter(os.path.exists, trashed):
                studio.restore_output(OUTPUTS, path)
            return [], gr.update(visible=False)

        def marked(paths, marks):
            """The pictures that were clicked in "Select"."""
            chosen = [paths[int(x)] for x in (marks or '').split(',') if x.isdigit() and int(x) < len(paths)]
            if not chosen:
                raise studio.StudioError('Click the pictures you want first.')
            return [existing(path) for path in chosen]

        def album_add(paths, marks, name):
            count = studio.add_to_album(OUTPUTS, name, marked(paths, marks))
            return studio.note_html(f'{" ".join(name.split())} now holds {count} {"picture" if count == 1 else "pictures"}')

        def album_take_out(paths, marks, album):
            if album.startswith(studio.PROJECT_ALBUM):
                raise studio.StudioError('Take pictures out of a project on the Projects page.')
            studio.remove_from_album(OUTPUTS, album, marked(paths, marks))
            return studio.note_html(f'Taken out of {album}')

        def favourite_marked(paths, marks):
            known = {studio._relative(OUTPUTS, path): path for path in marked(paths, marks)}
            new = [path for relative, path in known.items() if relative not in studio.read_library(OUTPUTS)['favourites']]
            for path in new or known.values():  # all of them are favourites already: take them off the list
                studio.toggle_favourite(OUTPUTS, path)
            return studio.note_html('Added to favourites' if new else 'Removed from favourites')

        quiet = dict(queue=False, show_progress=False)
        history_filter = [history_search, history_album, history_favourites]
        history_outputs = [history_gallery, history_paths, history_page_state, history_position, history_shown, history_marked, history_nothing]
        refresh_albums = dict(fn=album_choices, inputs=history_album, outputs=[history_album, album_name], **quiet)
        same_page = dict(fn=load_history, inputs=[history_page_state] + history_filter, outputs=history_outputs, **quiet)
        first_page = dict(fn=lambda *x: load_history(0, *x), inputs=history_filter, outputs=history_outputs, **quiet)
        history_events = [history_tab.select(**refresh_albums).then(**first_page)] + [x.change(**first_page) for x in history_filter]
        history_album.change(lambda album: gr.update(visible=album != studio.ALL_PICTURES and not album.startswith(studio.PROJECT_ALBUM)), inputs=history_album, outputs=album_remove_button, **quiet)
        for button, step in ((history_newer_button, -1), (history_older_button, 1)):
            history_events.append(button.click(lambda page, *x, step=step: load_history(page + step, *x), inputs=[history_page_state] + history_filter,
                                               outputs=history_outputs, **quiet))
        for event in history_events:
            event.then(reload_outdated, inputs=[history_shown] + history_filter, outputs=history_outputs, **quiet)
        history_gallery.select(history_clicked, inputs=history_paths, outputs=[history_selected, history_picture, history_details, history_tools, history_note], **quiet) \
            .success(lambda: None, _js="() => { if (window.innerWidth < 900) document.getElementById('history_side').scrollIntoView(); }", **quiet)
        history_note.blur(show_errors(lambda path, text: studio.save_note(OUTPUTS, existing(path), text)), inputs=[history_selected, history_note], **quiet)
        history_reuse_button.click(history_reuse, inputs=[history_selected, inpaint_mode], outputs=load_data_outputs + [workspace], **quiet).then(**sort_styles)
        result_reuse_button.click(show_errors(lambda path, mode: history_reuse(existing_result(path), mode)), inputs=[result_path, inpaint_mode], outputs=load_data_outputs + [workspace], **quiet) \
            .then(**sort_styles).then(None, _js="() => studio_show('words')", **quiet)
        history_input_button.click(lambda path: (studio.load_image(existing(path)), studio.OWN, to_create), inputs=history_selected, outputs=[studio_image, tool_on, workspace], **quiet)
        history_change_button.click(lambda path: (studio.load_image(existing(path)), studio.OWN, studio.CHANGE, None, to_create), inputs=history_selected,
                                    outputs=[studio_image, tool_on, image_action, batch_files, workspace], **quiet).success(lambda: None, _js='studio_ask_change', **quiet)
        history_editor_button.click(lambda path, was_design: to_editor(existing(path), was_design), inputs=[history_selected, editor.is_design], outputs=opened_editor, **quiet)
        history_favourite_button.click(show_errors(lambda path: favourite(existing(path))), inputs=history_selected, outputs=note, **quiet).then(**same_page)
        after_delete = [history_trashed, history_selected, history_picture, history_tools, history_undo_button, note]
        history_delete_button.click(show_errors(lambda path: history_delete([path])), inputs=history_selected, outputs=after_delete, **quiet).then(**same_page)
        history_undo_button.click(history_undo, inputs=history_trashed, outputs=[history_trashed, history_undo_button], **quiet).then(**same_page)
        for button, make in ((history_zip_button, studio.zip_images), (history_sheet_button, lambda paths: studio.contact_sheet(OUTPUTS, paths))):
            button.click(show_errors(lambda query, album, favourites_only, make=make: gr.update(visible=True, value=make(
                studio.find_outputs(OUTPUTS, query, favourites_only, album_pictures(album))))), inputs=history_filter, outputs=history_file)
        chosen_pictures = [history_paths, history_marked]
        album_add_button.click(show_errors(album_add), inputs=chosen_pictures + [album_name], outputs=note, **quiet).success(**refresh_albums).then(**same_page)
        album_remove_button.click(show_errors(album_take_out), inputs=chosen_pictures + [history_album], outputs=note, **quiet).success(**refresh_albums).then(**same_page)
        marked_zip_button.click(show_errors(lambda paths, marks: gr.update(visible=True, value=studio.zip_images(marked(paths, marks)))), inputs=chosen_pictures, outputs=history_file)
        marked_favourite_button.click(show_errors(favourite_marked), inputs=chosen_pictures, outputs=note, **quiet).success(**same_page)
        marked_delete_button.click(show_errors(lambda paths, marks: history_delete(marked(paths, marks))), inputs=chosen_pictures, outputs=after_delete, **quiet).success(**same_page)

        for notification_file in ['notification.ogg', 'notification.mp3']:
            if os.path.exists(notification_file):
                gr.Audio(interactive=False, value=notification_file, elem_id='audio_notification', visible=False)
                break

        @when_free
        def trigger_describe(modes, img, apply_styles):
            describe_prompts = []
            styles = set()

            if flags.describe_type_photo in modes:
                from extras.interrogate import default_interrogator as default_interrogator_photo
                describe_prompts.append(default_interrogator_photo(img))
                styles.update(["Fooocus V2", "Fooocus Enhance", "Fooocus Sharp"])

            if flags.describe_type_anime in modes:
                from extras.wd14tagger import default_interrogator as default_interrogator_anime
                describe_prompts.append(default_interrogator_anime(img))
                styles.update(["Fooocus V2", "Fooocus Masterpiece"])

            if len(styles) == 0 or not apply_styles:
                styles = gr.update()
            else:
                styles = list(styles)

            if len(describe_prompts) == 0:
                describe_prompt = gr.update()
            else:
                describe_prompt = ', '.join(describe_prompts)

            return describe_prompt, styles

        @show_errors
        def describe_quick(modes, apply_styles, *source):
            return trigger_describe(modes, tool_images(*source)[0], apply_styles)

        describe_quick_button.click(describe_quick, inputs=[describe_methods, describe_apply_styles] + tool_source,
                                    outputs=[prompt, style_selections], show_progress=True, queue=True) \
            .then(fn=style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False) \
            .then(lambda: None, _js='()=>{refresh_style_localization();}')

        describe_btn.click(trigger_describe, inputs=[describe_methods, describe_input_image, describe_apply_styles],
                           outputs=[prompt, style_selections], show_progress=True, queue=True) \
            .then(fn=style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False) \
            .then(lambda: None, _js='()=>{refresh_style_localization();}')

        if args_manager.args.enable_auto_describe_image:
            def trigger_auto_describe(mode, img, prompt, apply_styles):
                # keep prompt if not empty
                if prompt == '':
                    return trigger_describe(mode, img, apply_styles)
                return gr.update(), gr.update()

            uov_input_image.upload(trigger_auto_describe, inputs=[describe_methods, uov_input_image, prompt, describe_apply_styles],
                                   outputs=[prompt, style_selections], show_progress=True, queue=True) \
                .then(fn=style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False) \
                .then(lambda: None, _js='()=>{refresh_style_localization();}')

            enhance_input_image.upload(lambda: gr.update(value=True), outputs=enhance_checkbox, queue=False, show_progress=False) \
                .then(trigger_auto_describe, inputs=[describe_methods, enhance_input_image, prompt, describe_apply_styles],
                      outputs=[prompt, style_selections], show_progress=True, queue=True) \
                .then(fn=style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False) \
                .then(lambda: None, _js='()=>{refresh_style_localization();}')

def dump_default_english_config():
    from modules.localization import dump_english_config
    dump_english_config(grh.all_components)


# dump_default_english_config()

shared.gradio_root.launch(
    inbrowser=args_manager.args.in_browser,
    server_name=args_manager.args.listen,
    server_port=args_manager.args.port,
    share=args_manager.args.share,
    auth=check_auth if (args_manager.args.share or args_manager.args.listen) and auth_enabled else None,
    allowed_paths=[OUTPUTS],
    blocked_paths=[constants.AUTH_FILENAME],
    app_kwargs={'middleware': [Middleware(CompressText, minimum_size=1000, compresslevel=5)]}
)
