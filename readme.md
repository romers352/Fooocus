# Fooocus, Studio version

Make and change pictures with your own words, in any language. Runs for free on Google Colab, on a computer or a phone.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/romers352/Fooocus/blob/main/fooocus_colab.ipynb)

![The Create page: words on the left, the picture in the middle, tools on the right](docs/images/create.jpg)

This is an independent, modified version of [Fooocus by lllyasviel](https://github.com/lllyasviel/Fooocus). It is not the official project, so please don't report problems of this version there.

**What is different from the original**

- Five pages: Create, Projects, Make, Photo editor and History
- Two more models that understand whole sentences: Z-Image Turbo and FLUX.2 klein. SDXL is still there with every style, tool and LoRA.
- The app works out what you mean before it draws, and can look things up on the internet
- You change a picture by telling it what should be different

[Start on Colab](#start-it-on-google-colab) · [What you can do](#what-you-can-do) · [Models](#models) · [Your own computer](#on-your-own-computer) · [Privacy](#what-goes-to-the-internet) · [License](#license)

## Start it on Google Colab

You need a Google account. Nothing is installed on your computer.

1. Press **Open in Colab** at the top.
2. In Colab, choose Runtime, "Change runtime type" and a GPU such as T4.
3. Leave `save_to_drive` ticked to keep your pictures in Google Drive. Without it, Colab deletes them when the session ends.
4. Leave `new_models` ticked for Z-Image Turbo and FLUX.2 klein. They need 17 GB, once per session.
5. Run the cell and open the `gradio.live` link that appears at the end.

**Keep that link to yourself.** Everyone who has it can use your app and see your pictures. A password is possible, see [UI access](docs/fooocus.md#ui-access-and-authentication).

To update, stop the cell and run it again. Your models and pictures stay.

## What you can do

### Create

<img src="docs/images/phone.jpg" alt="The Create page on a phone" width="150" align="right">

On the left you make a new picture, in the middle you look at it, on the right you change it. On a phone you switch between the three.

- **Your words**: write short, with mistakes, in Nepali, Hindi or any other language, also mixed. Under the picture you see "This is what I understood". If something is wrong, correct the text and draw exactly that.
- **24 looks** with a sample picture each, and "Compare looks" to try several at once
- **Surprise me** picks an idea and draws it, **Improve** writes your words out in full, **Save** keeps them for later
- **Ideas** from what is popular today, and **Examples**: up to four free pictures from the internet that guide yours
- **Many pictures from one line**: `a {red|blue} car {at dawn|at night}` makes one for every combination
- **A queue**: keep adding work while pictures are being made

The tools on the right work on the picture you see or on your own photo:

| Group | Tools |
| --- | --- |
| Change | change it with words, make variations, new background, combine up to four pictures |
| Repair | fix face and hands, edit part of it, erase something |
| Make bigger | upscale, extend the edges |
| Make a new one from it | use it as a reference or example, blend pictures, describe it in words |
| Cut out | remove the background |

You can also run one tool on many pictures, or draw a sketch and turn it into a picture. The controls of the original Fooocus are under Settings, "Expert settings".

### Projects

Save characters, places and things once, with a picture and a few words. Write `@Name` in your text and they stay alike from picture to picture. "Continue working" brings back where you stopped.

### Make

![The Make page with templates for thumbnails, posters, covers, logos and stickers](docs/images/make.jpg)

- **Designs**: thumbnail, post, poster, book cover, banner, logo, sticker and more. The words stay editable.
- **Product photos**: one photo of your product on many backgrounds
- **Story and comic**: one scene per line becomes a comic page, picture book, storyboard or long strip, also as PDF
- **Settings test**: the same words with different models, looks and quality in one grid

### Photo editor and History

The **photo editor** works without the AI models: crop, turn, straighten, light and colour, filters, frames, collages, and layers with text, logos, stickers and shapes. It saves as png, jpeg or webp.

**History** keeps every picture with its settings: search, favourites, albums, notes, delete with undo, and download as ZIP.

Press `?` for the keyboard shortcuts.

## Models

Press "Drawn by" above Generate to choose one.

| Model | Good at | One picture on free Colab | Download |
| --- | --- | --- | --- |
| Z-Image Turbo | new pictures from whole sentences, words on signs and posters | about 25 seconds | 12 GB |
| FLUX.2 klein 4B | changing a photo by telling it, putting pictures together, the characters of your projects | about 13 seconds | 4 GB more |
| SDXL | looks, LoRAs, your own models, upscaling, repairs, seamless patterns | about 30 seconds | about 7 GB |

If a model cannot do something, the right one takes over. The graphics card has room for one at a time, so changing takes about a minute. Your own SDXL models and LoRAs can be added with a Civitai or Hugging Face link.

## On your own computer

This version has been used with the real models only on Colab, on a T4 card with 16 GB. On Linux the installation and the pages were tested, but not with a graphics card. Windows and Mac are not tested, so Colab is the safe way.

You need an Nvidia card, git and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
git clone https://github.com/romers352/Fooocus.git
cd Fooocus
uv venv --python 3.10 --seed --exclude-newer 2024-08-12 fooocus_env
uv pip install -p fooocus_env --exclude-newer 2024-08-12 \
    -r requirements_docker.txt -r requirements_versions.txt
fooocus_env/bin/python entry_with_update.py
```

The page opens at `http://127.0.0.1:7865`. The first start downloads the SDXL model. The app updates itself from this repository at every start.

- **New models**: add `--new-models`, or choose one on the page. They also need a second Python with torch 2.5 or newer. The app looks for `python3`, or for the one in the variable `FOOOCUS_ENGINE_PYTHON`.
- **Docker** (not tested with this version): use `docker compose up --build`. Without `--build` you may get the image of the original Fooocus. More in [docker.md](docker.md).
- **All start options, settings and prompt tricks**: [documentation of the original Fooocus](docs/fooocus.md)
- **Something does not work**: [troubleshooting](troubleshoot.md)

## What goes to the internet

Your words and pictures are worked on by the computer that runs the app: your own, or your Colab session.

- With "Use the internet" on, names and topics go to Wikipedia and [Openverse](https://openverse.org), and links you paste are opened. Your whole text and your pictures are not sent. Both switches under your words can be turned off.
- Models come from Hugging Face, GitHub and Civitai, fonts from Google Fonts.
- With `--share`, which Colab uses, the page travels through the servers of Gradio.
- "Speak or translate" uses the speech recognition of Chrome or Edge when you speak, which may send your voice to its maker.

## Good to know

- Photos over 2048 pixels are made smaller before they are sent, so upscaling starts from the smaller copy. The photo editor keeps the original.
- The small text reader sometimes misreads Nepali words for colours and clothes. Correct the text under the picture and draw again.
- Examples cannot be searched by the name of a real person.

## For developers

Run the tests with `fooocus_env/bin/python -m unittest`. Two of them need an Nvidia card.

Why it was built this way:

- [A second engine for the new models](docs/adr/0001-second-engine-for-sentence-models.md)
- [Understand the words before drawing](docs/adr/0002-understand-words-before-drawing.md)
- [One group of tools and light pages](docs/adr/0003-one-group-of-tools-and-light-pages.md)

## License

[GPL-3.0](LICENSE), the same as the original Fooocus. You may use, change and share it, also commercially. If you share it, share the source code under the same license and keep the notices. There is no warranty.

- Original: Copyright (C) the [Fooocus authors](https://github.com/lllyasviel/Fooocus/graphs/contributors)
- Changes since December 2026: Copyright (C) 2026 romers352. The [history](https://github.com/romers352/Fooocus/commits/main) lists each one.

**The models have their own licenses.** Z-Image Turbo and FLUX.2 klein are Apache 2.0, also for commercial work. The translation model behind the button "Speak or translate" is **not for commercial use**. Everything else is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Thanks

To [lllyasviel](https://github.com/lllyasviel), [mashb1t](https://github.com/mashb1t) and everyone who built Fooocus, to [ComfyUI](https://github.com/Comfy-Org/ComfyUI) and [Stable Diffusion WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui), from which it started, to the makers of the models, and to [camenduru](https://github.com/camenduru) for the first Colab notebook.
