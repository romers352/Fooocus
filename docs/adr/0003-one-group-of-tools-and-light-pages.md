# ADR-0003: One group of tools at a time, and pages that send less

2026-12-29 | Status: Accepted | Decided by: the owner of this fork (three columns, tidied; keep the five pages; dark, but clearly new)

## Context

- The owner reported that many features do not work properly and that everything looks messy.
- Every tool was tried through a slow connection like the one between Colab and a home. The tools worked, but the page sent every picture it held with every click, as PNG text. One phone photo (12 megapixels) became 26 MB, so buttons seemed dead for a minute, and errors disappeared after a few seconds.
- The same action could be started from two or three places.

## Decision

**Place.** The left makes a new picture, below the picture you look at it and keep it, the right changes it. Each action has one place.

**Tools.** They are in five groups and one is open at a time. The groups are only a view: the choice stays in one Gradio radio (`image_action`), so nothing on the server depends on the groups. `studio.TOOL_GROUPS` holds the order. The styles count the tools in that order, and `tests/test_light_pages.py` fails when the two disagree.

**Pictures.** The browser makes a photo smaller before it travels, to 2048 pixels on the longer side. The models draw 1 to 4 megapixels, so nothing visible is lost. The photo editor keeps the original. Pictures for the page are JPEG unless something is see-through. A click sends only the pictures its action uses (`light()` in `webui.py`). Painting uses the pixels of the file on the server, not the copy from the page.

**Messages.** A problem stays next to the button that was pressed, until the next click.

**Look.** Neutral greys, so the page does not tint how colours look. Amber is kept for the button that makes the picture.

## Options not taken

- Another web framework, which would allow a layout without these styles. It means writing every page again, and Fooocus' own settings with it.
- One form for each group. Simpler styles, but five copies of every field and event.

## Consequences

- Good: a click with a phone photo on the page sends about 1 MB at most, before it was more than 26 MB.
- Good: the page itself arrives compressed, and without the tracking scripts of Gradio.
- Bad: upscaling a photo larger than 2048 pixels starts from the smaller copy.
- Bad: a new tool has to be added to the group list and to the styles.
