# ADR-0002: Work out what the user means before drawing, with the internet's help

2026-12-28 | Status: Accepted | Decided by: the owner of this fork (draw at once and show what was understood; internet for names, example pictures, links and ideas; three columns)

## Context

- The owner reported that pictures ignore parts of the words, that Nepali and mixed language is not understood, and that characters, films and design terms are unknown.
- Z-Image and FLUX.2 klein were trained on long, exact English descriptions. People write a few words, with mistakes, in their own language.
- Both models already load a small language model (Qwen3 4B) to read text. It was only used by "Improve".
- Free Colab has no memory left for another model, and the owner wants no accounts or keys.

## Options considered

### A: Better instructions in the page
Free, but the owner would still have to write English descriptions and look things up alone.

### B: A larger language model, or an online one
Understands more. A larger one does not fit next to the picture model on a T4. An online one needs an account and a key, and sends every request elsewhere.

### C: The text reader that is already in memory, plus Wikipedia and Openverse (chosen)
No further download and no account. Costs a few seconds per new text, and a small model makes mistakes.

## Decision

C, in `modules/understanding.py` and `modules/internet.py`.

- Two short questions to the reader: what is asked for and which names are in it, then the full description. Names are looked up in between.
- A small model forgets things. So every number, quoted text and part of the request is checked afterwards and added when it is missing. Between two languages only numbers and quoted text can be compared.
- The picture is drawn at once. The page shows what was understood and where facts come from, and a corrected text is drawn exactly as it says.
- The same words are read once, only "Improve" asks for another version every time. If reading fails, the user's own words are drawn and the page says so. A switch turns all of it off.
- For a change with "Keep the rest the same", only the changed parts are taken from the new picture, unless more than half of it changed. For "Edit part of it" nothing outside the painted area changes.
- Only names and topics leave the computer, never whole requests or pictures. Every address goes through one function that only connects to public addresses, checks each redirect again and limits size and time, because the page can be shared by a link.
- Example pictures are limited to openly licensed ones that may be changed. Searching for a real person by name is refused. A person who happens to be in a picture is not recognised.
- SDXL keeps getting the words as they were written. Only text in another script is translated for it.

## Consequences

- Good: short, mixed or Nepali requests become full descriptions, and unknown names get a look from a source that can be checked.
- Bad: Wikipedia says little about the look of many things, and answers only a few questions per minute.
- Bad: the quality depends on a 4B model. The instructions were tested with stand-in answers and need judging on real pictures.
- Bad: a description can add details nobody asked for. That is why the text is shown and can be corrected.
