# ADR-0001: Run Z-Image Turbo and FLUX.2 klein in ComfyUI as a second, separate process

2026-12-27 | Status: Accepted | Decided by: the owner of this fork (both models, SDXL stays)

## Context

- SDXL often misses parts of a prompt. In a comparison on free Colab (T4, 15 GB graphics memory, 12.7 GB memory) with four hard prompts, SDXL got 0 of 4 right, Z-Image Turbo 3 and FLUX.2 klein 4B 2. FLUX also changed a photo by a sentence.
- Fooocus is tied to Python 3.10, torch 2.1 and transformers 4.42. Both models need newer versions.
- All SDXL looks, tools, LoRAs and projects have to keep working as they are.
- Z-Image took up to 14.5 GB of graphics memory, so two engines never fit at the same time.

## Options considered

### A: Upgrade Fooocus' own environment and add the models to its code
One process and one environment. But `ldm_patched`, the pinned Gradio 3.41 and every SDXL tool would need testing again on new versions, and two model families would have to be written and maintained here.

### B: ComfyUI as a second process, reached over a local connection (chosen)
Supports both models, the small versions of their files that fit a T4, previews, and changing pictures. It uses the Python that Colab already has. Cost: one more program, and about a minute to change engines.

### C: diffusers in a second environment
A smaller dependency, but previews, stopping and the memory handling for a 15 GB card would have to be written and tuned here. Not tried.

### D: A paid online service
No graphics memory needed. Rejected: it costs money, needs keys, sends the pictures elsewhere and brings its own content rules.

## Decision

B. The comparison page had already shown both models running this way on the owner's free Colab, and it leaves the SDXL side untouched.

- `modules/sentence_models.py` holds the facts and recipes, `modules/sentence_engine.py` the process.
- Version `v0.50.0` and its commit are fixed, and every model file has a fixed revision and SHA-256.
- It listens on 127.0.0.1 only, runs offline and without custom nodes.
- The engines take turns: Fooocus releases its models before the second engine starts, and the second engine ends before SDXL draws. One process per model, because a new process starts with empty memory.

## Consequences

- Good: the SDXL side is unchanged, a crash of the new engine does not end Fooocus, and each part can be updated alone.
- Bad: changing engines takes about a minute, 17 GB more to download in every Colab session, and it was only tested on Linux.
- Bad: ComfyUI's recipes are internal to its version, so an update needs the tests and a real run on a T4.
- Licence: ComfyUI is GPL-3.0, like Fooocus. It is downloaded, not included.

Look at this again when:

- Colab's Python or torch no longer runs `v0.50.0`
- the free graphics card has 24 GB or more, because both engines could then stay loaded
- Fooocus itself moves to torch 2.5 or newer
