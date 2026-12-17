# Third-party components

NSVFX-Matte is developed by Mohamed Farouk / NSVFX Studio. This notice does not assign a new license to the NSVFX source code or replace the licenses of its dependencies.

The tool release includes SAM 3 source under `engines/sam3_official` and SAHI under `engines/sahi_runtime`. Their existing license files are retained in those folders. Provider repositories:

- https://github.com/facebookresearch/sam3
- https://github.com/obss/sahi

The separate portable runtime contains additional libraries, including Python, PyTorch, SAM 2 and Ultralytics. Its distribution metadata and license files must remain with it.

Models are downloaded separately from the sources in MODELS.md and remain subject to their providers' terms. The ViTMatte `.cat` files are provided through Foundry Cattery.
