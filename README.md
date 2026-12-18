<p align="center">
  <img src="NSVFX.png" alt="NSVFX Studio" width="380">
</p>

<h1 align="center">NSVFX-Matte</h1>

<p align="center">
  AI-assisted rotoscoping and matte extraction inside Nuke.
</p>

<p align="center">
  Created by Mohamed Farouk • NSVFX Studio
</p>

---

## Overview

NSVFX-Matte brings object selection, mask tracking, and edge refinement into a practical Nuke workflow.

Select an object, refine your selection, and generate tracked mattes for compositing.

## Features

- Interactive selection using points and boxes.
- Reference frames and selection corrections.
- SAM 2 and SAM 3.1 integration for segmentation and tracking.
- YOLO-assisted scene discovery.
- ViTMatte edge refinement.
- Matte preview and frame-range processing.
- Portable Python environment — no separate Python or ComfyUI installation required.

## Compatibility

- Windows.
- Nuke 15 and Nuke 17 integration.
- Compatible NVIDIA GPU and driver required.
- GPU memory requirements depend on the model, resolution, and shot.

## Downloads

### [Download NSVFX-Matte — Public Beta](https://github.com/MoFaruok/NSVFX-Matte/releases)

Download these four files from the release:

- NSVFX-Matte-Tool-1.5.zip
- NSVFX-Runtime-1.5.part1.rar
- NSVFX-Runtime-1.5.part2.rar
- NSVFX-Runtime-1.5.part3.rar

Keep all runtime parts together and extract starting from part1.rar.

Model weights are downloaded separately.

[Installation Guide](INSTALLATION.md) · [Model Setup Guide](MODELS.md)

Use the release files for installation. GitHub's “Code → Download ZIP” does not include the complete tool package or runtime.


## Feedback

For bug reports, please include:

- Nuke version.
- GPU and VRAM.
- Model used.
- Steps to reproduce the issue.
- Error message or log.

AI-generated mattes should be reviewed before final delivery.

---

**Developed by Mohamed Farouk — NSVFX Studio.**

Third-party models and libraries remain subject to their respective licenses.
