# NSVFX-Matte — Installation

Public release downloads are being prepared. The tool and runtime are separate downloads; neither requires a separate ComfyUI installation.

## Local installation

1. Extract the tool archive. Keep its `engines` and `edge_refine` folders intact.
2. Extract the matching portable runtime so `runtime/python.exe` is beside `INSTALL_NSVFX.cmd` inside the tool folder.
3. Place downloaded models under `Nuke/Model` as described in [MODELS.md](MODELS.md).
4. Run `INSTALL_NSVFX.cmd` as the Windows user who runs Nuke. Administrator elevation is not normally required.
5. Save your work, close Nuke completely, then reopen it.
6. Open **NSVFX > NSVFX > NSVFX Matte (AI Roto)** from the Nodes toolbar.

The runtime and models may be stored on a local drive such as D:. Registration writes a small link to the current user's `.nuke/init.py` and preserves the other tool registrations. Moving the tool folder requires running the installer again.

The GitHub source checkout does not include the vendored SAM/SAHI engines. Those are included in the tool release archive with their original license files. Use the tool release archive for installation.

## Using the tool

Connect a plate, open the selection panel, select an object using points or a box, save its reference, preview, then bake the frame range. Scene discovery uses YOLO; edge refinement uses Nuke's ViTMatte `.cat` models. Review hands, thin objects, motion blur, and occlusion and add corrections where needed.

## Diagnostics and removal

- `SETUP_NSVFX.cmd`: advanced setup and dependency checks.
- `UNINSTALL_NSVFX.cmd`: remove this tool's Nuke registration, keeping files and models.
- `INSTALL_NSVFX_NETWORK.cmd`: optional shared-folder installation after the complete runtime and models are available on that share.
- `REPAIR_NSVFX_TOOLBAR.cmd`: update the local menu loader of an existing network installation.

For network issues, inspect the current user's `.nuke/NSVFX-Network-roto/network_status.log`.

## Compatibility status

Windows x64 with a compatible NVIDIA GPU/driver is the target platform. Nuke 15.1v1 and 17.0v1 node creation and Qt integration were checked locally. SAM 2 and SAM 3.1 passed synthetic single-frame GPU smoke checks. These checks do not constitute a full-shot bake, quality benchmark, flicker-free guarantee, or validation on every computer.
