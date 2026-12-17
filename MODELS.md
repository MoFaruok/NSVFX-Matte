# NSVFX-Matte — Model Setup

This guide describes the filenames and folder layout used by the NSVFX-Matte 1.5 Light package. Public tool and runtime downloads are still being prepared.

Model weights are downloaded separately. ComfyUI is not required to use them with NSVFX-Matte.

## Folder layout

Place the files inside the tool's own folder, alongside its portable runtime:

```text
NSVFX-Portable-1.5-Light/
├── INSTALL_NSVFX.cmd
├── runtime/
└── Nuke/
    └── Model/
        ├── SAM2/
        │   └── sam2_hiera_large.pt
        ├── SAM3.1/
        │   └── sam3.1_multiplex_fp16.safetensors
        ├── YOLO/
        │   └── yolo26x-seg.pt
        └── ViTMatte/
            ├── ViTMatte-B.cat
            └── ViTMatte-S.cat
```

Create any missing folders. Keep the filenames unchanged. Download the actual model files, not a ZIP of a source-code repository or a saved web page.

## Download sources

| Component | Exact filename | Source | Purpose |
| --- | --- | --- | --- |
| SAM 2 Hiera Large | `sam2_hiera_large.pt` | [Download checkpoint](https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt) · [Meta SAM 2 project](https://github.com/facebookresearch/sam2) | SAM 2 segmentation and tracking |
| SAM 3.1 Multiplex FP16 | `sam3.1_multiplex_fp16.safetensors` | [Download checkpoint](https://huggingface.co/Comfy-Org/sam3.1/resolve/396dda554951da883b35683bf7ece83fe2893921/checkpoints/sam3.1_multiplex_fp16.safetensors) · [File details](https://huggingface.co/Comfy-Org/sam3.1/blob/396dda554951da883b35683bf7ece83fe2893921/checkpoints/sam3.1_multiplex_fp16.safetensors) | SAM 3.1 engine |
| YOLO26x instance segmentation | `yolo26x-seg.pt` | [Ultralytics model release — expand Assets](https://github.com/ultralytics/assets/releases/tag/v8.4.0) · [YOLO26 documentation](https://docs.ultralytics.com/models/yolo26/) | Assisted scene discovery |
| ViTMatte Base | `ViTMatte-B.cat` | [Foundry Cattery — ViTMatte](https://community.foundry.com/cattery/38821/vitmatte) | Edge refinement inside Nuke |
| ViTMatte Small | `ViTMatte-S.cat` | [Foundry Cattery — ViTMatte](https://community.foundry.com/cattery/38821/vitmatte) | Smaller edge-refinement alternative |

Download the models needed for the features you use. The current setup check may require the SAM 2 and YOLO files even if you intend to select another engine. The table describes the complete Light package; it does not promise that every partial combination passes installation.

## Important compatibility notes

- Use the SAM 2 filename above. SAM 2.1 weights are different checkpoints and should not be substituted or renamed to look like SAM 2 weights.
- The SAM 3.1 file linked here is the FP16 safetensors repack published by Comfy-Org. Its filename and SHA-256 match the checkpoint checked in the local Light package. This is a file-identity check, not a full-shot quality benchmark.
- Original Meta SAM 3.1 checkpoints are also available from [facebook/sam3.1](https://huggingface.co/facebook/sam3.1), where access requires reviewing the provider's terms. Different checkpoint formats are not interchangeable merely by renaming them.
- YOLO must be the **instance-segmentation** file ending in `-seg.pt`, rather than detection, semantic-segmentation, pose, or classification weights.
- ViTMatte must use the **Nuke `.cat` models**. Generic PyTorch `.pth` weights cannot replace these files. If Foundry provides an archive, extract the named `.cat` files into the folder above.
- Do not upload model weights to this source repository. Each provider's terms and license continue to apply.

## SAM 3.1 checkpoint verification

Expected SHA-256:

```text
9ba99c92703c2e8b4f47de2d34a539bb8e18923049e238b780d70dbe6368eb03
```

Optional PowerShell check, run from the tool folder:

```powershell
Get-FileHash -LiteralPath '.\Nuke\Model\SAM3.1\sam3.1_multiplex_fp16.safetensors' -Algorithm SHA256
```

## After placing the models

With the complete portable runtime present, run `INSTALL_NSVFX.cmd` from the tool folder. Save your work and restart Nuke after installation. Keep the tool on a local drive when possible to avoid loading large files over a slow network.

If setup reports a missing model, check the exact filename and folder first. Include the setup log, Nuke version, GPU, and model filename when reporting a problem.
