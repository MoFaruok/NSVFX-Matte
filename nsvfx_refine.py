"""Render the real Foundry ViTMatte alpha for the artist's selected frame."""
from pathlib import Path
import json
import uuid
import nuke


def edge_model_root():
    bundled = Path(__file__).resolve().parent / 'Nuke/Model/ViTMatte'
    if bundled.is_dir():
        return str(bundled).replace('\\', '/')
    return str(Path(__file__).resolve().parent / 'edge_refine').replace('\\', '/')


def configure_bundled_models(hybrid):
    """Resolve CAT weights from this package even when another Cattery is installed."""
    folder = Path(edge_model_root())
    from nsvfx_config import matte_only
    if matte_only():
        hybrid['init_mode'].setValue('Input Mask')
        for key in ('init_mode', 'ai_init_model', 'ai_mask_blur'):
            hybrid[key].setFlag(nuke.INVISIBLE)
    if (folder / 'ViTMatte-B.cat').is_file() and (folder / 'ViTMatte-S.cat').is_file():
        hybrid.node('Inference1')['modelFile'].setValue(
            '[file join [python {__import__("nsvfx_refine").edge_model_root()}] '
            '[expr {[value parent.detail] ? "ViTMatte-B.cat" : "ViTMatte-S.cat"}]]')
    if (folder / 'modnet.cat').is_file():
        hybrid.node('AIInitInferenceMODNet')['modelFile'].setValue(
            '[file join [python {__import__("nsvfx_refine").edge_model_root()}] modnet.cat]')


def configure_colorspace(hybrid):
    """Nuke inputs have already been decoded to the project working space."""
    configure_bundled_models(hybrid)
    legacy = hybrid.node('PlateToSRGB')
    if legacy is None:
        raise ValueError('Hybrid Matte is missing PlateToSRGB')
    existing = hybrid.node('NSVFX_TO_MODEL_SRGB')
    if nuke.root()['colorManagement'].value() == 'Nuke':
        working = str(nuke.root()['workingSpaceLUT'].value())
        legacy['colorspace_in'].setValue('RGB' if working.lower() in ('linear', 'scene_linear') else working)
        legacy['colorspace_out'].setValue('sRGB')
        if existing is not None:
            for child in hybrid.nodes():
                for index in range(child.inputs()):
                    if child.input(index) == existing:
                        child.setInput(index, legacy)
        return
    with hybrid:
        conv = existing or nuke.nodes.OCIOColorSpace(name='NSVFX_TO_MODEL_SRGB')
    choices = [str(v).split('\t', 1) for v in conv['out_colorspace'].values()]
    target = next((name for name, *label in choices if name.lower() in ('srgb', 'srgb - texture', 'utility - srgb - texture')), None)
    if target is None:
        target = next((name for name, *label in choices if name == 'texture_paint' and label and 'srgb' in label[0].lower()), None)
    if target is None:
        raise ValueError('The OCIO config needs an sRGB texture colorspace for ViTMatte')
    conv['in_colorspace'].setValue('scene_linear')
    conv['out_colorspace'].setValue(target)
    conv.setInput(0, legacy.input(0))
    for child in hybrid.nodes():
        if child == conv:
            continue
        for index in range(child.inputs()):
            if child.input(index) == legacy:
                child.setInput(index, conv)


def render_preview(node, mask_path, frame, output_dir):
    return _render_alpha(node, mask_path, frame, output_dir)


def _render_alpha(node, mask_path, frame, output_dir, pattern=None, frames=None, progress=None):
    """Temporary graph; same plate/settings as Bake; original graph untouched."""
    plate = node.input(0)
    template = node.node('NSVFX_EDGE_REFINE')
    if plate is None or template is None:
        raise ValueError('Connect the plate and install MoFaruok Hybrid Matte first')
    if not node['nsvfx_refine'].value():
        raise ValueError('Enable Edge Refine on the NSVFX node first')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = Path(pattern) if pattern else output_dir / ('vitmatte_%04d_%s.png' % (frame, uuid.uuid4().hex[:10]))
    numbers = list(frames) if frames is not None else [int(frame)]
    float_exr = path.suffix.lower() == '.exr'
    parent = node.parent()
    selected = list(nuke.selectedNodes())
    old_frame = nuke.frame()
    temporary = None
    report = {}
    try:
        nuke.frame(int(frame))
        with parent:
            temporary = nuke.nodes.Group(name='NSVFX_Temporary_ViTMatte')
        temporary.setInput(0, plate)
        with temporary:
            inp = nuke.nodes.Input(name='Plate', number=0)
            mask = nuke.nodes.Read(file=str(mask_path).replace('\\', '/'))
            mask['raw'].setValue(True)
            for key, value in (('first', numbers[0]), ('last', numbers[-1]), ('origfirst', numbers[0]), ('origlast', numbers[-1])):
                mask[key].setValue(value)
            from nsvfx_display import _shuffle_red
            rgba = _shuffle_red(mask, 'MaskRGBA')
            hybrid = nuke.nodes.MoFaruok_Hybrid_Matte()
            hybrid.setInput(0, inp)
            hybrid.setInput(1, rgba)
            for key in ('useGPU', 'downrez', 'detail', 'fineTune', 'init_mode', 'ai_init_model',
                        'ai_mask_blur', 'edge_thickness', 'trimap_control'):
                if key in template.knobs() and key in hybrid.knobs():
                    hybrid[key].clearAnimated()
                    hybrid[key].setValue(template[key].value())
            hybrid['view'].setValue(0)
            hybrid['disable'].setValue(False)
            configure_colorspace(hybrid)
            # Inference can pad its output. Use the plate format, never Root's.
            source_fmt = plate.format()
            fmt = nuke.addFormat('%d %d %.10g NSVFX_%dx%d_PA%.6g' %
                                 (source_fmt.width(), source_fmt.height(), source_fmt.pixelAspect(),
                                  source_fmt.width(), source_fmt.height(), source_fmt.pixelAspect()))
            restore = nuke.nodes.Reformat()
            restore.setInput(0, hybrid)
            restore['type'].setValue('to format')
            restore['format'].setValue(fmt)
            restore['resize'].setValue('none')
            restore['center'].setValue(False)
            alpha = nuke.nodes.Shuffle2()
            alpha.setInput(0, restore)
            alpha['mappings'].fromScript('"4 rgba.alpha 0 3 rgba.red 0 0 rgba.alpha 0 3 rgba.green 0 1 rgba.alpha 0 3 rgba.blue 0 2 rgba.alpha 0 3 rgba.alpha 0 3"')
            write = nuke.nodes.Write(file=str(path).replace('\\', '/'), file_type='exr' if float_exr else 'png')
            write.setInput(0, alpha)
            write['channels'].setValue('alpha' if float_exr else 'rgb')
            write['datatype'].setValue('32 bit float' if float_exr else '16 bit')
            if float_exr:
                write['compression'].setValue('Zip (1 scanline)')
                write['autocrop'].setValue(False)
            write['raw'].setValue(True)
            model = hybrid.node('Inference1')['modelFile'].evaluate()
            report = {'renderer': 'Nuke Foundry ViTMatte', 'model': model, 'frame': int(frame),
                      'width': fmt.width(), 'height': fmt.height(), 'mask_png': str(mask_path),
                      'settings': {key: hybrid[key].value() for key in ('downrez', 'detail', 'edge_thickness')}}
            for index, number in enumerate(numbers):
                if progress:
                    progress(index, len(numbers))
                nuke.frame(int(number))
                # Evaluate animated controls on this frame, just like live Nuke.
                for key in ('useGPU', 'downrez', 'detail', 'fineTune', 'init_mode', 'ai_init_model',
                            'ai_mask_blur', 'edge_thickness', 'trimap_control'):
                    if key in template.knobs() and key in hybrid.knobs():
                        hybrid[key].setValue(template[key].value())
                model_knob = hybrid.node('Inference1')['modelFile']
                target_model = template.node('Inference1')['modelFile'].evaluate()
                if model_knob.evaluate() != target_model:
                    model_knob.setValue(target_model)
                nuke.execute(write, int(number), int(number))
            if progress:
                progress(len(numbers), len(numbers))
    finally:
        if temporary is not None:
            nuke.delete(temporary)
        nuke.frame(old_frame)
        with parent:
            for child in nuke.selectedNodes():
                child['selected'].setValue(False)
        for child in selected:
            child['selected'].setValue(True)
    from nsvfx_crypto_pack_path import frame_path
    if not all(Path(frame_path(path, number)).is_file() for number in numbers):
        raise ValueError('ViTMatte did not write the preview alpha')
    report.update(first=numbers[0], last=numbers[-1], precision='float32 EXR' if float_exr else 'uint16 PNG')
    path.with_suffix('.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return str(path)


def export_refined_crypto(node, report):
    """Refine each existing object track, then pack IDs; no SAM rebake."""
    import nsvfx_nuke as integration
    from nsvfx_crypto_pack_path import frame_path
    if not report.get('objects'):
        raise ValueError('Bake selected objects before exporting refined Cryptomatte')
    template = node.node('NSVFX_EDGE_REFINE')
    if template is None or not node['nsvfx_refine'].value():
        raise ValueError('Enable Edge Refine (ViTMatte) before exporting refined EXR')
    fmt = node.input(0).format()
    if (int(report.get('width', 0)), int(report.get('height', 0))) != (fmt.width(), fmt.height()):
        raise ValueError('The plate format changed since Bake. Bake again at the current input size before exporting EXR.')
    if str(template['init_mode'].value()).lower().replace(' ', '') != 'inputmask':
        raise ValueError('Use Hybrid Init Mode = Input Mask to preserve separate object identities')
    first, last = int(report['first']), int(report['last'])
    frames = list(range(first, last+1))
    base = Path(node['nsvfx_cache'].value())
    destination = str(node['nsvfx_exr_folder'].value() or '') if 'nsvfx_exr_folder' in node.knobs() else ''
    folder = (Path(destination) if destination else base/'exports')/uuid.uuid4().hex[:12]
    folder.mkdir(parents=True, exist_ok=True)
    identities = (report.get('cryptomatte') or {}).get('objects') or report.get('instance_catalog') or {}
    settings = {key: template[key].toScript() for key in ('downrez', 'detail', 'edge_thickness', 'fineTune', 'trimap_control')}
    model = template.node('Inference1')['modelFile'].evaluate()
    refinement = {'renderer': 'Foundry ViTMatte', 'model': model, 'settings': settings,
                  'per_object': True, 'precision': 'float32', 'init_mode': 'Input Mask'}
    task = nuke.ProgressTask('NSVFX — refining objects for EXR') if nuke.GUI else None
    objects = []
    try:
        count = len(report['objects'])
        for index, (oid, obj) in enumerate(report['objects'].items()):
            mask_pattern = obj['pattern']
            if not Path(frame_path(mask_pattern, first)).is_file():
                raise ValueError(f'Missing baked mask for {obj["name"]}; Bake again')
            dest = folder/'_work'/f'object_{int(oid):04d}'
            def progress(done, total):
                if task is not None:
                    if task.isCancelled():
                        raise RuntimeError('Refined EXR export cancelled; previous export was kept')
                    task.setProgress(int(100*(index+done/max(total, 1))/count))
                    task.setMessage(f'{obj["name"]}: ViTMatte {done}/{total}')
            pattern = _render_alpha(node, mask_pattern, first, dest,
                                    pattern=dest/'alpha.####.exr', frames=frames, progress=progress)
            objects.append({'obj_id': int(oid), 'name': obj['name'],
                            'crypto_name': identities.get(str(oid), {}).get('name') or f'{obj["name"]}__{int(oid):04d}',
                            'pattern': pattern, 'raw_pattern': mask_pattern})
    finally:
        del task
    return _pack_alpha_export(node, report, objects, folder, refinement)


def _pack_alpha_export(node, report, objects, folder, refinement):
    """Use the combined live preview as alpha coverage; retain independent IDs."""
    import nsvfx_nuke as integration
    first, last = int(report['first']), int(report['last'])
    fmt = node.input(0).format()
    task = nuke.ProgressTask('NSVFX — matching combined ViTMatte preview') if nuke.GUI else None
    try:
        def progress(done, total):
            if task is not None:
                if task.isCancelled():
                    raise RuntimeError('Refined EXR export cancelled; previous export was kept')
                task.setProgress(int(100*done/max(total, 1)))
                task.setMessage(f'Combined ViTMatte {done}/{total}')
        work = folder/'_work'/'combined'
        union = _render_alpha(node, report['matte_pattern'], first, work,
                              pattern=work/'alpha.####.exr', frames=range(first, last+1), progress=progress)
    finally:
        del task
    refinement = dict(refinement, preview_match='Combined ViTMatte with raw interior contact support',
                      ownership='Individual ViTMatte alpha weights', per_object=True,
                      identity_relative_cutoff=.001)
    job = {'first': first, 'last': last, 'width': fmt.width(), 'height': fmt.height(),
           'pixel_aspect': fmt.pixelAspect(), 'objects': objects,
           'union_pattern': union,
           'pattern': str(folder/'NSVFX_crypto.####.exr'), 'refinement': refinement}
    job_path = folder/'pack_job.json'
    job_path.write_text(json.dumps(job, indent=2), encoding='utf-8')
    crypto = integration._run_backend(job_path, 'NSVFX — packing refined Cryptomatte',
                                      script=Path(__file__).with_name('nsvfx_crypto_pack.py'))
    if not crypto.get('ok'):
        raise RuntimeError(crypto.get('error') or 'Refined Cryptomatte packing failed')
    result = dict(report)
    result['cryptomatte_raw'] = report.get('cryptomatte_raw') or report.get('cryptomatte')
    result['cryptomatte'] = crypto
    result['refined_objects'] = {str(obj['obj_id']): {'name': obj['name'], 'pattern': obj['pattern']} for obj in objects}
    result['refined_union'] = {'pattern': union, 'coverage': 'Combined ViTMatte preview before contact correction'}
    # Commit only once ALL refined frames and IDs have been written successfully.
    report_path = Path(node['nsvfx_cache'].value())/'nsvfx_report.json'
    temp = report_path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(report_path)
    return result
