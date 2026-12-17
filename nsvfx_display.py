"""Nuke-only matte channel normalization and automatic red review overlay."""
import nuke


def _shuffle_red(source, name):
    node = nuke.toNode(name)
    if node is None:
        node = nuke.nodes.Shuffle2()
        node.setName(name)
    node.setInput(0, source)
    node["mappings"].fromScript(
        '"4 rgba.red 0 0 rgba.red 0 0 rgba.red 0 0 rgba.green 0 1 '
        'rgba.red 0 0 rgba.blue 0 2 rgba.red 0 0 rgba.alpha 0 3"')
    return node


def add_controls(group):
    if "nsvfx_auto_overlay" in group.knobs():
        return
    group.addKnob(nuke.Tab_Knob("nsvfx_preview_tab", "Preview"))
    knob = nuke.Boolean_Knob("nsvfx_auto_overlay", "show red overlay automatically after Bake")
    group.addKnob(knob)
    knob.setValue(True)
    opacity = nuke.Double_Knob("nsvfx_overlay_opacity", "red overlay opacity")
    group.addKnob(opacity)
    opacity.setRange(0.0, 1.0)
    opacity.setValue(0.5)
    group.addKnob(nuke.PyScript_Knob("nsvfx_show_overlay", "Show red overlay",
        "import nsvfx_display; nsvfx_display.show_red(nuke.thisNode())"))
    group.addKnob(nuke.PyScript_Knob("nsvfx_show_matte", "Show matte (white / black)",
        "import nsvfx_display; nsvfx_display.show_matte(nuke.thisNode())"))


def prepare_group(group):
    """Existing one-channel PNGs need no rewrite or GPU rebake."""
    add_controls(group)
    group.begin()
    try:
        read = nuke.toNode("NSVFX_MATTE_READ")
        plate = nuke.toNode("Input_Plate")
        if read is None or plate is None:
            return
        matte = _shuffle_red(read, "NSVFX_MATTE_RGBA")
        matte.setXYpos(read.xpos(), read.ypos() + 85)
        fallback = nuke.toNode("NSVFX_PLATE_WITH_ALPHA")
        if fallback is None:
            fallback = nuke.nodes.Copy()
            fallback.setName("NSVFX_PLATE_WITH_ALPHA")
        fallback.setInput(0, plate)
        fallback.setInput(1, matte)
        fallback["from0"].setValue("rgba.alpha")
        fallback["to0"].setValue("rgba.alpha")
        fallback.setXYpos(-220, -90)
        refined = nuke.toNode("NSVFX_EDGE_REFINE")
        result = fallback
        if refined is not None:
            refined.setInput(0, plate)
            refined.setInput(1, matte)
            # Disabling the gizmo bypasses to the plate with opaque alpha.
            # Select the raw matte branch explicitly instead.
            refined["disable"].clearAnimated()
            refined["disable"].setValue(False)
            refined["view"].setValue(0)
            switch = nuke.toNode("NSVFX_REFINE_SWITCH")
            if switch is None:
                switch = nuke.nodes.Switch()
                switch.setName("NSVFX_REFINE_SWITCH")
            switch.setInput(0, fallback)
            switch.setInput(1, refined)
            switch["which"].setExpression("parent.nsvfx_refine")
            switch.setXYpos(-30, 30)
            result = switch
        for output in nuke.allNodes("Output"):
            output.setInput(0, result if group.input(0) is not None else matte)
    finally:
        group.end()


def matte_node(group):
    crypto = nuke.toNode('NSVFX_Crypto_EXR_' + group.name())
    active = bool(group['nsvfx_final_exr_active'].value()) if 'nsvfx_final_exr_active' in group.knobs() else True
    if crypto is not None and active:
        name = 'NSVFX_Mask_' + group.name()
        matte = nuke.toNode(name) or nuke.nodes.Shuffle2(name=name)
        matte.setInput(0, crypto)
        matte['mappings'].fromScript('"4 rgba.alpha 0 3 rgba.red 0 0 rgba.alpha 0 3 rgba.green 0 1 rgba.alpha 0 3 rgba.blue 0 2 rgba.alpha 0 3 rgba.alpha 0 3"')
        matte['label'].setValue('Final EXR alpha')
        matte.setXYpos(crypto.xpos(), crypto.ypos()+230)
        return matte
    name = "NSVFX_Matte_" + group.name()
    source = nuke.toNode(name)
    if source is None:
        import nsvfx_nuke
        from pathlib import Path
        import json
        folder = Path(group["nsvfx_cache"].value())
        report = json.loads((folder / "nsvfx_report.json").read_text(encoding="utf-8"))
        nsvfx_nuke._spawn_output_read(group, report["matte_pattern"], report["first"], report["last"])
        source = nuke.toNode(name)
    if source is None:
        raise ValueError("Bake the selected object first")
    matte = _shuffle_red(source, "NSVFX_Mask_" + group.name())
    matte.setXYpos(source.xpos(), source.ypos() + 90)
    matte["tile_color"].setValue(0x0F5E59FF)
    matte["label"].setValue("RGBA matte — white / black")
    source["postage_stamp"].setValue(False)
    source["label"].setValue("Raw mask cache (red channel)")
    return matte


def overlay_node(group):
    prepare_group(group)
    if group.input(0) is None:
        raise ValueError("Connect the plate to NSVFX first")
    name = "NSVFX_Preview_" + group.name()
    overlay = nuke.toNode(name)
    if overlay is None:
        overlay = nuke.nodes.Group()
        overlay.setName(name)
        overlay["tile_color"].setValue(0xBA3333FF)
        overlay["label"].setValue("Red overlay — review only")
        overlay.setXYpos(group.xpos() + 400, group.ypos())
        overlay.begin()
        try:
            plate = nuke.nodes.Input()
            plate.setName("Plate")
            plate["number"].setValue(0)
            mask = nuke.nodes.Input()
            mask.setName("Matte")
            mask["number"].setValue(1)
            red = nuke.nodes.Grade()
            red.setName("Red")
            red.setInput(0, plate)
            red["channels"].setValue("rgb")
            red["multiply"].setValue(0)
            red["add"].setValue([1, 0, 0, 0])
            merge = nuke.nodes.Merge2()
            merge.setName("Overlay")
            merge.setInput(0, plate)
            merge.setInput(1, red)
            merge.setInput(2, mask)
            merge["operation"].setValue("over")
            merge["maskChannelMask"].setValue("rgba.alpha")
            merge["output"].setValue("rgb")
            output = nuke.nodes.Output()
            output.setInput(0, merge)
        finally:
            overlay.end()
    overlay.setInput(0, group.input(0))
    overlay.setInput(1, group)
    overlay.begin()
    try:
        output = nuke.toNode("Output1")
        if output is None:
            output = nuke.nodes.Output()
            output.setName("Output1")
            output.setInput(0, nuke.toNode("Overlay"))
        # A sibling knob link keeps the opacity control on the main node.
        merge = nuke.toNode("Overlay")
        merge["output"].setValue("rgb")
        merge["maskChannelInput"].setValue("none")
        merge["maskChannelMask"].setValue("rgba.alpha")
        merge["mix"].setExpression("parent.parent." + group.name() + ".nsvfx_overlay_opacity")
    finally:
        overlay.end()
    return overlay


def _view(node):
    active = nuke.activeViewer()
    if active is None:
        nuke.connectViewer(0, node)
        active = nuke.activeViewer()
    viewer = active.node()
    index = active.activeInput()
    index = index if index is not None and index >= 0 else 0
    viewer.setInput(index, node)
    viewer["channels"].setValue("rgba")
    if "layer_display_style" in viewer.knobs():
        viewer["layer_display_style"].setValue("RGB")


def show_red(group):
    matte_node(group)
    _view(overlay_node(group))


def show_matte(group):
    prepare_group(group)
    _view(matte_node(group))


def after_bake(group):
    prepare_group(group)
    matte_node(group)
    if group["nsvfx_auto_overlay"].value():
        show_red(group)
