"""NSVFX Qt selection panel — click-to-roto UI inside Nuke.

Left click   : positive point (inside the object)
Right click  : negative point (outside / background)
Box mode     : drag a rectangle around the object
Middle drag  : pan, wheel: zoom

Preview runs the backend on the prompt frame and shows a red overlay.
Bake runs the full propagation and writes the matte sequence.

Edge refinement is NOT done here — the MoFaruok_Hybrid_Matte (ViTMatte)
stage inside the NSVFX group handles edges live in Nuke.
"""

from __future__ import annotations

import codecs
import json
import os
from pathlib import Path

import nuke  # type: ignore
from nsvfx_selection import GEOMETRY, load_selection, references, save_reference, write_selection
from nsvfx_instances import color_rgb, crypto_name

try:
    from PySide6 import QtWidgets, QtGui, QtCore
    _PYSIDE6 = True
except ImportError:  # Nuke <= 15
    from PySide2 import QtWidgets, QtGui, QtCore
    _PYSIDE6 = False


# --------------------------------------------------------------------------
# frame view with click / box / overlay support
# --------------------------------------------------------------------------

def make_overlay_image(mask_path, color=(255, 0, 0), opacity=140):
    """Native Qt composition avoids millions of Python pixel calls at 4K."""
    img = mask_path if isinstance(mask_path, QtGui.QImage) else QtGui.QImage(mask_path)
    img = img.convertToFormat(QtGui.QImage.Format_Grayscale8)
    if img.isNull():
        return img
    alpha = img.copy()
    if not alpha.reinterpretAsFormat(QtGui.QImage.Format_Alpha8):
        raise ValueError("Cannot create the mask alpha preview")
    red = QtGui.QImage(img.width(), img.height(), QtGui.QImage.Format_ARGB32_Premultiplied)
    red.fill(QtGui.QColor(*color, opacity))
    painter = QtGui.QPainter(red)
    painter.setCompositionMode(QtGui.QPainter.CompositionMode_DestinationIn)
    painter.drawImage(0, 0, alpha)
    painter.end()
    return red


class FrameView(QtWidgets.QGraphicsView):
    sigPoint = QtCore.Signal(float, float, int)     # x, y, label (1 fg / 0 bg)
    sigRemovePoint = QtCore.Signal(float, float)
    sigBox = QtCore.Signal(float, float, float, float)
    sigPick = QtCore.Signal(float, float, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QtWidgets.QGraphicsScene(self)
        self.setScene(self._scene)
        self._pix = QtWidgets.QGraphicsPixmapItem()
        self._scene.addItem(self._pix)
        self._overlay = QtWidgets.QGraphicsPixmapItem()
        self._overlay.setOpacity(1.0)
        self._overlay.setZValue(10)
        self._overlay.hide()
        self._scene.addItem(self._overlay)
        self._ids_overlay = QtWidgets.QGraphicsPixmapItem()
        self._ids_overlay.setZValue(5)
        self._ids_overlay.setOpacity(.56)
        self._scene.addItem(self._ids_overlay)
        self._pick_layers = []
        self._alpha_only = False
        self._last_mask_path = None
        self._markers = []
        self._box_items = []
        self._mode = "pick"
        self._drag_start = None
        self._rubber = None
        self.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.setDragMode(QtWidgets.QGraphicsView.NoDrag)

    # -- content ------------------------------------------------------
    def set_image(self, path: str) -> None:
        pix = QtGui.QPixmap(path)
        self._pix.setPixmap(pix)
        self._base_pix = pix
        self._last_mask_path = None
        self._overlay.hide()
        self._ids_overlay.show()
        self._scene.setSceneRect(0, 0, pix.width(), pix.height())
        self.fitInView(self._pix, QtCore.Qt.KeepAspectRatio)
        self.set_pick_layers([])

    def image_size(self):
        pm = self._pix.pixmap()
        return pm.width(), pm.height()

    def set_overlay_mask(self, mask_path: str, color=(255, 0, 0), show_ids=False) -> None:
        if not show_ids:
            red = make_overlay_image(mask_path, color)
            if red.isNull():
                return
            self._overlay.setPixmap(QtGui.QPixmap.fromImage(red))
        self._show_preview_ids = show_ids
        self._last_mask_path = mask_path
        self.set_alpha_only(self._alpha_only)

    def set_alpha_only(self, enabled):
        self._alpha_only = bool(enabled)
        if enabled and self._last_mask_path:
            image = QtGui.QImage(self._last_mask_path).convertToFormat(QtGui.QImage.Format_Grayscale8)
            self._pix.setPixmap(QtGui.QPixmap.fromImage(image))
            self._overlay.hide()
            self._ids_overlay.hide()
        else:
            self._pix.setPixmap(self._base_pix)
            show_ids = self._last_mask_path is None or self._show_preview_ids
            self._ids_overlay.setVisible(show_ids)
            self._overlay.setVisible(not show_ids)

    def clear_overlay(self) -> None:
        self._last_mask_path = None
        self.set_alpha_only(self._alpha_only)

    def overlay_visible(self) -> bool:
        return self._overlay.isVisible()

    def brush_for(self, oid):
        return QtGui.QBrush(QtGui.QColor(*color_rgb(oid)))

    def set_pick_layers(self, layers):
        self._pick_layers = []
        w, h = self.image_size()
        if w <= 0 or h <= 0:
            return
        result = QtGui.QImage(w, h, QtGui.QImage.Format_ARGB32_Premultiplied)
        result.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(result)
        ordered = sorted(layers, key=lambda x: (x.get("selected", False), -x.get("area", w * h)))
        for layer in ordered:
            mask = QtGui.QImage(str(layer.get("mask_png") or "")).convertToFormat(QtGui.QImage.Format_Grayscale8)
            if mask.isNull():
                continue
            self._pick_layers.append(dict(layer, mask=mask))
            painter.drawImage(0, 0, make_overlay_image(mask, color_rgb(layer["oid"]), 255))
        painter.end()
        self._ids_overlay.setPixmap(QtGui.QPixmap.fromImage(result))

    def pick_key(self, x, y):
        for layer in reversed(self._pick_layers):
            mask = layer["mask"]
            if 0 <= x < mask.width() and 0 <= y < mask.height() and mask.pixelColor(int(x), int(y)).red() >= 128:
                return layer["key"]
        return None

    def add_marker(self, x: float, y: float, label: int) -> None:
        w, _h = self.image_size()
        r = max(w / 300.0, 6.0)
        color = QtGui.QColor(0, 230, 120) if label == 1 else QtGui.QColor(255, 60, 60)
        item = self._scene.addEllipse(x - r, y - r, 2 * r, 2 * r,
                                      QtGui.QPen(QtGui.QColor(0, 0, 0), r / 4),
                                      QtGui.QBrush(color))
        item.setZValue(20)
        self._markers.append(item)

    def add_box_rect(self, x1, y1, x2, y2) -> None:
        pen = QtGui.QPen(QtGui.QColor(0, 230, 120))
        pen.setWidth(max(int(self.image_size()[0] / 400), 3))
        pen.setStyle(QtCore.Qt.DashLine)
        item = self._scene.addRect(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1), pen)
        item.setZValue(20)
        self._box_items.append(item)

    def clear_annotations(self) -> None:
        for item in self._markers + self._box_items:
            self._scene.removeItem(item)
        self._markers = []
        self._box_items = []

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        if mode == "pan":
            self.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
        else:
            self.setDragMode(QtWidgets.QGraphicsView.NoDrag)

    # -- events -------------------------------------------------------
    def mousePressEvent(self, event):
        if self._mode == "pan":
            super().mousePressEvent(event)
            return
        pos = self.mapToScene(event.position().toPoint() if _PYSIDE6 else event.pos())
        w, h = self.image_size()
        if not (0 <= pos.x() < w and 0 <= pos.y() < h):
            return
        x = min(max(pos.x(), 0.0), w - 1)
        y = min(max(pos.y(), 0.0), h - 1)
        if self._mode == "pick":
            if event.button() == QtCore.Qt.LeftButton:
                self.sigPick.emit(x, y, bool(event.modifiers() & QtCore.Qt.ControlModifier))
            return
        if self._mode == "points" and event.button() == QtCore.Qt.LeftButton and event.modifiers() & QtCore.Qt.ShiftModifier:
            self.sigRemovePoint.emit(x, y)
            return
        if self._mode == "box" and event.button() == QtCore.Qt.LeftButton:
            self._drag_start = (x, y)
            pen = QtGui.QPen(QtGui.QColor(0, 230, 120))
            pen.setStyle(QtCore.Qt.DashLine)
            self._rubber = self._scene.addRect(x, y, 1, 1, pen)
            self._rubber.setZValue(30)
            return
        if event.button() == QtCore.Qt.LeftButton:
            self.sigPoint.emit(x, y, 1)
        elif event.button() == QtCore.Qt.RightButton:
            self.sigPoint.emit(x, y, 0)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._mode == "box" and self._drag_start is not None and self._rubber is not None:
            pos = self.mapToScene(event.position().toPoint() if _PYSIDE6 else event.pos())
            x1, y1 = self._drag_start
            self._rubber.setRect(min(x1, pos.x()), min(y1, pos.y()),
                                 abs(pos.x() - x1), abs(pos.y() - y1))
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._mode == "box" and self._drag_start is not None:
            pos = self.mapToScene(event.position().toPoint() if _PYSIDE6 else event.pos())
            x1, y1 = self._drag_start
            self._drag_start = None
            if self._rubber is not None:
                self._scene.removeItem(self._rubber)
                self._rubber = None
            if abs(pos.x() - x1) > 5 and abs(pos.y() - y1) > 5:
                self.sigBox.emit(x1, y1, pos.x(), pos.y())
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)


# --------------------------------------------------------------------------
# main panel
# --------------------------------------------------------------------------

class ObjectList(QtWidgets.QListWidget):
    """Read Ctrl on the mouse event, before Qt dispatches row-change signals."""
    ctrlPicked = QtCore.Signal(int)

    def mousePressEvent(self, event):
        item = self.itemAt(event.pos())
        if (item is not None and event.button() == QtCore.Qt.LeftButton
                and event.modifiers() & QtCore.Qt.ControlModifier):
            self.ctrlPicked.emit(int(item.data(QtCore.Qt.UserRole)))
            event.accept()
            return
        super().mousePressEvent(event)


class NSVFXPanel(QtWidgets.QWidget):
    def __init__(self, node_name: str, image_path: str, job: dict,
                 python_exe: str, backend: str, on_bake_done=None, parent=None, render_frame=None, refine_preview=None, prepare_bake=None):
        super().__init__(parent)
        self.node_name = node_name
        self.job = dict(job)
        self.python_exe = python_exe
        self.backend = backend
        self.on_bake_done = on_bake_done
        self.render_frame = render_frame
        self.refine_preview = refine_preview
        self.prepare_bake = prepare_bake
        self._frame_path = image_path
        self._refining = False
        self._det_bindings = {}
        self._det_preview_ids = {}
        self._preview_masks = {}
        self.current_frame = int(job.get("prompt_frame", job.get("first", 1)))
        self.objects, self.base_frame = load_selection(job["output_dir"], self.current_frame)
        self._editing_id = None
        self._dirty = False
        self._proposal_pending = False
        self._text_query_resolved = None
        query = str(job.get('text') or '').strip()
        if query and any(obj.get('search_query') == query for obj in self.objects):
            self._text_query_resolved = query
        self.current = {"points": [], "labels": [], "boxes": []}
        self._proc: QtCore.QProcess = None  # type: ignore

        engine_label = str(job.get("sam_engine") or "SAM2").upper()
        self.setWindowTitle(f"NSVFX — Selection Panel ({node_name}) — {engine_label}")
        self.resize(1400, 900)
        self.setStyleSheet("QWidget { background: #1e1e1e; color: #ddd; } "
                           "QPushButton { background: #2d2d2d; border: 1px solid #444; padding: 6px; } "
                           "QPushButton:hover { background: #3a3a3a; }")

        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(2, 2, 2, 2)
        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        root.addWidget(self.splitter)

        # left: frame view
        self.view = FrameView()
        self.view.set_image(image_path)
        self.splitter.addWidget(self.view)

        # right: controls
        side = QtWidgets.QVBoxLayout()
        side_widget = QtWidgets.QWidget()
        side_widget.setLayout(side)
        self.btn_dock_panel = QtWidgets.QPushButton('Dock as Nuke tab')
        self.btn_dock_panel.clicked.connect(self._dock_panel)
        side.addWidget(self.btn_dock_panel)
        yolo_label = Path(str(job.get("detect_model") or "Automatic")).name
        engine_note = QtWidgets.QLabel(f"SAM: {engine_label} | YOLO: {yolo_label}")
        engine_note.setToolTip("Models are fixed for this panel. Reopen to change them.\n"
                               + str(job.get("sam_checkpoint") or "Automatic model discovery"))
        side.addWidget(engine_note)
        side.addWidget(QtWidgets.QLabel('YOLO tracking assist: ' + str((job.get('tracking_assist') or {}).get('tracker') or 'Off')))
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(280)
        scroll.setWidget(side_widget)
        self.splitter.addWidget(scroll)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([950, 420])

        frame_row = QtWidgets.QHBoxLayout()
        frame_row.addWidget(QtWidgets.QLabel("Frame:"))
        self.frame_number = QtWidgets.QSpinBox()
        self.frame_number.setRange(int(job.get("first", 1)), int(job.get("last", self.current_frame)))
        self.frame_number.setValue(self.current_frame)
        frame_row.addWidget(self.frame_number)
        self.btn_load_frame = QtWidgets.QPushButton("Load frame")
        self.btn_load_frame.clicked.connect(self._load_frame)
        frame_row.addWidget(self.btn_load_frame)
        side.addLayout(frame_row)

        side.addWidget(QtWidgets.QLabel("Pick: click one object | Ctrl + click: add / remove"))
        mode_row = QtWidgets.QHBoxLayout()
        self.btn_pick = QtWidgets.QPushButton("Pick")
        self.btn_pick.setCheckable(True)
        self.btn_pick.setChecked(True)
        self.btn_pick.clicked.connect(lambda: self._set_mode("pick"))
        self.btn_points = QtWidgets.QPushButton("Points")
        self.btn_box = QtWidgets.QPushButton("Box")
        self.btn_pan = QtWidgets.QPushButton("Pan")
        self.btn_points.setCheckable(True); self.btn_box.setCheckable(True); self.btn_pan.setCheckable(True)
        self.btn_points.setChecked(False)
        self.btn_points.clicked.connect(lambda: self._set_mode("points"))
        self.btn_points.setToolTip("Left click: foreground. Right click: background. Shift+click a point to remove it.")
        self.btn_box.clicked.connect(lambda: self._set_mode("box"))
        self.btn_pan.clicked.connect(lambda: self._set_mode("pan"))
        for b in (self.btn_pick, self.btn_points, self.btn_box, self.btn_pan):
            mode_row.addWidget(b)
        side.addLayout(mode_row)

        side.addWidget(QtWidgets.QLabel("Current object name:"))
        self.obj_name = QtWidgets.QLineEdit("object_1")
        side.addWidget(self.obj_name)

        self.btn_new_obj = QtWidgets.QPushButton("Save reference / correction for this object")
        self.btn_new_obj.clicked.connect(self._commit_object)
        side.addWidget(self.btn_new_obj)
        self.btn_another = QtWidgets.QPushButton("Start another object")
        self.btn_another.clicked.connect(self._new_object)
        side.addWidget(self.btn_another)

        side.addWidget(QtWidgets.QLabel("Saved objects — check to include in Bake / Crypto:"))
        self.obj_list = ObjectList()
        self.obj_list.setToolTip("Checkbox = include in Bake / Cryptomatte. Click a name to edit its reference without clearing the other checkboxes. Ctrl + click toggles inclusion.")
        self.obj_list.currentRowChanged.connect(self._select_object)
        self.obj_list.ctrlPicked.connect(lambda oid: self._choose_id(oid, True))
        self.obj_list.itemChanged.connect(self._object_inclusion_changed)
        side.addWidget(self.obj_list, 1)
        inclusion_row = QtWidgets.QHBoxLayout()
        self.btn_select_all = QtWidgets.QPushButton("Select all")
        self.btn_select_none = QtWidgets.QPushButton("Clear selection")
        self.btn_select_all.clicked.connect(lambda: self._set_all_included(True))
        self.btn_select_none.clicked.connect(lambda: self._set_all_included(False))
        inclusion_row.addWidget(self.btn_select_all)
        inclusion_row.addWidget(self.btn_select_none)
        side.addLayout(inclusion_row)
        self.inclusion_count = QtWidgets.QLabel()
        side.addWidget(self.inclusion_count)

        btn_row = QtWidgets.QHBoxLayout()
        self.btn_del = QtWidgets.QPushButton("Delete selected")
        self.btn_del.clicked.connect(self._delete_selected)
        self.btn_clear = QtWidgets.QPushButton("Clear current clicks")
        self.btn_clear.clicked.connect(self._clear_current)
        btn_row.addWidget(self.btn_del)
        btn_row.addWidget(self.btn_clear)
        side.addLayout(btn_row)
        self.btn_remove_reference = QtWidgets.QPushButton("Remove this frame's reference")
        self.btn_remove_reference.clicked.connect(self._remove_reference)
        side.addWidget(self.btn_remove_reference)

        side.addWidget(QtWidgets.QLabel("Find all matching text (optional):"))
        self.text_prompt = QtWidgets.QLineEdit(str(job.get("text") or ""))
        self.text_prompt.setPlaceholderText("person, rifle, cup … — Scan scene")
        self.text_prompt.setToolTip('Text searches all matching instances. After Scan, use checkboxes to choose the export. Clear text for manual-only picking. Unsupported categories require Points / Box.')
        side.addWidget(self.text_prompt)

        # --- YOLO auto-detect (precise object boxes, ONYX-style)
        det_row = QtWidgets.QHBoxLayout()
        self.btn_detect = QtWidgets.QPushButton("1. Scan scene")
        self.btn_detect.clicked.connect(self._run_detect)
        det_row.addWidget(self.btn_detect)
        det_row.addWidget(QtWidgets.QLabel("min conf"))
        self.det_conf = QtWidgets.QDoubleSpinBox()
        self.det_conf.setRange(0.05, 0.9)
        self.det_conf.setSingleStep(0.05)
        self.det_conf.setValue(0.25)
        det_row.addWidget(self.det_conf)
        side.addLayout(det_row)
        self.chk_sahi = QtWidgets.QCheckBox('Small / distant objects (SAHI)')
        self.chk_sahi.setChecked(bool((job.get('detect_sahi') or {}).get('enabled')))
        self.chk_sahi.setToolTip('Overlapping tiles plus full-frame detection; slower. Uses the existing YOLO model. Does not repair SAM tracking or ViTMatte edges.')
        side.addWidget(self.chk_sahi)

        self.det_list = QtWidgets.QListWidget()
        self.det_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.det_list.setToolTip('Ctrl + click: separate rows. Shift + click: a range. Add selected objects adds the whole selection.')
        self.det_list.setMaximumHeight(110)
        side.addWidget(self.det_list)
        self.btn_use_det = QtWidgets.QPushButton("Add selected objects")
        self.btn_use_det.setToolTip('Add to Bake / Crypto without clearing the other objects. Adding the same detection again keeps it included.')
        self.btn_use_det.clicked.connect(self._use_selected_detection)
        side.addWidget(self.btn_use_det)
        self.btn_add_all_det = QtWidgets.QPushButton('Add all detected')
        self.btn_add_all_det.clicked.connect(lambda: self._add_detection_rows(range(len(self._detections))))
        side.addWidget(self.btn_add_all_det)
        self._detections: list = []

        self.review_label = QtWidgets.QLabel('YOLO review is available after Bake')
        self.review_label.setWordWrap(True)
        side.addWidget(self.review_label)
        self.review_list = QtWidgets.QListWidget()
        self.review_list.setMaximumHeight(95)
        side.addWidget(self.review_list)
        self.btn_review = QtWidgets.QPushButton('Review selected frame / suggested correction')
        self.btn_review.setEnabled(False)
        self.btn_review.clicked.connect(self._load_assist_review)
        side.addWidget(self.btn_review)
        self.btn_assist_video = QtWidgets.QPushButton('Open YOLO box tracking preview')
        self.btn_assist_video.setEnabled(False)
        self.btn_assist_video.clicked.connect(self._open_assist_video)
        side.addWidget(self.btn_assist_video)
        self._assist_video = None

        self.chk_pose = QtWidgets.QCheckBox("Pose pass (skeleton + keypoints)")
        from nsvfx_config import machine_config, find_model
        if machine_config().get('portable') and not find_model('pose_model'):
            self.chk_pose.hide()
        self.chk_live = QtWidgets.QCheckBox("Auto preview after corrections")
        self.chk_live.setChecked(False)  # opt-in — auto preview can cascade into huge blobs on hard shots
        side.addWidget(self.chk_live)
        self.chk_refine_preview = QtWidgets.QCheckBox("ViTMatte edges in Preview")
        self.chk_refine_preview.setChecked(refine_preview is not None)
        self.chk_refine_preview.setEnabled(refine_preview is not None)
        self.chk_refine_preview.setToolTip("Uses the Nuke node's Edge Refine settings. Large-model / full-resolution inference can take longer.")
        side.addWidget(self.chk_refine_preview)
        self.chk_alpha = QtWidgets.QCheckBox("Show alpha (white / black)")
        self.chk_alpha.toggled.connect(self.view.set_alpha_only)
        side.addWidget(self.chk_alpha)
        side.addWidget(self.chk_pose)

        self._live_timer = QtCore.QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.timeout.connect(self._auto_preview)

        self.btn_preview = QtWidgets.QPushButton("👁 Preview (single frame)")
        self.btn_preview.setStyleSheet("QPushButton { background: #1b4d2e; }")
        self.btn_preview.clicked.connect(self._run_preview)
        side.addWidget(self.btn_preview)

        self.chk_export_exr = QtWidgets.QCheckBox('Export EXR / Cryptomatte after Bake (slower)')
        self.chk_export_exr.setChecked(bool(job.get('export_exr', False)))
        self.chk_export_exr.setToolTip('Off: skip all EXR rendering and packing. You can export this Bake later from the Nuke node.')
        side.addWidget(self.chk_export_exr)
        from nsvfx_config import matte_only
        if matte_only():
            self.chk_export_exr.setChecked(False)
            self.chk_export_exr.hide()
            self.chk_pose.setChecked(False)
            self.chk_pose.hide()
        self.btn_bake = QtWidgets.QPushButton("🚀 BAKE (all frames)")
        self.btn_bake.setStyleSheet("QPushButton { background: #14663a; font-weight: bold; padding: 10px; }")
        self.btn_bake.clicked.connect(self._run_bake)
        side.addWidget(self.btn_bake)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setValue(0)
        side.addWidget(self.progress)
        self.status = QtWidgets.QLabel("Scan, click an object, or Ctrl + click several, then Preview / Bake")
        self.status.setWordWrap(True)
        side.addWidget(self.status)

        self.view.sigPoint.connect(self._on_point)
        self.view.sigRemovePoint.connect(self._remove_point)
        self.view.sigBox.connect(self._on_box)
        self.view.sigPick.connect(self._pick_object)
        self._refresh_objects()
        if self.objects:
            self.obj_list.setCurrentRow(0)
        QtCore.QTimer.singleShot(300, self._initial_scan)
        try:
            report = json.loads((Path(self.job['output_dir']) / 'nsvfx_report.json').read_text(encoding='utf-8'))
            assist = report.get('tracking_assist') or {}
            if ((report.get('sam') or {}).get('engine') == self.job.get('sam_engine')
                    and assist.get('tracker') == (self.job.get('tracking_assist') or {}).get('tracker')
                    and assist.get('detect_model') == self.job.get('detect_model')):
                self._set_assist_review(report)
        except (OSError, ValueError):
            pass

    def _set_assist_review(self, result):
        assist = result.get('tracking_assist') or {}
        self.review_list.clear()
        proposals = {(p['obj_id'], p['frame']): p for p in assist.get('proposals', [])}
        rows = {(r['obj_id'], r['frame']): r for r in assist.get('review_items', [])}
        rows.update(proposals)
        for key, row in sorted(rows.items(), key=lambda item: (item[0][1], item[0][0])):
            name = next((o['name'] for o in self.objects if int(o['obj_id']) == int(row['obj_id'])), str(row['obj_id']))
            suffix = 'suggested mask — verify target' if row.get('mask_png') else 'check tracking'
            item = QtWidgets.QListWidgetItem(f"Frame {row['frame']} · {name} · {suffix}")
            item.setData(QtCore.Qt.UserRole, row)
            item.setToolTip(str(row.get('reason') or ''))
            self.review_list.addItem(item)
        if rows:
            self.review_list.setCurrentRow(0)
        self.btn_review.setEnabled(bool(rows))
        self._assist_video = assist.get('preview_mp4')
        self.btn_assist_video.setEnabled(bool(self._assist_video and Path(self._assist_video).is_file()))
        if assist.get('enabled'):
            unbound = len(assist.get('unbound') or {})
            self.review_label.setText(f"YOLO review: {len(assist.get('review_frames') or [])} frame(s) flagged; {unbound} object(s) not matched confidently. Suggestions need your review.")
        elif assist.get('error'):
            self.review_label.setText('YOLO assist failed; SAM output was kept. ' + str(assist['error']))
        else:
            self.review_label.setText(str(assist.get('reason') or 'YOLO tracking assist is Off'))

    def _open_assist_video(self):
        if self._assist_video and Path(self._assist_video).is_file():
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self._assist_video))

    def _load_assist_review(self):
        if self._proc is not None or self._refining:
            return
        if self._dirty:
            self.status.setText('Save or clear current edits before reviewing another frame')
            return
        item = self.review_list.currentItem()
        row = item.data(QtCore.Qt.UserRole) if item is not None else None
        if not row:
            return
        obj = next((o for o in self.objects if int(o['obj_id']) == int(row['obj_id'])), None)
        if obj is None:
            self.status.setText('This object was removed. Bake again to update the review list.')
            return
        number = int(row['frame'])
        if not int(self.job.get('first', number)) <= number <= int(self.job.get('last', number)):
            self.status.setText('This review frame is outside the current range. Bake again.')
            return
        self._editing_id = int(obj['obj_id'])
        self.frame_number.setValue(number)
        self._load_frame()
        if self.current_frame != number:
            return
        self.obj_name.setText(obj['name'])
        candidate = row.get('mask_png')
        if not candidate or not Path(candidate).is_file():
            self.status.setText(f"Frame {number}: check {obj['name']}. Add a point / box correction, then Save reference.")
            return
        import shutil, uuid
        assets = Path(self.job['output_dir']) / 'selection_masks'
        assets.mkdir(parents=True, exist_ok=True)
        stable = assets / f"review_object_{obj['obj_id']}_frame_{number}_{uuid.uuid4().hex[:10]}.png"
        shutil.copy2(candidate, stable)
        self.current = {'points': [], 'labels': [], 'boxes': [], 'mask_png': str(stable)}
        self.view.clear_annotations()
        self.view.set_overlay_mask(str(stable))
        self._dirty = True
        self._proposal_pending = True
        self.status.setText(f"Suggested mask for {obj['name']} — verify the SAME target, then Save reference and Bake. Not saved yet.")

    # -- selection state ----------------------------------------------
    def _set_mode(self, mode: str) -> None:
        self.view.set_mode(mode)
        self.btn_points.setChecked(mode == "points")
        self.btn_box.setChecked(mode == "box")
        self.btn_pan.setChecked(mode == "pan")
        self.btn_pick.setChecked(mode == "pick")

    def _initial_scan(self):
        if not self.objects and not self._dirty and self._proc is None:
            self._run_detect()
        else:
            self._show_instance_layers()

    def _show_instance_layers(self):
        layers = []
        by_id = {obj['obj_id']: obj for obj in self.objects}
        next_id = max(by_id, default=0) + 1
        for index, det in enumerate(self._detections):
            oid = self._det_bindings.get(index, self._det_preview_ids.get(index, next_id + index))
            obj = by_id.get(oid)
            if obj is not None and not obj.get('enabled', True):
                continue
            x1, y1, x2, y2 = det["box"]
            layers.append({"key": ("det", index), "oid": oid,
                           "mask_png": self._preview_masks.get(oid) or det.get("mask_png"), "selected": bool(obj and obj.get("enabled", True)),
                           "area": max(1, (x2-x1)*(y2-y1))})
        if self._detections:
            self.view.set_pick_layers(layers)
            return
        baked_objects = None
        for obj in self.objects:
            if not obj.get('enabled', True):
                continue
            ref = references(obj, self.base_frame).get(self.current_frame, {})
            mask = self._preview_masks.get(obj['obj_id']) or (ref.get('mask_png') if not ref.get('sam_refine') else None)
            if not mask:
                if baked_objects is None:
                    try:
                        report = json.loads((Path(self.job['output_dir']) / 'nsvfx_report.json').read_text(encoding='utf-8'))
                        baked_objects = report.get('objects') or {}
                    except (OSError, ValueError):
                        baked_objects = {}
                try:
                    pattern = baked_objects[str(obj['obj_id'])]['pattern']
                    cached = pattern.replace('####', f'{self.current_frame:04d}')
                    mask = cached if Path(cached).is_file() else None
                except KeyError:
                    pass
            mask = mask or ref.get('mask_png')
            if mask and Path(mask).is_file():
                layer = {"key": ("obj", obj['obj_id']), "oid": obj['obj_id'], "mask_png": mask, "selected": True}
                if ref.get('detection_box'):
                    x1, y1, x2, y2 = ref['detection_box']
                    layer['area'] = max(1, (x2-x1)*(y2-y1))
                layers.append(layer)
        self.view.set_pick_layers(layers)

    def _choose_id(self, oid, additive):
        if self._dirty:
            self.status.setText("Save or clear the correction before changing the selection")
            return
        for obj in self.objects:
            was = obj.get('enabled', True)
            obj['enabled'] = (not was if obj['obj_id'] == oid else was) if additive else obj['obj_id'] == oid
        self._editing_id = oid
        if getattr(self, '_bulk_adding', False):
            return
        self.view.clear_overlay()
        self._persist()
        self._refresh_objects()
        selected = next((o for o in self.objects if o['obj_id'] == oid), None)
        if selected:
            self.obj_name.setText(selected['name'])
            self._restore_reference(selected)
        self._show_instance_layers()
        count = sum(o.get('enabled', True) for o in self.objects)
        self.status.setText(f"{count} object(s) included in Bake / Crypto — checkboxes or Ctrl + click to add / remove")
        if count and (self.chk_live.isChecked() or self.chk_refine_preview.isChecked()):
            self._live_timer.start(500)

    def _object_inclusion_changed(self, item):
        if self._dirty or self._proc is not None or self._refining:
            self._refresh_objects()
            self.status.setText('Save or clear edits and wait for the current operation before changing inclusion')
            return
        oid = int(item.data(QtCore.Qt.UserRole))
        obj = next((o for o in self.objects if int(o['obj_id']) == oid), None)
        if obj is not None:
            obj['enabled'] = item.checkState() == QtCore.Qt.Checked
            self._inclusion_updated()

    def _set_all_included(self, enabled):
        if self._dirty or self._proc is not None or self._refining:
            self.status.setText('Save or clear edits and wait for the current operation before changing inclusion')
            return
        for obj in self.objects:
            obj['enabled'] = bool(enabled)
        self._inclusion_updated()

    def _inclusion_updated(self):
        self._live_timer.stop()
        self.view.clear_overlay()
        self._persist()
        self._refresh_objects()
        self._show_instance_layers()
        count = sum(o.get('enabled', True) for o in self.objects)
        self.status.setText(f'{count} object(s) included in Bake / Crypto — click Preview or BAKE')
        if count and self.chk_live.isChecked():
            self._live_timer.start(700)

    def _pick_object(self, x, y, additive):
        if self._proc is not None or self._dirty:
            if self._dirty:
                self.status.setText("Save or clear the correction before picking another object")
            return
        key = self.view.pick_key(x, y)
        if key is None:
            self.status.setText("No detected object here. Use Points / Box for a missed object.")
            return
        if key[0] == 'obj':
            self._choose_id(key[1], additive)
        else:
            self._pick_detection(key[1], additive)

    def _pick_detection(self, row, additive):
        if self._dirty:
            self.status.setText("Save or clear the correction before picking another object")
            return
        if self._det_bindings.get(row) not in [o['obj_id'] for o in self.objects]:
            import shutil, uuid
            det = self._detections[row]
            if not det.get('mask_png') or not Path(det['mask_png']).is_file():
                self.status.setText("This detection has no mask. Use Points / Box instead.")
                return
            idx = self._det_preview_ids.get(row, max([o['obj_id'] for o in self.objects] + [0]) + 1)
            if idx in [o['obj_id'] for o in self.objects]:
                idx = max([o['obj_id'] for o in self.objects] + list(self._det_preview_ids.values()) + [0]) + 1
                self._det_preview_ids[row] = idx
            assets = Path(self.job['output_dir']) / 'selection_masks'
            assets.mkdir(parents=True, exist_ok=True)
            stable = assets / f'object_{idx}_frame_{self.current_frame}_{uuid.uuid4().hex[:10]}.png'
            shutil.copy2(det['mask_png'], stable)
            obj = {'obj_id': idx, 'name': f"{det['label']}_{idx}", 'enabled': False}
            obj['crypto_name'] = crypto_name(obj)
            obj = save_reference(obj, self.current_frame,
                                 {'mask_png': str(stable), 'points': [], 'labels': [], 'boxes': [],
                                  'sam_refine': det.get('sam_refine', True), 'detection_box': det['box'], 'detection_label': det['label'],
                                  'exclude_boxes': [d['box'] for i, d in enumerate(self._detections) if i != row],
                                  'exclude_masks': [d['mask_png'] for i, d in enumerate(self._detections) if i != row and d['label'] == det['label'] and d.get('mask_png')]}, self.base_frame)
            self.objects.append(obj)
            self._det_bindings[row] = idx
        self._choose_id(self._det_bindings[row], additive)

    def _on_point(self, x: float, y: float, label: int) -> None:
        if self._proc is not None:
            return
        self._dirty = True
        self.current["points"].append([round(x, 1), round(y, 1)])
        self.current["labels"].append(label)
        self.view.add_marker(x, y, label)
        self.status.setText(f"{'Positive' if label == 1 else 'Negative'} point at ({int(x)}, {int(y)})")
        self._schedule_live()

    def _remove_point(self, x: float, y: float) -> None:
        points = self.current["points"]
        if self.busy() or not points:
            return
        index = min(range(len(points)), key=lambda i: (points[i][0]-x)**2 + (points[i][1]-y)**2)
        px, py = points[index]
        width, _ = self.view.image_size()
        if (px-x)**2 + (py-y)**2 > (2 * max(width / 300, 6))**2:
            return
        points.pop(index)
        self.current["labels"].pop(index)
        self._dirty = True
        self.view.clear_annotations()
        for point, label in zip(points, self.current["labels"]):
            self.view.add_marker(*point, label)
        for box in self.current["boxes"]:
            self.view.add_box_rect(*box)
        self.status.setText(f"Removed point at ({round(px)}, {round(py)}). Save reference to keep the edit.")
        self._schedule_live()

    def _on_box(self, x1, y1, x2, y2) -> None:
        if self._proc is not None:
            return
        self._dirty = True
        for key in GEOMETRY:
            if key not in ('points', 'labels', 'boxes'):
                self.current.pop(key, None)
        self.current['boxes'] = [[round(min(x1, x2), 1), round(min(y1, y2), 1),
                                 round(max(x1, x2), 1), round(max(y1, y2), 1)]]
        self.view.clear_annotations()
        for point, label in zip(self.current['points'], self.current['labels']):
            self.view.add_marker(*point, label)
        self.view.add_box_rect(x1, y1, x2, y2)
        self.status.setText("Object box replaced — add points to refine this object")
        self._schedule_live()

    # -- live red overlay -----------------------------------------------
    def _schedule_live(self) -> None:
        if self.chk_live.isChecked():
            self._live_timer.start(700)  # debounce — wait for more clicks

    def _auto_preview(self) -> None:
        if self._proc is not None:
            return  # something is already running — skip silently
        if QtWidgets.QApplication.keyboardModifiers() & QtCore.Qt.ControlModifier:
            self._live_timer.start(250)
            return  # let the artist finish a Ctrl multi-pick before inference
        if self._collect_objects():
            self._run_preview()

    def _commit_object(self) -> None:
        if not self.current["points"] and not self.current["boxes"] and not self.current.get("mask_png"):
            self.status.setText("Add a point or a box first")
            return
        objects = self._collect_objects()
        self.objects = objects
        self._editing_id = objects[-1]["obj_id"] if self._editing_id is None else self._editing_id
        self._dirty = False
        self._persist()
        self._proposal_pending = False
        self._refresh_objects()
        self._show_instance_layers()
        self.status.setText(f"Reference saved on frame {self.current_frame} — same object ID {self._editing_id}")
        self._schedule_live()

    def _persist(self):
        write_selection(self.job["output_dir"], self.objects, self.base_frame)

    def _refresh_objects(self):
        self.obj_list.blockSignals(True)
        # Keep clicked items alive while Qt is dispatching checkbox signals.
        if (self.obj_list.count() != len(self.objects)
                or any(self.obj_list.item(i).data(QtCore.Qt.UserRole) != int(obj['obj_id'])
                       for i, obj in enumerate(self.objects))):
            self.obj_list.clear()
            for obj in self.objects:
                self.obj_list.addItem('')
        for index, obj in enumerate(self.objects):
            frames = sorted(references(obj, self.base_frame))
            item = self.obj_list.item(index)
            item.setText(f"{obj['name']} [ID {obj['obj_id']}] — refs: {', '.join(map(str, frames))}")
            item.setData(QtCore.Qt.UserRole, int(obj['obj_id']))
            item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.Checked if obj.get('enabled', True) else QtCore.Qt.Unchecked)
            item.setForeground(self.view.brush_for(obj['obj_id']))
            if obj["obj_id"] == self._editing_id:
                self.obj_list.setCurrentRow(index)
        self.obj_list.blockSignals(False)
        count = sum(o.get('enabled', True) for o in self.objects)
        self.inclusion_count.setText(f'{count} / {len(self.objects)} objects included in Bake / Crypto')

    def _select_object(self, row):
        if self._dirty:
            self._refresh_objects()
            self.status.setText("Save the current reference or clear edits before switching objects")
            return
        if 0 <= row < len(self.objects):
            obj = self.objects[row]
            self._editing_id = obj["obj_id"]
            self.obj_name.setText(obj["name"])
            self._restore_reference(obj)

    def _restore_reference(self, obj):
        import copy
        ref = references(obj, self.base_frame).get(self.current_frame, {})
        self.current = {"points": [], "labels": [], "boxes": []}
        self.current.update({key: copy.deepcopy(ref[key]) for key in GEOMETRY if key in ref})
        self.view.clear_annotations()
        self.view.clear_overlay()
        for point, label in zip(self.current["points"], self.current["labels"]):
            self.view.add_marker(*point, label)
        for box in self.current["boxes"]:
            self.view.add_box_rect(*box)

    def _new_object(self):
        if self._dirty:
            self.status.setText("Save the current reference or clear edits first")
            return
        self._editing_id = None
        self.obj_list.setCurrentRow(-1)
        self._clear_current()
        self.obj_name.setText(f"object_{max([o['obj_id'] for o in self.objects] + [0]) + 1}")

    def _load_frame(self):
        if self._dirty:
            self.status.setText("Save the reference or clear edits before changing frames")
            return
        if self.render_frame is None:
            self.status.setText("Reopen the panel from the updated NSVFX node")
            return
        number = self.frame_number.value()
        try:
            path = self.render_frame(number)
            self.view.set_image(path)
            self._frame_path = path
        except Exception as exc:
            self.status.setText(f"Cannot load frame: {exc}")
            return
        self.current_frame = number
        self._detections = []
        self._det_bindings = {}
        self._det_preview_ids = {}
        self._preview_masks = {}
        self.det_list.clear()
        obj = next((o for o in self.objects if o["obj_id"] == self._editing_id), {})
        self._restore_reference(obj)
        self.status.setText(f"Frame {number} — click the SAME person, then Save reference")
        self._show_instance_layers()

    def _remove_reference(self):
        obj = next((o for o in self.objects if o["obj_id"] == self._editing_id), None)
        if obj is None:
            return
        frames = references(obj, self.base_frame)
        if self.current_frame not in frames:
            return
        if len(frames) <= 1:
            self.status.setText("Keep at least one reference; use Delete selected to remove the object")
            return
        del frames[self.current_frame]
        clean = {k: v for k, v in obj.items() if k not in GEOMETRY + ("prompt_frame", "keyframes")}
        clean["keyframes"] = [frames[f] for f in sorted(frames)]
        self.objects[self.objects.index(obj)] = clean
        self._clear_current()
        self._persist()
        self._refresh_objects()

    def _delete_selected(self) -> None:
        row = self.obj_list.currentRow()
        if 0 <= row < len(self.objects):
            del self.objects[row]
            self.obj_list.takeItem(row)
            self._editing_id = None
            self._clear_current()
            self._persist()
            self._refresh_objects()

    def _clear_current(self) -> None:
        self._proposal_pending = False
        self._dirty = False
        self.current = {"points": [], "labels": [], "boxes": []}
        self.view.clear_annotations()
        self.view.clear_overlay()

    # -- backend runs --------------------------------------------------
    def _collect_objects(self) -> list:
        import copy
        objects = copy.deepcopy(self.objects)
        if self.current["points"] or self.current["boxes"] or self.current.get("mask_png"):
            obj = next((o for o in objects if o["obj_id"] == self._editing_id), None)
            if obj is None:
                idx = max([o["obj_id"] for o in objects] + [0]) + 1
                obj = {"obj_id": idx, "name": self.obj_name.text().strip() or f"object_{idx}"}
                objects.append(obj)
            obj.update(save_reference(obj, self.current_frame, self.current, self.base_frame))
            # save_reference canonicalizes legacy root-level geometry.
            for key in GEOMETRY + ("prompt_frame",):
                obj.pop(key, None)
            obj["name"] = self.obj_name.text().strip() or obj["name"]
            obj.setdefault('crypto_name', crypto_name(obj))
            obj.setdefault('enabled', True)
        elif not objects and self.text_prompt.text().strip():
            objects.append({"obj_id": 1, "name": self.text_prompt.text().strip().replace(" ", "_"),
                            "text": self.text_prompt.text().strip()})
        return objects

    def _dock_panel(self):
        import nsvfx_dock
        nsvfx_dock.dock_widget(self)

    def busy(self):
        return self._proc is not None or self._refining

    def save_pending_reference(self):
        self._live_timer.stop()
        if self._dirty:
            self._commit_object()
            self._live_timer.stop()
        return not self._dirty

    def _write_job(self, mode: str) -> Path:
        job = dict(self.job)
        if hasattr(self, 'chk_export_exr'):
            job['export_exr'] = self.chk_export_exr.isChecked()
            job['cryptomatte'] = bool(job['export_exr'] and not job.get('refined_crypto_requested'))
        if hasattr(self, 'chk_sahi'):
            job['detect_sahi'] = dict(job.get('detect_sahi') or {}, enabled=self.chk_sahi.isChecked())
        job["mode"] = mode
        job["objects"] = self._collect_objects()
        job['selection_explicit'] = True
        job["prompt_frame"] = self.base_frame
        job["text"] = self.text_prompt.text().strip()
        job['text_search'] = bool(job['text'] and job['text'] != getattr(self, '_text_query_resolved', None))
        # Edge refinement lives in Nuke (Hybrid ViTMatte) — backend refine off.
        job.setdefault("refine", {})["enabled"] = False
        job["temporal"] = dict(job.get("temporal") or {"enabled": True, "strength": 0.25})
        if self.chk_pose.isChecked():
            job["pose"] = {"enabled": True}
        out_dir = Path(str(job["output_dir"]))
        out_dir.mkdir(parents=True, exist_ok=True)
        if mode == "preview":
            if getattr(self, '_frame_path', None):
                job['input'] = self._frame_path
                job['detect_display_plate'] = True
            job["output_dir"] = str(out_dir / "_panel")
            job["prompt_frame"] = self.current_frame
            ready = []
            for selected in ([] if job['text_search'] else job['objects']):
                if not selected.get('enabled', True):
                    continue
                ref = references(selected, self.base_frame).get(self.current_frame)
                if ref is None:
                    try:
                        report = json.loads((out_dir / 'nsvfx_report.json').read_text(encoding='utf-8'))
                        cached = report['objects'][str(selected['obj_id'])]['pattern'].replace('####', f'{self.current_frame:04d}')
                        if Path(cached).is_file():
                            ref = {'mask_png': cached}
                    except (OSError, KeyError, ValueError):
                        pass
                if ref is not None:
                    ready.append(dict(ref, obj_id=selected['obj_id'], name=selected['name']))
                elif selected.get('text'):
                    ready.append(selected)
                else:
                    raise ValueError(f"Add a reference for {selected['name']} on this frame, or load a baked frame")
            if job['text_search']:
                ready = job['objects']
            if not ready and not job['text_search']:
                raise ValueError('Pick at least one object first')
            job['objects'] = ready
        # persist the selection so the group's Bake button can reuse it
        if mode == "bake":
            self.objects = job["objects"]
            if self._editing_id is None and (self.current["points"] or self.current["boxes"] or self.current.get("mask_png")):
                self._editing_id = self.objects[-1]["obj_id"]
            self._dirty = False
            self._persist()
            self._refresh_objects()
            job['objects'] = [o for o in job['objects'] if o.get('enabled', True)]
            if getattr(self, 'prepare_bake', None) is not None:
                self.setEnabled(False)
                try:
                    self.status.setText('Preparing plate frames at the connected input size...')
                    QtWidgets.QApplication.processEvents()
                    job = self.prepare_bake(job)
                finally:
                    self.setEnabled(True)
        job_path = out_dir / ("nsvfx_panel_preview.json" if mode == "preview" else "nsvfx_panel_bake.json")
        from nsvfx_config import restrict_job
        job = restrict_job(job)
        job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        return job_path

    def _run_preview(self) -> None:
        if not self._collect_objects() and not self.text_prompt.text().strip():
            self.status.setText("Add a click/box or a text prompt first")
            return
        try:
            self._start_process(self._write_job("preview"), "preview")
        except ValueError as exc:
            self.status.setText(str(exc))

    def _run_bake(self) -> None:
        if getattr(self, '_proposal_pending', False):
            self.status.setText('Verify the suggested target, then Save reference to accept it, or Clear current clicks to discard it.')
            return
        if (not any(o.get('enabled', True) for o in self._collect_objects())
                and not (self.text_prompt.text().strip() and self.text_prompt.text().strip() != getattr(self, '_text_query_resolved', None))):
            self.status.setText("Add a click/box or a text prompt first")
            return
        try:
            self._start_process(self._write_job("bake"), "bake")
        except (ValueError, OSError, RuntimeError) as exc:
            self.status.setText(f'Could not prepare Bake: {exc}')

    # -- YOLO auto-detect ----------------------------------------------
    def _run_detect(self) -> None:
        if self._dirty:
            self.status.setText('Save or clear current corrections before starting a new search')
            return
        job = dict(self.job)
        job['input'] = self._frame_path
        job['detect_display_plate'] = True
        job['text'] = self.text_prompt.text().strip()
        job['text_search'] = bool(job['text'])
        job["mode"] = "detect"
        job["prompt_frame"] = self.current_frame
        job["detect_conf"] = float(self.det_conf.value())
        job['detect_sahi'] = dict(job.get('detect_sahi') or {}, enabled=self.chk_sahi.isChecked())
        out_dir = Path(str(job["output_dir"]))
        out_dir.mkdir(parents=True, exist_ok=True)
        job["output_dir"] = str(out_dir / "_panel")
        job_path = out_dir / "nsvfx_panel_detect.json"
        job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        self._start_process(job_path, "detect")

    def _use_selected_detection(self) -> None:
        rows = [self.det_list.row(item) for item in self.det_list.selectedItems()]
        if not rows and 0 <= self.det_list.currentRow() < len(self._detections):
            rows = [self.det_list.currentRow()]
        if not rows:
            self.status.setText("Pick a detection from the list first")
            return
        self._add_detection_rows(rows)

    def _add_detection_rows(self, rows):
        if self._dirty or self._proc is not None or self._refining:
            self.status.setText('Save or clear corrections and wait for the current operation before adding objects')
            return
        self._bulk_adding = True
        try:
            for row in sorted(set(rows)):
                if not 0 <= row < len(self._detections):
                    continue
                obj = next((o for o in self.objects if o['obj_id'] == self._det_bindings.get(row)), None)
                if obj is not None and obj.get('enabled', True):
                    self._editing_id = obj['obj_id']
                    continue
                self._pick_detection(row, True)
        finally:
            self._bulk_adding = False
        self._inclusion_updated()
        selected = next((o for o in self.objects if o['obj_id'] == self._editing_id), None)
        if selected is not None:
            self.obj_name.setText(selected['name'])
            self._restore_reference(selected)

    def _on_detect_done(self, result: dict) -> None:
        self._preview_masks.clear()
        self.view.clear_overlay()
        self.view.clear_annotations()
        self._det_bindings = {}
        self._detections = list(result.get("detections") or [])
        first_id = max([int(o['obj_id']) for o in self.objects] + [0]) + 1
        self._det_preview_ids = {i: first_id + i for i in range(len(self._detections))}
        search = result.get('text_search') or {}
        if search and self._detections:
            from nsvfx_text import merge_detections
            self.objects, self._det_bindings = merge_detections(
                self.objects, self._detections, self.current_frame, self.base_frame, query=search['query'])
            for obj in self.objects:
                if obj['obj_id'] in self._det_bindings.values():
                    obj['search_query'] = search['query']
            self._det_preview_ids.update(self._det_bindings)
            self._text_query_resolved = search['query']
            self._editing_id = next(iter(self._det_bindings.values()))
            self._dirty = False
            selected = next(obj for obj in self.objects if obj['obj_id'] == self._editing_id)
            self.obj_name.setText(selected['name'])
            self._restore_reference(selected)
            self._persist()
            self._refresh_objects()
        self.det_list.clear()
        for det in self._detections:
            self.det_list.addItem(f"{det['label']}  ({det['conf']:.2f})")
        self._set_mode('pick')
        self._show_instance_layers()
        n = len(self._detections)
        self.status.setText(f"{n} object(s) found — click to pick, Ctrl + click for multiple" if n
                            else "No objects detected — lower 'min conf' or click manually")
        if (result.get('sahi') or {}).get('enabled'):
            self.status.setText(f'SAHI: {n} proposals — inspect partial objects / duplicates before adding to Bake / Crypto')
        if search:
            engine = result.get('detect_engine', 'YOLO')
            count = sum(obj.get('enabled', True) for obj in self.objects)
            removed = int(result.get('duplicates_removed') or 0)
            note = f' · {removed} duplicate proposals removed' if removed else ''
            self.status.setText(f"{engine}: {n} matches · {count} selected{note} — verify before Bake")

    def _start_process(self, job_path: Path, mode: str) -> None:
        if self._proc is not None:
            self.status.setText("A process is already running — please wait")
            return
        self.btn_preview.setEnabled(False)
        self.btn_bake.setEnabled(False)
        self.btn_detect.setEnabled(False)
        self.btn_review.setEnabled(False)
        self.btn_assist_video.setEnabled(False)
        self.review_list.setEnabled(False)
        for control in (self.btn_load_frame, self.frame_number, self.obj_list, self.btn_new_obj,
                        self.btn_another, self.btn_del, self.btn_clear, self.btn_remove_reference, self.btn_use_det,
                        self.obj_name, self.text_prompt, self.btn_select_all, self.btn_select_none, self.btn_add_all_det,
                        self.chk_sahi, self.chk_export_exr):
            control.setEnabled(False)
        self.progress.setValue(0)
        self.status.setText("Running... (first run loads the models)")
        self._mode = mode
        self._result = {"ok": False, "error": "no result"}
        self._output_buffer = ""
        self._output_decoder = codecs.getincrementaldecoder("utf-8")("replace")

        self._proc = QtCore.QProcess(self)
        from nsvfx_config import worker_environment
        process_env = QtCore.QProcessEnvironment()
        for key, value in worker_environment().items():
            process_env.insert(key, value)
        self._proc.setProcessEnvironment(process_env)
        self._proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self._proc.readyReadStandardOutput.connect(self._on_output)
        self._proc.finished.connect(self._on_finished)
        self._proc.errorOccurred.connect(self._on_process_error)
        self._proc.start(self.python_exe, [self.backend, "--job", str(job_path)])

    def _on_process_error(self, error):
        if self._proc is not None and error == QtCore.QProcess.FailedToStart:
            self._result = {"ok": False, "error": "AI Python could not start. Run SETUP_NSVFX.cmd."}
            self._on_finished()

    def _on_output(self, final=False) -> None:
        decoder = getattr(self, "_output_decoder", None)
        if decoder is None:
            decoder = self._output_decoder = codecs.getincrementaldecoder("utf-8")("replace")
        data = decoder.decode(bytes(self._proc.readAllStandardOutput()), final=final)
        data = getattr(self, "_output_buffer", "") + data
        lines = data.split("\n")
        self._output_buffer = lines.pop()
        if final and self._output_buffer:
            lines.append(self._output_buffer)
            self._output_buffer = ""
        for line in lines:
            line = line.strip()
            if line.startswith("NSVFX_PROGRESS "):
                try:
                    p = json.loads(line[len("NSVFX_PROGRESS "):])
                    self.progress.setValue(int(100.0 * p.get("frame", 0) / max(p.get("total", 1), 1)))
                    self.status.setText(f"{p.get('stage', '')} — frame {p.get('frame')}/{p.get('total')}")
                except Exception:
                    pass
            elif line.startswith("NSVFX_RESULT "):
                try:
                    self._result = json.loads(line[len("NSVFX_RESULT "):])
                except Exception:
                    self._result = {"ok": False, "error": "bad result"}
            elif line.startswith("[NSVFX]"):
                print(line)

    def _on_finished(self) -> None:
        self._on_output(final=True)
        proc, self._proc = self._proc, None
        self.btn_preview.setEnabled(True)
        self.btn_bake.setEnabled(True)
        self.btn_detect.setEnabled(True)
        self.review_list.setEnabled(True)
        self.btn_review.setEnabled(self.review_list.count() > 0)
        self.btn_assist_video.setEnabled(bool(self._assist_video and Path(self._assist_video).is_file()))
        for control in (self.btn_load_frame, self.frame_number, self.obj_list, self.btn_new_obj,
                        self.btn_another, self.btn_del, self.btn_clear, self.btn_remove_reference, self.btn_use_det,
                        self.obj_name, self.text_prompt, self.btn_select_all, self.btn_select_none, self.btn_add_all_det,
                        self.chk_sahi, self.chk_export_exr):
            control.setEnabled(True)
        result = getattr(self, "_result", None) or {"ok": False, "error": "no result"}
        self._result = None
        if not result.get("ok"):
            self.status.setText(f"Failed: {result.get('error', 'unknown')}")
            return
        self.progress.setValue(100)
        mode = getattr(self, "_mode", "")
        if mode == "detect":
            self._on_detect_done(result)
            return
        search = result.get('text_search') or {}
        if search:
            if result.get('selection_objects') is not None:
                self.objects = result['selection_objects']
                self._persist()
            elif mode == 'bake':
                self.objects, self.base_frame = load_selection(self.job['output_dir'], self.base_frame)
            self._text_query_resolved = search['query']
            if self._editing_id not in [obj['obj_id'] for obj in self.objects]:
                self._editing_id = next((obj['obj_id'] for obj in self.objects if obj.get('enabled', True)), None)
            current = next((obj for obj in self.objects if obj['obj_id'] == self._editing_id), None)
            if current is not None:
                self.obj_name.setText(current['name'])
                self._restore_reference(current)
                self._dirty = False
            self._refresh_objects()
        if mode == "preview":
            mask_png = result.get("mask_png")
            refined = False
            refine_error = None
            if mask_png and self.chk_refine_preview.isChecked() and self.refine_preview is not None:
                self._refining = True
                self.setEnabled(False)
                try:
                    self.status.setText('Refining edges with ViTMatte...')
                    QtWidgets.QApplication.processEvents()
                    mask_png = self.refine_preview(mask_png, self.current_frame)
                    refined = True
                except Exception as exc:
                    refine_error = str(exc)
                finally:
                    self._refining = False
                    self.setEnabled(True)
            if mask_png and Path(mask_png).is_file():
                layers = []
                for oid, entry in (result.get('objects') or {}).items():
                    if entry.get('mask_png'):
                        oid = int(oid)
                        self._preview_masks[oid] = entry['mask_png']
                        layers.append({'key': ('obj', oid), 'oid': oid, 'mask_png': entry['mask_png'],
                                       'selected': True, 'area': entry.get('coverage_pct', 100)})
                show_ids = not refined and len(layers) > 1
                if show_ids:
                    self.view.set_pick_layers(layers)
                self.view.set_overlay_mask(mask_png, color_rgb(self._editing_id or 1), show_ids=show_ids)
            warnings = result.get('correction_warnings') or []
            self.status.setText(
                f"ViTMatte failed: {refine_error} — showing raw tracking mask" if refine_error else
                "Review correction: " + "; ".join(warnings) if warnings else
                f"{'ViTMatte edges' if refined else 'Tracking mask'} preview — review hair and edges, then BAKE")
        else:
            if self.on_bake_done is not None:
                self._refining = True
                self.setEnabled(False)
                try:
                    self.status.setText('Tracking done — finishing ViTMatte / EXR output...')
                    QtWidgets.QApplication.processEvents()
                    final_result = self.on_bake_done(result)
                    if isinstance(final_result, dict):
                        result = final_result
                except Exception as exc:
                    self.status.setText(f'Tracking done; output finishing failed: {exc}')
                    return
                finally:
                    self._refining = False
                    self.setEnabled(True)
            secs = result.get("seconds", "?")
            self._set_assist_review(result)
            review = (result.get("tracking") or {}).get("review_frames") or []
            note = ""
            if review:
                sample = ", ".join(str(f) for f in review[:8])
                note = (f" — check tracking on {len(review)} frame(s): {sample}"
                        + (" …" if len(review) > 8 else ""))
            self.status.setText(f"BAKE done in {secs}s — matte is on the node output{note}")
            if result.get('refined_crypto_error'):
                self.status.setText('Tracking done; refined EXR failed: ' + result['refined_crypto_error'])
            elif (result.get('cryptomatte') or {}).get('refinement'):
                self.status.setText('BAKE + ViTMatte EXR ready — select objects in the Cryptomatte node' + note)


def show_panel(node_name: str, image_path: str, job: dict, python_exe: str,
               backend: str, on_bake_done=None) -> NSVFXPanel:
    panel = NSVFXPanel(node_name, image_path, job, python_exe, backend, on_bake_done)
    panel.show()
    return panel
