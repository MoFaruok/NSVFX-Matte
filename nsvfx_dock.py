"""Native Nuke pane registration; the same selection widget can dock or float."""
import weakref
import nuke
try:
    from PySide6 import QtWidgets, QtCore
except ImportError:
    from PySide2 import QtWidgets, QtCore

PANEL_ID = 'com.nsvfx.mofaruok.selection'
PANEL_NAME = 'NSVFX Selection'
_HOSTS = weakref.WeakSet()
_NATIVE = []
_REGISTERED = False


class NSVFXDock(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.selection = None
        self.setObjectName(PANEL_ID)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        self.node_label = QtWidgets.QLabel('No NSVFX node loaded')
        row.addWidget(self.node_label, 1)
        self.load_button = QtWidgets.QPushButton('Load selected NSVFX')
        self.load_button.clicked.connect(self.load_selected)
        row.addWidget(self.load_button)
        self.float_button = QtWidgets.QPushButton('Float')
        self.float_button.clicked.connect(self.float_selection)
        self.float_button.setEnabled(False)
        row.addWidget(self.float_button)
        layout.addLayout(row)
        self.hint = QtWidgets.QLabel('Select an NSVFX node, then Load selected NSVFX.\nDrag this tab into any split; its position can be saved in your Nuke workspace.')
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        _HOSTS.add(self)

    def load_selected(self):
        import nsvfx_nuke
        nsvfx_nuke.open_panel(mode='Docked', host=self)

    def can_replace(self, incoming=None):
        current = self.selection
        if current is None or current is incoming:
            return True
        if current.busy():
            current.status.setText('Finish the current operation before loading another node')
            return False
        return current.save_pending_reference()

    def attach(self, widget):
        if not self.can_replace(widget):
            return False
        if self.selection is widget:
            widget.show()
            return True
        old = self.selection
        if old is not None:
            retire_widget(old)
        # Remove from its former host without destroying it or losing work.
        for host in list(_HOSTS):
            if host is not self and host.selection is widget:
                host.release()
        self.selection = widget
        widget.setParent(self)
        widget.setWindowFlags(QtCore.Qt.Widget)
        self.layout().addWidget(widget, 1)
        self.node_label.setText(widget.node_name)
        widget.btn_dock_panel.hide()
        self.hint.hide()
        self.float_button.setEnabled(True)
        widget.show()
        return True

    def release(self):
        widget = self.selection
        if widget is None:
            return None
        self.layout().removeWidget(widget)
        self.selection = None
        self.node_label.setText('No NSVFX node loaded')
        self.float_button.setEnabled(False)
        self.hint.show()
        return widget

    def float_selection(self):
        if self.selection is not None:
            float_widget(self.release())


def _new_native(pane=None):
    from nukescripts import panels
    pane = pane or nuke.thisPane() or nuke.getPaneFor('Properties.1') or nuke.getPaneFor('DAG.1')
    if pane is None:
        raise RuntimeError('Open NSVFX Selection from a pane menu: Windows > Custom > NSVFX Selection')
    panel = panels.PythonPanel(PANEL_NAME, PANEL_ID)
    expression = "__import__('nukescripts').panels.WidgetKnob(__import__('nsvfx_dock').NSVFXDock)"
    panel.addKnob(nuke.PyCustom_Knob('nsvfx_selection_widget', '', expression))
    panel.addToPane(pane)
    _NATIVE.append(panel)
    return panel


def register():
    global _REGISTERED
    if _REGISTERED:
        return
    from nukescripts import panels
    nuke.menu('Pane').addCommand(PANEL_NAME, lambda: _new_native(nuke.thisPane()))
    panels.registerPanel(PANEL_ID, _new_native)
    _REGISTERED = True


def available_host():
    for host in list(_HOSTS):
        try:
            if host.isVisible():
                return host
        except RuntimeError:
            _HOSTS.discard(host)
    before = set(_HOSTS)
    _new_native()
    created = [host for host in _HOSTS if host not in before]
    if not created:
        raise RuntimeError('Nuke did not create the selection tab. Open Windows > Custom > NSVFX Selection in the desired split.')
    return created[-1]


def dock_widget(widget, host=None):
    register()
    host = host or available_host()
    if not host.attach(widget):
        return False
    import nsvfx_nuke
    nsvfx_nuke._PANEL_REF['panel'] = widget
    _remember_mode(widget, 'Docked')
    return True


def float_widget(widget):
    for host in list(_HOSTS):
        if host.selection is widget:
            host.release()
    widget.setParent(None)
    widget.setWindowFlags(QtCore.Qt.Window)
    widget.btn_dock_panel.show()
    widget.resize(1400, 900)
    widget.show()
    widget.raise_()
    import nsvfx_nuke
    nsvfx_nuke._PANEL_REF['panel'] = widget
    _remember_mode(widget, 'Floating')
    return widget


def _remember_mode(widget, mode):
    try:
        node = nuke.toNode(widget.node_name)
        if node is not None and 'nsvfx_panel_mode' in node.knobs():
            node['nsvfx_panel_mode'].setValue(mode)
    except (AttributeError, RuntimeError):
        pass


def retire_widget(widget):
    if getattr(widget, '_nsvfx_retired', False):
        return
    widget._nsvfx_retired = True
    for host in list(_HOSTS):
        if host.selection is widget:
            host.release()
    widget.hide()
    widget.setParent(None)
    widget.deleteLater()
