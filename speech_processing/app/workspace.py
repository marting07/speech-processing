"""Desktop navigation and viewport policy. No processing or model state."""
from .widgets import QtWidgets as q, QWidget

# Keep the original menu order. Lazy pages need not be opened in that order.
MODES = (
    ("Speech Recognition", "DTW / Online HMM", "recognition"),
    ("Kalman Speech Following", "Kalman energy", "kalman"),
    ("Indexed Proximity Recognition", "Proximity index", "proximity"),
    ("ANN Recognition", "Neural network", "ann"),
    ("HMM Persisted Recognition", "Saved HMM", "hmm_persist"),
    ("Signal Laboratory", "Signal laboratory", "signal_lab"),
    ("Formant validation 4.12", "Formant validation", "formant_results"),
    ("LPC Analysis and Synthesis", "LPC synthesis", "lpc_lab"),
    ("Glottal Excitation", "Glottal excitation", "glottal_lab"),
    ("LPC Vocoder", "LPC vocoder", "vocoder_lab"),
)

# Presentation order is independent of menu IDs, stack positions and lazy loading.
DOMAINS = (
    ("Analysis", ("signal_lab",)),
    ("Recognition", ("recognition", "proximity", "ann", "hmm_persist")),
    ("Tracking", ("kalman",)),
    ("Synthesis", ("lpc_lab", "glottal_lab", "vocoder_lab")),
    ("Research", ("formant_results",)),
)
ROUTE_ID = {route: i for i, (_, _, route) in enumerate(MODES)}
DISPLAY_ORDER = tuple(ROUTE_ID[route] for _, routes in DOMAINS for route in routes)

# Describe the active page without changing its controls or the main status.
LAB_SCOPE = {
    "signal_lab": "Experimental analysis  |  Changes here do not affect recognition settings.",
    "formant_results": "Read-only research  |  Published results, not estimates for this recording.",
    "lpc_lab": "LPC 5.2  |  Continuous reconstruction, separate from Synthesize LPC.",
    "glottal_lab": "Glottal sources 5.3  |  Pitch is imposed, not measured from speech.",
    "vocoder_lab": "Vocoder 5.4  |  LPC1 reconstruction from parameters, not the residual.",
}

STYLE = """
QWidget#workspace { background: #f1f5f6; }
QWidget#rail { background: #102d38; }
QLabel#brand { color: #f5ffff; font-size: 18px; font-weight: 700; }
QLabel#category { color: #8fcace; font-size: 11px; font-weight: 600; letter-spacing: 1px; }
QPushButton#route {
    color: #d4e7eb; text-align: left; border: 1px solid transparent;
    border-radius: 5px; padding: 6px 10px; background: transparent;
}
QPushButton#route:hover { background: #214553; }
QPushButton#route:checked { background: #17635f; color: white; font-weight: 600; border-left: 3px solid #7de3cc; }
QPushButton#route:focus { border-color: #7bdbca; }
QMenu#domainMenu { background: #102d38; color: #e3f1f3; padding: 5px; }
QMenu#domainMenu::item { padding: 5px 18px 5px 26px; border-radius: 4px; }
QMenu#domainMenu::item:disabled { color: #8fcace; font-size: 11px; font-weight: 600; }
QMenu#domainMenu::item:selected { background: #17635f; color: white; }
QLabel#heading { color: #102d38; font-size: 21px; font-weight: 700; }
QLabel#summary { color: #17635f; font-weight: 600; }
QLabel#feedback { color: #395863; }
QScrollArea#viewport, QScrollArea#navigation { border: none; background: transparent; }
QWidget#original { background: #f1f5f6; }
QWidget#original QLabel, QWidget#original QGroupBox { color: #193e49; }
QWidget#original QGroupBox {
    border: 1px solid #cbdadb; background: white; border-radius: 7px;
    margin-top: 9px; padding: 10px 6px 6px 6px; font-weight: 600;
}
QWidget#original QGroupBox::title { left: 10px; subcontrol-origin: margin; }
QWidget#original QPushButton, QWidget#transport QPushButton, QToolButton#advanced {
    border: 1px solid #bfced1; background: white; color: #193e49;
    padding: 6px 10px; border-radius: 5px;
}
QWidget#original QPushButton:hover, QWidget#transport QPushButton:hover,
QToolButton#advanced:hover { background: #e2f2ef; }
QWidget#transport QPushButton#record { color: #a33432; border-color: #dfa9a5; }
QWidget#original QPushButton[primary="true"], QWidget#transport QPushButton#segment,
QWidget#original QPushButton:checked { background: #12665f; color: white; border-color: #12665f; }
QWidget#original QPushButton:focus, QWidget#transport QPushButton:focus,
QToolButton#advanced:focus { border-color: #4088c8; }
QWidget#original QPushButton:disabled, QWidget#transport QPushButton:disabled {
    color: #70838a; border-color: #d5dfe1; background: #e7edef;
}
"""


class ModePicker(q.QComboBox if q else object):
    """Keep the stable combo IDs while presenting the grouped desktop actions."""

    def __init__(self):
        super().__init__()
        self.setAccessibleName("Mode")
        self.popup = q.QMenu(self)
        self.popup.setObjectName("domainMenu")
        self.popup.aboutToHide.connect(super().hidePopup)

    def showPopup(self):
        self.popup.popup(self.mapToGlobal(self.rect().bottomLeft()))
        self.popup.setActiveAction(self.currentData())

    def hidePopup(self):
        self.popup.hide()
        super().hidePopup()

    def keyPressEvent(self, event):
        from PyQt6.QtCore import Qt

        if self.currentIndex() >= 0 and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            row = DISPLAY_ORDER.index(self.currentIndex())
            target = {Qt.Key.Key_Up: row-1, Qt.Key.Key_Down: row+1,
                      Qt.Key.Key_Home: 0, Qt.Key.Key_End: len(DISPLAY_ORDER)-1}.get(event.key())
            if target is not None:
                if 0 <= target < len(DISPLAY_ORDER) and target != row:
                    self.activated.emit(DISPLAY_ORDER[target])
                return
        super().keyPressEvent(event)

    def wheelEvent(self, event):
        # Scrolling over the header must not switch modes or stop live capture.
        event.ignore()


class Workspace(QWidget):
    """One route per mode, accessible from the menu, side rail or compact picker."""

    def __init__(self, owner):
        super().__init__(owner)
        from PyQt6.QtCore import Qt
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setObjectName("workspace")
        self.setStyleSheet(STYLE)
        layout = q.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.navigation = q.QScrollArea()
        self.navigation.setObjectName("navigation")
        self.navigation.setWidgetResizable(True)
        rail = QWidget()
        rail.setObjectName("rail")
        self.navigation.setWidget(rail)
        links = q.QVBoxLayout(rail)
        links.setContentsMargins(12, 16, 12, 12)
        links.setSpacing(2)
        links.addWidget(q.QLabel("Speech Lab", objectName="brand"))
        self.picker = ModePicker()
        self.actions = []
        self.buttons = []
        menu = owner.menuBar().addMenu("Mode")
        for title, short, route in MODES:
            action = menu.addAction(title)
            action.setCheckable(True)
            action.setData(route)
            action.triggered.connect(getattr(owner, "_switch_to_" + route))
            action.triggered.connect(self.sync)
            self.actions.append(action)
            self.picker.addItem(short, action)
            button = q.QPushButton(short, objectName="route")
            button.setCheckable(True)
            button.setToolTip(title)
            button.clicked.connect(action.trigger)
            self.buttons.append(button)
        for domain, routes in DOMAINS:
            links.addSpacing(12)
            links.addWidget(q.QLabel(domain.upper(), objectName="category"))
            self.picker.popup.addAction(domain.upper()).setEnabled(False)
            for route in routes:
                i = ROUTE_ID[route]
                self.buttons[i].setAccessibleName(f"{domain}: {MODES[i][0]}")
                links.addWidget(self.buttons[i])
                self.picker.popup.addAction(self.actions[i])
        links.addStretch()
        self.picker.activated.connect(self.activate)
        self.navigation.setFixedWidth(max(188, rail.minimumSizeHint().width()+18))
        layout.addWidget(self.navigation)

        body = q.QVBoxLayout()
        self.body = body
        body.setContentsMargins(14, 10, 14, 8)
        body.setSpacing(7)
        layout.addLayout(body, 1)
        header = q.QHBoxLayout()
        self.header = header
        self.heading = q.QLabel(objectName="heading")
        self.summary = q.QLabel(objectName="summary")
        # Qt computes the initial minimum size before the first resizeEvent.
        # Start compact so the rail and picker never compete for that space.
        self.navigation.hide()
        self.heading.hide()
        header.addWidget(self.heading)
        header.addWidget(self.picker)
        header.addStretch()
        header.addWidget(self.summary)
        self.snapshots = q.QWidget(objectName="transport")
        choices = q.QHBoxLayout(self.snapshots)
        choices.setContentsMargins(0, 0, 0, 0)
        self.session_label = q.QLabel(objectName="summary")
        self.region = q.QComboBox()
        self.region.setAccessibleName("Session interval")
        self.rate = q.QComboBox()
        self.rate.setAccessibleName("Snapshot sample rate")
        self.vocoder_rate = q.QLabel(objectName="summary")
        self.copy_audio = q.QPushButton("Copy to lab")
        self.copy_audio.setProperty("primary", True)
        self.copy_audio.setToolTip("Replace this view's input with an independent session snapshot")
        self.copy_audio.clicked.connect(owner.copy_to_lab)
        for widget in (self.session_label, self.region, self.rate, self.vocoder_rate, self.copy_audio):
            choices.addWidget(widget)
        header.addWidget(self.snapshots)
        self.snapshots.hide()
        body.addLayout(header)
        self.transport = QWidget(objectName="transport")
        self.tools = q.QHBoxLayout(self.transport)
        self.tools.setContentsMargins(0, 0, 0, 0)
        body.addWidget(self.transport)

        self.viewport = q.QScrollArea(objectName="viewport")
        self.viewport.setWidgetResizable(True)
        self.stack = ActiveStack()
        self.viewport.setWidget(self.stack)
        body.addWidget(self.viewport, 1)
        self.feedback = q.QLabel(objectName="feedback")
        self.feedback.setWordWrap(True)
        body.addWidget(self.feedback)
        self.scope = q.QLabel(objectName="summary")
        self.scope.setWordWrap(True)
        body.addWidget(self.scope)
        self.stack.currentChanged.connect(self.sync)

    def set_session(self, session):
        self.session_label.setText(f"Session {session.revision}")
        self.region.clear()
        self.region.addItem("Whole recording", None)
        for i, (a, b) in enumerate(session.segments):
            self.region.addItem(f"{i+1}: {a/session.fs:.3f} - {b/session.fs:.3f} s", i)
        self.rate.clear()
        self.rate.addItem(f"{session.fs} Hz", False)
        self.vocoder_rate.setText(f"{session.fs} Hz")
        if session.native_fs != session.fs:
            self.rate.addItem(f"Original {session.native_fs} Hz", True)
        self.sync_snapshots()

    def sync_snapshots(self):
        route = MODES[self.stack.currentWidget().property("route")][2]
        vocoder = route == "vocoder_lab"
        self.snapshots.setVisible(self.region.count() > 0 and route in
                                  ("signal_lab", "lpc_lab", "glottal_lab", "vocoder_lab"))
        self.rate.setEnabled(not vocoder and self.rate.count() > 1)
        self.rate.setVisible(not vocoder)
        self.vocoder_rate.setVisible(vocoder)

    def activate(self, index):
        self.actions[index].trigger()

    def sync(self):
        page = self.stack.currentWidget()
        index = page.property("route")
        self.heading.setText(MODES[index][0])
        self.picker.setCurrentIndex(index)
        for i, button in enumerate(self.buttons):
            button.setChecked(i == index)
            self.actions[i].setChecked(i == index)
        if self.navigation.isVisible():
            self.navigation.ensureWidgetVisible(self.buttons[index], 0, 12)
        # Never size the header with both sets of controls visible, even briefly.
        if index < 5:
            self.snapshots.hide()
        for widget in (self.transport, self.feedback, self.summary):
            widget.setVisible(index < 5)
        note = LAB_SCOPE.get(MODES[index][2], "")
        self.scope.setText(note)
        self.scope.setVisible(bool(note))
        self.sync_snapshots()
        self.stack.updateGeometry()
        self.viewport.verticalScrollBar().setValue(0)
        self.viewport.horizontalScrollBar().setValue(0)

    def minimumSizeHint(self):
        size = super().minimumSizeHint()
        # The window manager clamps resize requests before resizeEvent runs.
        # The wide rail and title are optional, so reserve only compact space.
        if not self.navigation.isHidden():
            header = self.header.minimumSize().width() - self.heading.minimumSizeHint().width()
            compact = header + self.picker.minimumSizeHint().width()
            margins = self.body.contentsMargins()
            width = max(compact, self.viewport.minimumSizeHint().width(),
                        self.tools.minimumSize().width() if not self.transport.isHidden() else 0)
            size.setWidth(width + margins.left() + margins.right())
        return size

    def resizeEvent(self, event):
        super().resizeEvent(event)
        compact = event.size().width() < self.navigation.width() + 850
        if compact:
            self.navigation.hide()
            self.heading.hide()
            self.picker.show()
        else:
            self.picker.hide()
            self.heading.show()
            self.navigation.show()
            self.navigation.ensureWidgetVisible(self.buttons[self.picker.currentIndex()], 0, 12)


class ActiveStack(q.QStackedWidget if q else object):
    """Only the visible mode determines the scrollable content size."""

    def __init__(self):
        super().__init__()
        self.layout().setSizeConstraint(q.QLayout.SizeConstraint.SetNoConstraint)

    def minimumSizeHint(self):
        page = self.currentWidget()
        return page.minimumSizeHint() if page is not None else super().minimumSizeHint()

    def sizeHint(self):
        return self.minimumSizeHint()

    def heightForWidth(self, width):
        # QStackedLayout otherwise uses the tallest hidden page with wrapped text.
        page = self.currentWidget()
        if page is None:
            return -1
        return max(page.minimumSizeHint().height(), page.layout().minimumHeightForWidth(width))
