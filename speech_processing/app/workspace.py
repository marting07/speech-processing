"""Desktop navigation and viewport policy. No processing or model state."""
from .widgets import QtWidgets as q, QWidget

# Keep the original menu order. Lazy pages need not be opened in that order.
MODES = (
    ("Speech Recognition", "Recognition", "recognition"),
    ("Kalman Speech Following", "Kalman tracking", "kalman"),
    ("Indexed Proximity Recognition", "Proximity index", "proximity"),
    ("ANN Recognition", "Neural network", "ann"),
    ("HMM Persisted Recognition", "Saved HMM", "hmm_persist"),
    ("Signal Laboratory", "Signal laboratory", "signal_lab"),
    ("Formant validation 4.12", "Formant validation", "formant_results"),
    ("LPC Analysis and Synthesis", "LPC synthesis", "lpc_lab"),
    ("Glottal Excitation", "Glottal excitation", "glottal_lab"),
    ("LPC Vocoder", "LPC vocoder", "vocoder_lab"),
)

STYLE = """
QWidget#workspace { background: #f1f5f6; }
QWidget#rail { background: #102d38; }
QLabel#brand { color: #f5ffff; font-size: 18px; font-weight: 700; }
QLabel#category { color: #83bdc3; font-size: 11px; font-weight: 600; letter-spacing: 1px; }
QPushButton#route {
    color: #d4e7eb; text-align: left; border: 1px solid transparent;
    border-radius: 5px; padding: 8px 10px; background: transparent;
}
QPushButton#route:hover { background: #214553; }
QPushButton#route:checked { background: #17635f; color: white; font-weight: 600; }
QPushButton#route:focus { border-color: #7bdbca; }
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
        links.setContentsMargins(12, 18, 12, 12)
        links.setSpacing(4)
        links.addWidget(q.QLabel("Speech Lab", objectName="brand"))
        self.picker = q.QComboBox()
        self.picker.setAccessibleName("Mode")
        self.actions = []
        self.buttons = []
        menu = owner.menuBar().addMenu("Mode")
        for i, (title, short, route) in enumerate(MODES):
            if i in (0, 5):
                links.addSpacing(14)
                links.addWidget(q.QLabel("WORKSPACE" if i == 0 else "LABORATORY",
                                        objectName="category"))
            action = menu.addAction(title)
            action.triggered.connect(getattr(owner, "_switch_to_" + route))
            self.actions.append(action)
            self.picker.addItem(short)
            button = q.QPushButton(short, objectName="route")
            button.setCheckable(True)
            button.setToolTip(title)
            button.clicked.connect(action.trigger)
            button.clicked.connect(self.sync)
            self.buttons.append(button)
            links.addWidget(button)
        links.addStretch()
        self.picker.activated.connect(self.activate)
        self.navigation.setFixedWidth(max(188, rail.minimumSizeHint().width()+18))
        layout.addWidget(self.navigation)

        body = q.QVBoxLayout()
        body.setContentsMargins(14, 10, 14, 8)
        body.setSpacing(7)
        layout.addLayout(body, 1)
        header = q.QHBoxLayout()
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
        self.sync()  # Restore the picker if a lazy page failed to load.

    def sync(self):
        page = self.stack.currentWidget()
        index = page.property("route")
        self.heading.setText(MODES[index][0])
        self.picker.setCurrentIndex(index)
        for i, button in enumerate(self.buttons):
            button.setChecked(i == index)
        # Never size the header with both sets of controls visible, even briefly.
        if index < 5:
            self.snapshots.hide()
        for widget in (self.transport, self.feedback, self.summary):
            widget.setVisible(index < 5)
        self.sync_snapshots()
        self.stack.updateGeometry()
        self.viewport.verticalScrollBar().setValue(0)
        self.viewport.horizontalScrollBar().setValue(0)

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
