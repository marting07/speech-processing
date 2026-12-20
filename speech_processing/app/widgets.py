"""Optional PyQt and Matplotlib widgets used only by the desktop application."""
try:
    from PyQt6 import QtWidgets
    from PyQt6.QtGui import QAction
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import (
        QApplication,
        QMainWindow,
        QWidget,
        QPushButton,
        QHBoxLayout,
        QVBoxLayout,
        QComboBox,
        QLabel,
        QInputDialog,
        QMessageBox,
        QDoubleSpinBox,
        QSpinBox,
        QGridLayout,
        QGroupBox,
        QScrollArea,
        QFormLayout,
        QToolButton,
        QStackedWidget,
    )
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
except ImportError:
    QtWidgets = None
    QAction = object
    QTimer = object
    QApplication = None
    QMainWindow = object
    QWidget = object
    QPushButton = object
    QHBoxLayout = object
    QVBoxLayout = object
    QComboBox = object
    QLabel = object
    QInputDialog = object
    QMessageBox = object
    QDoubleSpinBox = object
    QSpinBox = object
    QGridLayout = object
    QGroupBox = object
    QScrollArea = object
    QFormLayout = object
    QToolButton = object
    QStackedWidget = object
    FigureCanvas = None
    Figure = None
