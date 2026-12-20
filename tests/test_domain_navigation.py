"""IV.3: drive the real Qt controls with synthetic audio, no hardware."""
import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox

from speech_processing.app.window import SpeechRecognitionApp
from speech_processing.app.workspace import MODES


class DomainNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.w = SpeechRecognitionApp()
        self.ui = self.w.workspace
        self.picker = self.ui.picker
        self.popup = self.picker.popup
        self.addCleanup(self.close_window)
        self.resize(800, 600)

    def close_window(self):
        self.picker.hidePopup()
        self.app.processEvents()
        self.w.close()
        self.app.processEvents()

    def resize(self, width, height):
        self.w.resize(width, height)
        self.w.show()
        for _ in range(3):
            self.app.processEvents()
        self.assertEqual(self.w.width(), width)

    def assert_selected(self, index):
        self.app.processEvents()
        self.assertEqual(self.ui.stack.currentWidget().property("route"), index)
        self.assertEqual(self.picker.currentIndex(), index)
        self.assertEqual(self.ui.heading.text(), MODES[index][0])
        for controls in (self.ui.buttons, self.ui.actions):
            self.assertEqual([i for i, c in enumerate(controls) if c.isChecked()], [index])

    def test_shared_actions_and_sidebar_match_the_five_domains(self):
        expected = [
            ("ANALYSIS", [5]), ("RECOGNITION", [0, 2, 3, 4]), ("TRACKING", [1]),
            ("SYNTHESIS", [7, 8, 9]), ("RESEARCH", [6]),
        ]
        menu = next(a.menu() for a in self.w.menuBar().actions() if a.text() == "Mode")
        self.assertEqual(menu.actions(), self.ui.actions)
        self.assertEqual([a.text() for a in menu.actions()], [mode[0] for mode in MODES])
        self.assertEqual(self.ui.stack.count(), 5)
        self.assert_selected(0)
        layout = self.ui.navigation.widget().layout()
        actions = iter(self.popup.actions())
        previous = -1
        for name, routes in expected:
            section = next(actions)
            self.assertEqual(section.text(), name)
            self.assertFalse(section.isEnabled())
            for i in routes:
                self.assertIs(next(actions), menu.actions()[i])
                pos = layout.indexOf(self.ui.buttons[i])
                self.assertGreater(pos, previous)
                previous = pos
        self.assertEqual(list(actions), [])

    def test_lab_scope_follows_active_page_without_replacing_recognition_status(self):
        self.w.load_example()
        status = self.ui.feedback.text()
        session = self.w.session
        for index, label in ((6, "Read-only"), (9, "LPC1"), (8, "imposed"),
                             (7, "Continuous"), (5, "Experimental")):
            self.ui.activate(index)
            self.assert_selected(index)
            self.assertTrue(self.ui.scope.isVisible())
            self.assertIn(label, self.ui.scope.text())
            self.assertFalse(self.ui.feedback.isVisible())
            self.assertEqual(self.ui.viewport.horizontalScrollBar().maximum(), 0)
        for index in (2, 4, 1, 3, 0):
            self.ui.activate(index)
            self.assert_selected(index)
            self.assertFalse(self.ui.scope.isVisible())
            self.assertTrue(self.ui.feedback.isVisible())
        self.assertEqual(self.ui.feedback.text(), status)
        self.assertIs(self.w.session, session)

    def test_popup_click_escape_keyboard_and_repeated_activation(self):
        self.w.load_example()
        self.w.segment_audio()
        session = self.w.session
        QTest.mouseClick(self.picker, Qt.MouseButton.LeftButton)
        self.app.processEvents()
        self.assertTrue(self.popup.isVisible())
        target = self.popup.actionGeometry(self.ui.actions[4]).center()
        QTest.mouseClick(self.popup, Qt.MouseButton.LeftButton, pos=target)
        self.assert_selected(4)
        self.assertFalse(self.popup.isVisible())
        QTest.keyClick(self.picker, Qt.Key.Key_Down)
        self.assert_selected(1)
        QTest.keyClick(self.picker, Qt.Key.Key_Space)
        self.app.processEvents()
        self.assertTrue(self.popup.isVisible())
        self.assertIs(self.popup.activeAction(), self.ui.actions[1])
        QTest.keyClick(self.popup, Qt.Key.Key_Escape)
        self.assert_selected(1)
        QTest.keyClick(self.picker, Qt.Key.Key_End)
        self.assert_selected(6)
        self.assertFalse(self.ui.snapshots.isVisible())
        self.ui.actions[6].trigger()
        self.assert_selected(6)
        QTest.keyClick(self.picker, Qt.Key.Key_Home)
        self.assert_selected(5)
        self.assertIs(self.w.session, session)

    def test_switching_controls_keeps_one_page_one_copy_and_the_same_selection(self):
        self.w.load_example()
        self.w.segment_audio()
        session = self.w.session
        self.ui.actions[5].trigger()
        self.ui.region.setCurrentIndex(1)
        self.ui.copy_audio.click()
        copied = self.w.signal_lab.audio
        pages = {}
        for i in (6, 9, 4, 0, 2, 8, 7, 1, 3, 5):
            self.ui.actions[i].trigger()
            self.assert_selected(i)
            pages[i] = self.ui.stack.currentWidget()
        self.assertEqual(len(set(pages.values())), 10)
        self.resize(1200, 680)
        self.assertTrue(self.ui.navigation.isVisible())
        for i, page in pages.items():
            self.ui.buttons[i].click()
            self.assert_selected(i)
            self.assertIs(self.ui.stack.currentWidget(), page)
        self.resize(800, 600)
        self.assert_selected(5)
        self.assertIs(self.w.signal_lab.audio, copied)
        self.assertIs(self.w.session, session)
        self.assertEqual(self.ui.region.currentIndex(), 1)
        self.assertEqual(self.ui.stack.count(), 10)
        for index in (7, 2):
            self.ui.activate(index)
            self.resize(1200, 680)
            self.resize(800, 600)
            self.assert_selected(index)
            self.assertTrue(self.picker.isVisible())
            self.assertIs(self.w.session, session)

    def test_loading_failure_restores_all_controls_and_leaving_live_stops_stream(self):
        self.resize(1180, 650)
        self.ui.buttons[1].click()
        stream = self.w.rt_stream = Mock()
        self.w.rt_running = True
        self.ui.buttons[7].click()
        stream.stop.assert_called_once()
        self.assertFalse(self.w.rt_running)
        self.assert_selected(7)
        with patch("signal_lab.formant_results_view.FormantResults", side_effect=ValueError("bad")), \
                patch.object(QMessageBox, "warning") as warning:
            self.ui.buttons[6].click()
            warning.assert_called_once()
        self.assert_selected(7)
        self.assertEqual(self.ui.stack.count(), 6)
        self.assertIn("Continuous", self.ui.scope.text())
