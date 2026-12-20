"""PyQt6 UI for the speech processing demo app."""

import sys
import os
from pickle import PicklingError
from collections import defaultdict
import time
from typing import List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt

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

from speech_dsp import (
    DEFAULT_FS,
    DEFAULT_FRAME_MS,
    DEFAULT_HOP_MS,
    DEFAULT_MEL_FILTERS,
    DEFAULT_MEL_FMIN_HZ,
    DEFAULT_MEL_FMAX_HZ,
    DEFAULT_PRE_EMPHASIS,
    DEFAULT_LPC_ORDER,
    DEFAULT_WAVELET_MIN_SCALE,
    DEFAULT_WAVELET_MAX_SCALE,
    ONSET_PREROLL_MS,
    FRICATIVE_BAND_LOW_HZ,
    apply_pre_emphasis,
    compute_bark_band_energies,
    compute_cepstrogram,
    compute_energy_trajectory,
    compute_lpc_features,
    compute_mfcc,
    compute_spectrogram,
    compute_wavelet_features,
    detect_segments,
    kalman_filter_1d,
    synthesize_lpc_speech,
)
from dictionary_store import (
    DictionaryCorruptionError,
    append_entry,
    build_entry,
    find_best_match_label,
    load_dictionary,
)
from speech_hmm import recognize_with_hmm_discrete, recognize_with_hmm_continuous
from speech_proximity import ProximityIndexManager, INDEX_TYPES
from dataset_tools import import_mswc_to_dictionary
from speech_ann import (
    AnnModel,
    classify_query_vector,
    create_ann_evaluation_split,
    evaluate_ann,
    feature_matrix_to_vector,
    load_ann_model,
    prepare_ann_dataset,
    resolve_ann_test_set,
    save_ann_model,
    train_ann,
)
from speech_hmm_persist import (
    hmm_bundle_feature_dim,
    load_hmm_bundle,
    query_persisted_hmm,
    save_hmm_bundle,
    train_persisted_hmm_models,
)
from extraction_config import (
    collect_feature_records, default_extraction_config, extract_with_config,
    format_extraction_config, validate_extraction_config,
)
from audio_io import AudioIOError, is_available, play_audio as play_audio_buffer, record_audio, stop_playback
from audio_io import RealtimeAudioStream


class SpeechRecognitionApp(QMainWindow):
    """Main application window for the speech recognition framework."""

    def __init__(self):
        super().__init__()
        if QtWidgets is None or FigureCanvas is None:
            raise ImportError("PyQt6 and matplotlib are required to run this application.")
        self.setWindowTitle("Speech Recognition Framework")
        self.fs = DEFAULT_FS
        self.record_duration = 3.0  # seconds
        self.audio_data: np.ndarray = np.array([])
        self.segments: List[Tuple[int, int]] = []
        self.dictionary_file = "speech_dictionary.json"
        self.lpc_synth_audio: np.ndarray = np.array([])
        self.rt_stream = None
        self.rt_timer = QTimer(self)
        self.rt_timer.setInterval(40)
        self.rt_timer.timeout.connect(self._on_realtime_kalman_tick)
        self.rt_pending_samples = np.array([], dtype=np.float32)
        self.rt_time = []
        self.rt_measured = []
        self.rt_estimated = []
        self.rt_residuals = []
        self.rt_confidence = 0.0
        self.rt_frame_index = 0
        self.rt_energy_scale = 1e-12
        self.rt_kf_state = 0.0
        self.rt_kf_var = 1.0
        self.rt_running = False
        self.prox_index_manager: Optional[ProximityIndexManager] = None
        self.prox_last_build_ms = 0.0
        self.prox_last_load_ms = 0.0
        self.prox_last_query_ms = 0.0
        self.ann_model: Optional[AnnModel] = None
        self.ann_last_test_metrics = None
        self.hmm_persist_bundle: Optional[dict] = None
        self.init_ui()

    def init_ui(self):
        """Initialize all GUI components with mode switching."""
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)

        self.mode_stack = QStackedWidget()
        root_layout.addWidget(self.mode_stack)

        recognition_page = QWidget()
        kalman_page = QWidget()
        proximity_page = QWidget()
        ann_page = QWidget()
        hmm_page = QWidget()
        self.mode_stack.addWidget(recognition_page)
        self.mode_stack.addWidget(kalman_page)
        self.mode_stack.addWidget(proximity_page)
        self.mode_stack.addWidget(ann_page)
        self.mode_stack.addWidget(hmm_page)

        self._build_recognition_page(recognition_page)
        self._build_kalman_page(kalman_page)
        self._build_proximity_page(proximity_page)
        self._build_ann_page(ann_page)
        self._build_hmm_persist_page(hmm_page)

        mode_menu = self.menuBar().addMenu("Mode")
        rec_action = QAction("Speech Recognition", self)
        rec_action.triggered.connect(self._switch_to_recognition)
        mode_menu.addAction(rec_action)
        kalman_action = QAction("Kalman Speech Following", self)
        kalman_action.triggered.connect(self._switch_to_kalman)
        mode_menu.addAction(kalman_action)
        prox_action = QAction("Indexed Proximity Recognition", self)
        prox_action.triggered.connect(self._switch_to_proximity)
        mode_menu.addAction(prox_action)
        ann_action = QAction("ANN Recognition", self)
        ann_action.triggered.connect(self._switch_to_ann)
        mode_menu.addAction(ann_action)
        hmm_p_action = QAction("HMM Persisted Recognition", self)
        hmm_p_action.triggered.connect(self._switch_to_hmm_persist)
        mode_menu.addAction(hmm_p_action)
        self.signal_lab = None
        mode_menu.addAction("Signal Laboratory", self._switch_to_signal_lab)
        self.formant_results = None
        mode_menu.addAction("Formant validation 4.12", self._switch_to_formant_results)
        self.lpc_lab = None
        mode_menu.addAction("LPC Analysis and Synthesis", self._switch_to_lpc_lab)
        self.glottal_lab = None
        mode_menu.addAction("Glottal Excitation", self._switch_to_glottal_lab)
        self.vocoder_lab = None
        mode_menu.addAction("LPC Vocoder", self._switch_to_vocoder_lab)

    def _switch_to_vocoder_lab(self):
        if self.rt_running:
            self.stop_realtime_kalman()
        if self.vocoder_lab is None:
            from signal_lab.vocoder_view import VocoderLab
            self.vocoder_lab = VocoderLab(lambda: (self.audio_data, self.fs))
            self.mode_stack.addWidget(self.vocoder_lab)
        self.mode_stack.setCurrentWidget(self.vocoder_lab)

    def _switch_to_glottal_lab(self):
        if self.rt_running:
            self.stop_realtime_kalman()
        if self.glottal_lab is None:
            from signal_lab.glottal_view import GlottalLab
            self.glottal_lab = GlottalLab(lambda: (self.audio_data, self.fs))
            self.mode_stack.addWidget(self.glottal_lab)
        self.mode_stack.setCurrentWidget(self.glottal_lab)

    def _switch_to_lpc_lab(self):
        if self.rt_running:
            self.stop_realtime_kalman()
        if self.lpc_lab is None:
            from signal_lab.lpc_synthesis_view import SynthesisLab
            self.lpc_lab = SynthesisLab(lambda: (self.audio_data, self.fs))
            self.mode_stack.addWidget(self.lpc_lab)
        self.mode_stack.setCurrentWidget(self.lpc_lab)

    def _switch_to_formant_results(self):
        if self.rt_running:
            self.stop_realtime_kalman()
        if self.formant_results is None:
            from signal_lab.formant_results_view import FormantResults
            try:
                self.formant_results = FormantResults()
            except (OSError, ValueError, KeyError) as exc:
                QtWidgets.QMessageBox.warning(self, "Formant validation", str(exc))
                return
            self.mode_stack.addWidget(self.formant_results)
        self.mode_stack.setCurrentWidget(self.formant_results)

    def _switch_to_signal_lab(self):
        if self.rt_running:
            self.stop_realtime_kalman()
        if self.signal_lab is None:
            from signal_lab.page import SignalLab
            self.signal_lab = SignalLab()
            self.mode_stack.addWidget(self.signal_lab)
        self.mode_stack.setCurrentWidget(self.signal_lab)

    def _build_recognition_page(self, page: QWidget):
        """Build speech processing/recognition page."""
        root_layout = QVBoxLayout(page)

        self.figure = Figure(figsize=(6, 3))
        self.canvas = FigureCanvas(self.figure)
        root_layout.addWidget(self.canvas, stretch=3)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_title("Waveform")
        self.ax.set_xlabel("Time (s)")
        self.ax.set_ylabel("Amplitude")

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        root_layout.addWidget(scroll, stretch=2)
        panel = QWidget()
        scroll.setWidget(panel)
        panel_layout = QVBoxLayout(panel)

        self.record_btn = QPushButton("Record")
        self.record_btn.clicked.connect(self.record_audio)

        self.segment_btn = QPushButton("Segment")
        self.segment_btn.clicked.connect(self.segment_audio)

        self.clear_segments_btn = QPushButton("Clear Segments")
        self.clear_segments_btn.clicked.connect(self.clear_segments)

        self.method_combo = QComboBox()
        self.method_combo.addItems(["energy", "zcr", "energy_zcr", "entropy"])

        self.feature_combo = QComboBox()
        self.feature_combo.addItems(["mfcc", "bark", "lpc", "wavelet"])

        self.segment_pick_combo = QComboBox()
        self.segment_pick_combo.addItems(["manual", "auto-best"])
        self.recognition_backend_combo = QComboBox()
        self.recognition_backend_combo.addItems(["dtw", "hmm-discrete", "hmm-continuous"])

        self.save_btn = QPushButton("Save Segment")
        self.save_btn.clicked.connect(self.save_segment)

        self.play_btn = QPushButton("Play")
        self.play_btn.clicked.connect(self.play_audio)

        self.compare_btn = QPushButton("Compare")
        self.compare_btn.clicked.connect(self.compare_audio)

        self.show_spec_btn = QPushButton("Show Spectrogram")
        self.show_spec_btn.clicked.connect(self.show_spectrogram_view)

        self.show_cep_btn = QPushButton("Show Cepstrogram")
        self.show_cep_btn.clicked.connect(self.show_cepstrogram_view)

        self.show_wavelet_btn = QPushButton("Show Wavelet")
        self.show_wavelet_btn.clicked.connect(self.show_wavelet_view)

        self.lpc_synth_btn = QPushButton("Synthesize LPC")
        self.lpc_synth_btn.clicked.connect(self.synthesize_lpc_audio)

        self.play_lpc_btn = QPushButton("Play LPC")
        self.play_lpc_btn.clicked.connect(self.play_lpc_audio)

        for btn in [
            self.record_btn, self.segment_btn, self.clear_segments_btn,
            self.save_btn, self.play_btn, self.compare_btn,
            self.show_spec_btn, self.show_cep_btn, self.show_wavelet_btn,
            self.lpc_synth_btn, self.play_lpc_btn,
        ]:
            btn.setMinimumWidth(120)

        actions_group = QGroupBox("Actions")
        actions_layout = QGridLayout(actions_group)
        actions_layout.addWidget(self.record_btn, 0, 0)
        actions_layout.addWidget(self.segment_btn, 0, 1)
        actions_layout.addWidget(self.clear_segments_btn, 0, 2)
        actions_layout.addWidget(self.play_btn, 0, 3)
        actions_layout.addWidget(self.save_btn, 1, 0)
        actions_layout.addWidget(self.compare_btn, 1, 1)
        actions_layout.addWidget(self.show_spec_btn, 1, 2)
        actions_layout.addWidget(self.show_cep_btn, 1, 3)
        actions_layout.addWidget(self.show_wavelet_btn, 2, 0)
        actions_layout.addWidget(self.lpc_synth_btn, 2, 1)
        actions_layout.addWidget(self.play_lpc_btn, 2, 2)
        panel_layout.addWidget(actions_group)

        mode_group = QGroupBox("Modes")
        mode_layout = QFormLayout(mode_group)
        mode_layout.addRow("Segmentation method", self.method_combo)
        mode_layout.addRow("Feature extraction", self.feature_combo)
        mode_layout.addRow("Segment selection", self.segment_pick_combo)
        mode_layout.addRow("Recognition backend", self.recognition_backend_combo)
        panel_layout.addWidget(mode_group)

        self.advanced_toggle_btn = QToolButton()
        self.advanced_toggle_btn.setText("Show Advanced Parameters")
        self.advanced_toggle_btn.setCheckable(True)
        self.advanced_toggle_btn.toggled.connect(self.toggle_advanced_params)
        panel_layout.addWidget(self.advanced_toggle_btn)

        params_group = QGroupBox("DSP Parameters")
        self.params_group = params_group
        params_layout = QGridLayout(params_group)
        row = 0

        params_layout.addWidget(QLabel("Preset"), row, 0)
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(["Custom", "Quiet Room (Recommended)", "Noisy Room", "Fast Speech"])
        params_layout.addWidget(self.preset_combo, row, 1)
        self.apply_preset_btn = QPushButton("Apply Preset")
        self.apply_preset_btn.clicked.connect(self.apply_preset)
        params_layout.addWidget(self.apply_preset_btn, row, 2)
        row += 1

        params_layout.addWidget(QLabel("Frame ms"), row, 0)
        self.frame_ms_spin = QDoubleSpinBox()
        self.frame_ms_spin.setRange(10.0, 60.0)
        self.frame_ms_spin.setDecimals(1)
        self.frame_ms_spin.setSingleStep(1.0)
        self.frame_ms_spin.setValue(DEFAULT_FRAME_MS)
        params_layout.addWidget(self.frame_ms_spin, row, 1)
        params_layout.addWidget(QLabel("Rec: 20-40 (30 default)"), row, 2)
        row += 1

        params_layout.addWidget(QLabel("Hop ms"), row, 0)
        self.hop_ms_spin = QDoubleSpinBox()
        self.hop_ms_spin.setRange(5.0, 30.0)
        self.hop_ms_spin.setDecimals(1)
        self.hop_ms_spin.setSingleStep(1.0)
        self.hop_ms_spin.setValue(DEFAULT_HOP_MS)
        params_layout.addWidget(self.hop_ms_spin, row, 1)
        params_layout.addWidget(QLabel("Rec: 5-15 (10 default)"), row, 2)
        row += 1

        params_layout.addWidget(QLabel("Pre-emphasis"), row, 0)
        self.pre_emphasis_spin = QDoubleSpinBox()
        self.pre_emphasis_spin.setRange(0.0, 1.0)
        self.pre_emphasis_spin.setDecimals(2)
        self.pre_emphasis_spin.setSingleStep(0.01)
        self.pre_emphasis_spin.setValue(DEFAULT_PRE_EMPHASIS)
        params_layout.addWidget(self.pre_emphasis_spin, row, 1)
        params_layout.addWidget(QLabel("Rec: 0.95-0.98 (0.97 default)"), row, 2)
        row += 1

        params_layout.addWidget(QLabel("Energy th ratio"), row, 0)
        self.energy_th_spin = QDoubleSpinBox()
        self.energy_th_spin.setRange(0.01, 0.50)
        self.energy_th_spin.setDecimals(2)
        self.energy_th_spin.setSingleStep(0.01)
        self.energy_th_spin.setValue(0.10)
        params_layout.addWidget(self.energy_th_spin, row, 1)
        params_layout.addWidget(QLabel("Rec: 0.05-0.20"), row, 2)
        row += 1

        params_layout.addWidget(QLabel("ZCR th ratio"), row, 0)
        self.zcr_th_spin = QDoubleSpinBox()
        self.zcr_th_spin.setRange(0.01, 0.50)
        self.zcr_th_spin.setDecimals(2)
        self.zcr_th_spin.setSingleStep(0.01)
        self.zcr_th_spin.setValue(0.10)
        params_layout.addWidget(self.zcr_th_spin, row, 1)
        params_layout.addWidget(QLabel("Rec: 0.05-0.20"), row, 2)
        row += 1

        params_layout.addWidget(QLabel("Entropy th ratio"), row, 0)
        self.entropy_th_spin = QDoubleSpinBox()
        self.entropy_th_spin.setRange(0.01, 0.50)
        self.entropy_th_spin.setDecimals(2)
        self.entropy_th_spin.setSingleStep(0.01)
        self.entropy_th_spin.setValue(0.10)
        params_layout.addWidget(self.entropy_th_spin, row, 1)
        params_layout.addWidget(QLabel("Rec: 0.05-0.20"), row, 2)
        row += 1

        params_layout.addWidget(QLabel("Onset pre-roll ms"), row, 0)
        self.onset_preroll_spin = QDoubleSpinBox()
        self.onset_preroll_spin.setRange(0.0, 200.0)
        self.onset_preroll_spin.setDecimals(0)
        self.onset_preroll_spin.setSingleStep(5.0)
        self.onset_preroll_spin.setValue(ONSET_PREROLL_MS)
        params_layout.addWidget(self.onset_preroll_spin, row, 1)
        params_layout.addWidget(QLabel("Rec: 30-80 (50 default)"), row, 2)
        row += 1

        params_layout.addWidget(QLabel("Fricative band low Hz"), row, 0)
        self.fricative_band_low_spin = QSpinBox()
        self.fricative_band_low_spin.setRange(600, 3500)
        self.fricative_band_low_spin.setSingleStep(100)
        self.fricative_band_low_spin.setValue(int(FRICATIVE_BAND_LOW_HZ))
        params_layout.addWidget(self.fricative_band_low_spin, row, 1)
        params_layout.addWidget(QLabel("Rec @8kHz: 1400-2400 (1800 default)"), row, 2)
        row += 1

        params_layout.addWidget(QLabel("LPC order"), row, 0)
        self.lpc_order_spin = QSpinBox()
        self.lpc_order_spin.setRange(6, 24)
        self.lpc_order_spin.setValue(DEFAULT_LPC_ORDER)
        params_layout.addWidget(self.lpc_order_spin, row, 1)
        params_layout.addWidget(QLabel("Rec @8kHz: 10-14 (12 default)"), row, 2)
        row += 1

        params_layout.addWidget(QLabel("Wavelet scales"), row, 0)
        wavelet_layout = QHBoxLayout()
        self.wavelet_min_scale_spin = QSpinBox()
        self.wavelet_min_scale_spin.setRange(1, 64)
        self.wavelet_min_scale_spin.setValue(DEFAULT_WAVELET_MIN_SCALE)
        self.wavelet_max_scale_spin = QSpinBox()
        self.wavelet_max_scale_spin.setRange(1, 64)
        self.wavelet_max_scale_spin.setValue(DEFAULT_WAVELET_MAX_SCALE)
        wavelet_layout.addWidget(self.wavelet_min_scale_spin)
        wavelet_layout.addWidget(QLabel("to"))
        wavelet_layout.addWidget(self.wavelet_max_scale_spin)
        params_layout.addLayout(wavelet_layout, row, 1)
        params_layout.addWidget(QLabel("Rec: 6-24"), row, 2)
        row += 1

        params_layout.addWidget(QLabel("HMM states"), row, 0)
        self.hmm_states_spin = QSpinBox()
        self.hmm_states_spin.setRange(2, 12)
        self.hmm_states_spin.setValue(5)
        params_layout.addWidget(self.hmm_states_spin, row, 1)
        params_layout.addWidget(QLabel("Rec: 4-8"), row, 2)
        row += 1

        params_layout.addWidget(QLabel("Codebook size"), row, 0)
        self.codebook_size_spin = QSpinBox()
        self.codebook_size_spin.setRange(8, 128)
        self.codebook_size_spin.setValue(32)
        params_layout.addWidget(self.codebook_size_spin, row, 1)
        params_layout.addWidget(QLabel("Discrete HMM: 16-64"), row, 2)
        row += 1

        params_layout.addWidget(QLabel("HMM iterations"), row, 0)
        self.hmm_iters_spin = QSpinBox()
        self.hmm_iters_spin.setRange(1, 40)
        self.hmm_iters_spin.setValue(10)
        params_layout.addWidget(self.hmm_iters_spin, row, 1)
        params_layout.addWidget(QLabel("Rec: 5-15"), row, 2)
        panel_layout.addWidget(params_group)
        self.params_group.setVisible(False)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        panel_layout.addWidget(self.status_label)

    def _build_kalman_page(self, page: QWidget):
        """Build Kalman speech-following demo page."""
        layout = QVBoxLayout(page)

        self.kalman_figure = Figure(figsize=(6, 3))
        self.kalman_canvas = FigureCanvas(self.kalman_figure)
        layout.addWidget(self.kalman_canvas, stretch=3)
        self.kalman_ax = self.kalman_figure.add_subplot(111)
        self.kalman_ax.set_title("Kalman Speech Following")
        self.kalman_ax.set_xlabel("Time (s)")
        self.kalman_ax.set_ylabel("Normalized Energy")

        controls_group = QGroupBox("Kalman Demo Controls")
        controls_layout = QGridLayout(controls_group)
        layout.addWidget(controls_group, stretch=1)

        controls_layout.addWidget(QLabel("Source"), 0, 0)
        self.kalman_source_combo = QComboBox()
        self.kalman_source_combo.addItems(["auto-best segment", "manual segment", "whole recording"])
        controls_layout.addWidget(self.kalman_source_combo, 0, 1)

        controls_layout.addWidget(QLabel("Process noise Q"), 1, 0)
        self.kalman_q_spin = QDoubleSpinBox()
        self.kalman_q_spin.setRange(0.000001, 1.0)
        self.kalman_q_spin.setDecimals(6)
        self.kalman_q_spin.setSingleStep(0.0001)
        self.kalman_q_spin.setValue(0.0005)
        controls_layout.addWidget(self.kalman_q_spin, 1, 1)
        controls_layout.addWidget(QLabel("Rec: 1e-5 to 1e-2"), 1, 2)

        controls_layout.addWidget(QLabel("Measurement noise R"), 2, 0)
        self.kalman_r_spin = QDoubleSpinBox()
        self.kalman_r_spin.setRange(0.000001, 1.0)
        self.kalman_r_spin.setDecimals(6)
        self.kalman_r_spin.setSingleStep(0.0001)
        self.kalman_r_spin.setValue(0.01)
        controls_layout.addWidget(self.kalman_r_spin, 2, 1)
        controls_layout.addWidget(QLabel("Rec: 1e-3 to 1e-1"), 2, 2)

        self.run_kalman_btn = QPushButton("Run Kalman Demo")
        self.run_kalman_btn.clicked.connect(self.run_kalman_demo)
        controls_layout.addWidget(self.run_kalman_btn, 3, 0)

        self.play_kalman_source_btn = QPushButton("Play Source")
        self.play_kalman_source_btn.clicked.connect(self.play_kalman_source)
        controls_layout.addWidget(self.play_kalman_source_btn, 3, 1)

        self.start_rt_kalman_btn = QPushButton("Start Live")
        self.start_rt_kalman_btn.clicked.connect(self.start_realtime_kalman)
        controls_layout.addWidget(self.start_rt_kalman_btn, 4, 0)

        self.stop_rt_kalman_btn = QPushButton("Stop Live")
        self.stop_rt_kalman_btn.clicked.connect(self.stop_realtime_kalman)
        self.stop_rt_kalman_btn.setEnabled(False)
        controls_layout.addWidget(self.stop_rt_kalman_btn, 4, 1)

        self.kalman_status_label = QLabel("Record and segment speech, then run demo.")
        self.kalman_status_label.setWordWrap(True)
        layout.addWidget(self.kalman_status_label)

    def _build_proximity_page(self, page: QWidget):
        """Build indexed proximity recognition page."""
        layout = QVBoxLayout(page)

        self.prox_figure = Figure(figsize=(6, 3))
        self.prox_canvas = FigureCanvas(self.prox_figure)
        layout.addWidget(self.prox_canvas, stretch=3)
        self.prox_ax = self.prox_figure.add_subplot(111)
        self.prox_ax.set_title("LSH Alignment Constellation")
        self.prox_ax.set_xlabel("Alignment Position")
        self.prox_ax.set_ylabel("Feature Row")

        controls_group = QGroupBox("Proximity Index Controls")
        controls = QGridLayout(controls_group)
        layout.addWidget(controls_group, stretch=1)

        controls.addWidget(QLabel("Feature type"), 0, 0)
        self.prox_feature_combo = QComboBox()
        self.prox_feature_combo.addItems(["mfcc", "bark", "lpc", "wavelet"])
        controls.addWidget(self.prox_feature_combo, 0, 1)

        controls.addWidget(QLabel("Index type"), 1, 0)
        self.prox_index_combo = QComboBox()
        self.prox_index_combo.addItems(list(INDEX_TYPES))
        controls.addWidget(self.prox_index_combo, 1, 1)

        controls.addWidget(QLabel("Top-k"), 2, 0)
        self.prox_topk_spin = QSpinBox()
        self.prox_topk_spin.setRange(1, 10)
        self.prox_topk_spin.setValue(3)
        controls.addWidget(self.prox_topk_spin, 2, 1)
        controls.addWidget(QLabel("Rec: 1-5"), 2, 2)

        controls.addWidget(QLabel("Candidate pool"), 3, 0)
        self.prox_pool_spin = QSpinBox()
        self.prox_pool_spin.setRange(4, 256)
        self.prox_pool_spin.setValue(32)
        controls.addWidget(self.prox_pool_spin, 3, 1)
        controls.addWidget(QLabel("Rec: 16-64"), 3, 2)

        self.prox_init_btn = QPushButton("Init Empty Index")
        self.prox_init_btn.clicked.connect(self.prox_init_index)
        controls.addWidget(self.prox_init_btn, 4, 0)

        self.prox_add_one_btn = QPushButton("Add Dictionary Entry")
        self.prox_add_one_btn.clicked.connect(self.prox_add_one_entry)
        controls.addWidget(self.prox_add_one_btn, 4, 1)

        self.prox_build_full_btn = QPushButton("Build Full Index")
        self.prox_build_full_btn.clicked.connect(self.prox_build_full_index)
        controls.addWidget(self.prox_build_full_btn, 4, 2)

        self.prox_save_btn = QPushButton("Save Index")
        self.prox_save_btn.clicked.connect(self.prox_save_index)
        controls.addWidget(self.prox_save_btn, 5, 0)

        self.prox_load_btn = QPushButton("Load Index")
        self.prox_load_btn.clicked.connect(self.prox_load_index)
        controls.addWidget(self.prox_load_btn, 5, 1)

        self.prox_query_btn = QPushButton("Query Indexed Recognition")
        self.prox_query_btn.clicked.connect(self.prox_query_index)
        controls.addWidget(self.prox_query_btn, 5, 2)

        controls.addWidget(QLabel("MSWC language"), 6, 0)
        self.mswc_lang_combo = QComboBox()
        self.mswc_lang_combo.addItems(["es", "en", "es+en"])
        controls.addWidget(self.mswc_lang_combo, 6, 1)
        controls.addWidget(QLabel("Max/label (0=all)"), 6, 2)

        controls.addWidget(QLabel("MSWC max per label"), 7, 0)
        self.mswc_limit_spin = QSpinBox()
        self.mswc_limit_spin.setRange(0, 5000)
        self.mswc_limit_spin.setValue(20)
        controls.addWidget(self.mswc_limit_spin, 7, 1)

        controls.addWidget(QLabel("MSWC max/language"), 8, 0)
        self.mswc_lang_cap_spin = QSpinBox()
        self.mswc_lang_cap_spin.setRange(0, 50000)
        self.mswc_lang_cap_spin.setValue(2000)
        controls.addWidget(self.mswc_lang_cap_spin, 8, 1)

        self.import_mswc_btn = QPushButton("Import MSWC -> Dictionary (MFCC)")
        self.import_mswc_btn.clicked.connect(self.import_mswc_dataset)
        controls.addWidget(self.import_mswc_btn, 9, 0, 1, 3)

        self.prox_status_label = QLabel(
            "Initialize or load an index, add dictionary words, then query with a segmented utterance."
        )
        self.prox_status_label.setWordWrap(True)
        layout.addWidget(self.prox_status_label)

        stats_group = QGroupBox("Index Stats")
        stats_layout = QVBoxLayout(stats_group)
        self.prox_stats_label = QLabel("No index loaded.")
        self.prox_stats_label.setWordWrap(True)
        stats_layout.addWidget(self.prox_stats_label)
        self.prox_refresh_stats_btn = QPushButton("Refresh Stats")
        self.prox_refresh_stats_btn.clicked.connect(self.prox_refresh_stats)
        stats_layout.addWidget(self.prox_refresh_stats_btn)
        layout.addWidget(stats_group)

    def _build_ann_page(self, page: QWidget):
        """Build ANN recognition/training page."""
        layout = QVBoxLayout(page)
        controls_group = QGroupBox("ANN Controls")
        controls = QGridLayout(controls_group)
        layout.addWidget(controls_group)

        controls.addWidget(QLabel("Feature type"), 0, 0)
        self.ann_feature_combo = QComboBox()
        self.ann_feature_combo.addItems(["mfcc", "bark", "lpc", "wavelet"])
        controls.addWidget(self.ann_feature_combo, 0, 1)

        controls.addWidget(QLabel("Hidden units"), 1, 0)
        self.ann_hidden_spin = QSpinBox()
        self.ann_hidden_spin.setRange(8, 512)
        self.ann_hidden_spin.setValue(64)
        controls.addWidget(self.ann_hidden_spin, 1, 1)
        controls.addWidget(QLabel("Rec: 32-128"), 1, 2)

        controls.addWidget(QLabel("Epochs"), 2, 0)
        self.ann_epochs_spin = QSpinBox()
        self.ann_epochs_spin.setRange(5, 1000)
        self.ann_epochs_spin.setValue(120)
        controls.addWidget(self.ann_epochs_spin, 2, 1)

        controls.addWidget(QLabel("Learning rate"), 3, 0)
        self.ann_lr_spin = QDoubleSpinBox()
        self.ann_lr_spin.setRange(0.0001, 1.0)
        self.ann_lr_spin.setDecimals(4)
        self.ann_lr_spin.setSingleStep(0.001)
        self.ann_lr_spin.setValue(0.01)
        controls.addWidget(self.ann_lr_spin, 3, 1)
        controls.addWidget(QLabel("Rec: 0.001-0.05"), 3, 2)

        controls.addWidget(QLabel("Test ratio"), 4, 0)
        self.ann_test_ratio_spin = QDoubleSpinBox()
        self.ann_test_ratio_spin.setRange(0.05, 0.5)
        self.ann_test_ratio_spin.setDecimals(2)
        self.ann_test_ratio_spin.setSingleStep(0.05)
        self.ann_test_ratio_spin.setValue(0.2)
        self.ann_test_ratio_spin.setToolTip("Used when training a new model. Test ANN always reuses its saved held-out records.")
        controls.addWidget(self.ann_test_ratio_spin, 4, 1)

        self.ann_train_btn = QPushButton("Train ANN")
        self.ann_train_btn.clicked.connect(self.ann_train_model)
        controls.addWidget(self.ann_train_btn, 5, 0)

        self.ann_test_btn = QPushButton("Test ANN")
        self.ann_test_btn.clicked.connect(self.ann_test_model)
        controls.addWidget(self.ann_test_btn, 5, 1)

        self.ann_classify_btn = QPushButton("Classify Selected Segment")
        self.ann_classify_btn.clicked.connect(self.ann_classify_segment)
        controls.addWidget(self.ann_classify_btn, 5, 2)

        self.ann_save_btn = QPushButton("Save ANN Model")
        self.ann_save_btn.clicked.connect(self.ann_save_model)
        controls.addWidget(self.ann_save_btn, 6, 0)

        self.ann_load_btn = QPushButton("Load ANN Model")
        self.ann_load_btn.clicked.connect(self.ann_load_model)
        controls.addWidget(self.ann_load_btn, 6, 1)

        self.ann_status_label = QLabel("Train ANN from dictionary entries, then classify new segmented words.")
        self.ann_status_label.setWordWrap(True)
        layout.addWidget(self.ann_status_label)
        self.ann_config_label = QLabel("Model DSP settings will appear after training/loading.")
        self.ann_config_label.setWordWrap(True)
        layout.addWidget(self.ann_config_label)

    def _build_hmm_persist_page(self, page: QWidget):
        """Build persisted-HMM training/inference page."""
        layout = QVBoxLayout(page)
        controls_group = QGroupBox("Persisted HMM Controls")
        controls = QGridLayout(controls_group)
        layout.addWidget(controls_group)

        controls.addWidget(QLabel("Feature type"), 0, 0)
        self.hmm_p_feature_combo = QComboBox()
        self.hmm_p_feature_combo.addItems(["mfcc", "bark", "lpc", "wavelet"])
        controls.addWidget(self.hmm_p_feature_combo, 0, 1)

        controls.addWidget(QLabel("Model type"), 1, 0)
        self.hmm_p_type_combo = QComboBox()
        self.hmm_p_type_combo.addItems(["discrete", "continuous"])
        controls.addWidget(self.hmm_p_type_combo, 1, 1)

        controls.addWidget(QLabel("States"), 2, 0)
        self.hmm_p_states_spin = QSpinBox()
        self.hmm_p_states_spin.setRange(2, 12)
        self.hmm_p_states_spin.setValue(5)
        controls.addWidget(self.hmm_p_states_spin, 2, 1)

        controls.addWidget(QLabel("Codebook"), 3, 0)
        self.hmm_p_codebook_spin = QSpinBox()
        self.hmm_p_codebook_spin.setRange(8, 128)
        self.hmm_p_codebook_spin.setValue(32)
        controls.addWidget(self.hmm_p_codebook_spin, 3, 1)

        controls.addWidget(QLabel("Iterations"), 4, 0)
        self.hmm_p_iters_spin = QSpinBox()
        self.hmm_p_iters_spin.setRange(1, 50)
        self.hmm_p_iters_spin.setValue(10)
        controls.addWidget(self.hmm_p_iters_spin, 4, 1)

        self.hmm_p_train_btn = QPushButton("Train Persisted HMM")
        self.hmm_p_train_btn.clicked.connect(self.hmm_p_train)
        controls.addWidget(self.hmm_p_train_btn, 5, 0)

        self.hmm_p_classify_btn = QPushButton("Classify Selected Segment")
        self.hmm_p_classify_btn.clicked.connect(self.hmm_p_classify_segment)
        controls.addWidget(self.hmm_p_classify_btn, 5, 1)

        self.hmm_p_save_btn = QPushButton("Save HMM Bundle")
        self.hmm_p_save_btn.clicked.connect(self.hmm_p_save_bundle)
        controls.addWidget(self.hmm_p_save_btn, 6, 0)

        self.hmm_p_load_btn = QPushButton("Load HMM Bundle")
        self.hmm_p_load_btn.clicked.connect(self.hmm_p_load_bundle)
        controls.addWidget(self.hmm_p_load_btn, 6, 1)

        self.hmm_p_status_label = QLabel("Train persisted HMM models or load an existing bundle for inference.")
        self.hmm_p_status_label.setWordWrap(True)
        layout.addWidget(self.hmm_p_status_label)
        self.hmm_p_config_label = QLabel("Model DSP settings will appear after training/loading.")
        self.hmm_p_config_label.setWordWrap(True)
        layout.addWidget(self.hmm_p_config_label)

    def _switch_to_recognition(self):
        if self.rt_running:
            self.stop_realtime_kalman()
        self.mode_stack.setCurrentIndex(0)

    def _switch_to_kalman(self):
        self.mode_stack.setCurrentIndex(1)

    def _switch_to_proximity(self):
        if self.rt_running:
            self.stop_realtime_kalman()
        self.mode_stack.setCurrentIndex(2)

    def _switch_to_ann(self):
        if self.rt_running:
            self.stop_realtime_kalman()
        self.mode_stack.setCurrentIndex(3)

    def _switch_to_hmm_persist(self):
        if self.rt_running:
            self.stop_realtime_kalman()
        self.mode_stack.setCurrentIndex(4)

    def _reset_realtime_kalman_buffers(self):
        self.rt_pending_samples = np.array([], dtype=np.float32)
        self.rt_time = []
        self.rt_measured = []
        self.rt_estimated = []
        self.rt_residuals = []
        self.rt_confidence = 0.0
        self.rt_frame_index = 0
        self.rt_energy_scale = 1e-12
        self.rt_kf_state = 0.0
        self.rt_kf_var = 1.0

    def start_realtime_kalman(self):
        """Start live microphone Kalman following."""
        if self.rt_running:
            return
        if not is_available():
            QMessageBox.critical(self, "Missing Dependency", "sounddevice is not installed.")
            return
        try:
            params = self._current_params()
            hop_size = int(self.fs * params["hop_ms"] / 1000.0)
            blocksize = max(128, hop_size)
            self.rt_stream = RealtimeAudioStream(self.fs, blocksize=blocksize)
            self.rt_stream.start()
            self._reset_realtime_kalman_buffers()
            self.rt_running = True
            self.rt_timer.start()
            self.start_rt_kalman_btn.setEnabled(False)
            self.stop_rt_kalman_btn.setEnabled(True)
            self.kalman_status_label.setText("Live Kalman running...")
        except Exception as exc:
            self.rt_running = False
            self.rt_stream = None
            QMessageBox.critical(self, "Live Kalman Error", str(exc))

    def stop_realtime_kalman(self):
        """Stop live microphone Kalman following."""
        if not self.rt_running and self.rt_stream is None:
            return
        self.rt_timer.stop()
        if self.rt_stream is not None:
            try:
                self.rt_stream.stop()
            except Exception:
                pass
            self.rt_stream = None
        self.rt_running = False
        self.start_rt_kalman_btn.setEnabled(True)
        self.stop_rt_kalman_btn.setEnabled(False)
        self.kalman_status_label.setText("Live Kalman stopped.")

    def _on_realtime_kalman_tick(self):
        """Process incoming microphone chunks and update Kalman plot."""
        if not self.rt_running or self.rt_stream is None:
            return
        params = self._current_params()
        frame_size = int(self.fs * params["frame_ms"] / 1000.0)
        hop_size = int(self.fs * params["hop_ms"] / 1000.0)
        q = float(self.kalman_q_spin.value())
        r = float(self.kalman_r_spin.value())

        chunks = self.rt_stream.read_chunks(max_chunks=128)
        if not chunks:
            return
        self.rt_pending_samples = np.concatenate([self.rt_pending_samples] + chunks).astype(np.float32)

        updated = False
        while self.rt_pending_samples.size >= frame_size:
            frame = self.rt_pending_samples[:frame_size]
            self.rt_pending_samples = self.rt_pending_samples[hop_size:]
            frame_emph = apply_pre_emphasis(frame, params["pre_emphasis"])
            energy = float(np.mean(frame_emph ** 2))
            self.rt_energy_scale = max(self.rt_energy_scale, energy)
            z = energy / (self.rt_energy_scale + 1e-12)

            # Scalar Kalman step.
            self.rt_kf_var = self.rt_kf_var + q
            k = self.rt_kf_var / (self.rt_kf_var + r)
            innovation = z - self.rt_kf_state
            self.rt_kf_state = self.rt_kf_state + k * innovation
            self.rt_kf_var = (1.0 - k) * self.rt_kf_var

            t = (self.rt_frame_index * hop_size + frame_size / 2) / self.fs
            self.rt_frame_index += 1
            self.rt_time.append(t)
            self.rt_measured.append(z)
            self.rt_estimated.append(self.rt_kf_state)
            self.rt_residuals.append(innovation)
            updated = True

        if not updated:
            return

        # Keep latest window for responsiveness.
        max_points = 800
        if len(self.rt_time) > max_points:
            self.rt_time = self.rt_time[-max_points:]
            self.rt_measured = self.rt_measured[-max_points:]
            self.rt_estimated = self.rt_estimated[-max_points:]
            self.rt_residuals = self.rt_residuals[-max_points:]

        residual_window = self.rt_residuals[-120:]
        if len(residual_window) >= 8:
            residual_std = float(np.std(residual_window))
            # Smaller innovation spread means the model is following measurements stably.
            self.rt_confidence = float(np.clip(100.0 * (1.0 - residual_std), 0.0, 100.0))
        else:
            self.rt_confidence = 0.0

        self.kalman_ax.clear()
        self.kalman_ax.plot(self.rt_time, self.rt_measured, label="Measured Energy", color="tab:blue", alpha=0.7)
        self.kalman_ax.plot(self.rt_time, self.rt_estimated, label="Kalman Estimate", color="tab:red", linewidth=2.0)
        self.kalman_ax.set_title(f"Kalman Speech Following (Live) - Confidence {self.rt_confidence:.1f}%")
        self.kalman_ax.set_xlabel("Time (s)")
        self.kalman_ax.set_ylabel("Normalized Energy")
        self.kalman_ax.grid(True, alpha=0.2)
        self.kalman_ax.legend(loc="upper right")
        self.kalman_canvas.draw()
        self.kalman_status_label.setText(
            f"Live Kalman running: {len(self.rt_estimated)} frames, confidence {self.rt_confidence:.1f}%."
        )

    def toggle_advanced_params(self, expanded: bool):
        """Expand/collapse advanced DSP parameter controls."""
        self.params_group.setVisible(expanded)
        self.advanced_toggle_btn.setText(
            "Hide Advanced Parameters" if expanded else "Show Advanced Parameters"
        )

    def _current_params(self) -> dict:
        """Read current DSP/segmentation parameters from UI controls."""
        return {
            "frame_ms": float(self.frame_ms_spin.value()),
            "hop_ms": float(self.hop_ms_spin.value()),
            "pre_emphasis": float(self.pre_emphasis_spin.value()),
            "energy_th": float(self.energy_th_spin.value()),
            "zcr_th": float(self.zcr_th_spin.value()),
            "entropy_th": float(self.entropy_th_spin.value()),
            "onset_preroll_ms": float(self.onset_preroll_spin.value()),
            "fricative_band_low_hz": float(self.fricative_band_low_spin.value()),
            "lpc_order": int(self.lpc_order_spin.value()),
            "wav_min": int(self.wavelet_min_scale_spin.value()),
            "wav_max": int(self.wavelet_max_scale_spin.value()),
            "hmm_states": int(self.hmm_states_spin.value()),
            "codebook_size": int(self.codebook_size_spin.value()),
            "hmm_iters": int(self.hmm_iters_spin.value()),
        }

    def apply_preset(self):
        """Apply predefined DSP parameter presets."""
        preset = self.preset_combo.currentText()
        if preset.startswith("Quiet Room"):
            self.frame_ms_spin.setValue(30.0)
            self.hop_ms_spin.setValue(10.0)
            self.pre_emphasis_spin.setValue(0.97)
            self.energy_th_spin.setValue(0.10)
            self.zcr_th_spin.setValue(0.10)
            self.entropy_th_spin.setValue(0.10)
            self.onset_preroll_spin.setValue(50.0)
            self.fricative_band_low_spin.setValue(1800)
            self.lpc_order_spin.setValue(12)
            self.wavelet_min_scale_spin.setValue(6)
            self.wavelet_max_scale_spin.setValue(24)
            self.hmm_states_spin.setValue(5)
            self.codebook_size_spin.setValue(32)
            self.hmm_iters_spin.setValue(10)
        elif preset == "Noisy Room":
            self.frame_ms_spin.setValue(35.0)
            self.hop_ms_spin.setValue(12.0)
            self.pre_emphasis_spin.setValue(0.97)
            self.energy_th_spin.setValue(0.14)
            self.zcr_th_spin.setValue(0.14)
            self.entropy_th_spin.setValue(0.14)
            self.onset_preroll_spin.setValue(65.0)
            self.fricative_band_low_spin.setValue(1600)
            self.lpc_order_spin.setValue(12)
            self.wavelet_min_scale_spin.setValue(8)
            self.wavelet_max_scale_spin.setValue(28)
            self.hmm_states_spin.setValue(6)
            self.codebook_size_spin.setValue(40)
            self.hmm_iters_spin.setValue(12)
        elif preset == "Fast Speech":
            self.frame_ms_spin.setValue(25.0)
            self.hop_ms_spin.setValue(8.0)
            self.pre_emphasis_spin.setValue(0.97)
            self.energy_th_spin.setValue(0.10)
            self.zcr_th_spin.setValue(0.10)
            self.entropy_th_spin.setValue(0.10)
            self.onset_preroll_spin.setValue(40.0)
            self.fricative_band_low_spin.setValue(2000)
            self.lpc_order_spin.setValue(12)
            self.wavelet_min_scale_spin.setValue(6)
            self.wavelet_max_scale_spin.setValue(22)
            self.hmm_states_spin.setValue(5)
            self.codebook_size_spin.setValue(28)
            self.hmm_iters_spin.setValue(8)
        self.status_label.setText(f"Preset applied: {preset}")

    def _extract_features_by_type(self, samples: np.ndarray, feature_type: str, params: dict) -> np.ndarray:
        """Extract feature matrix from samples according to selected feature type."""
        if feature_type == "mfcc":
            return compute_mfcc(
                samples,
                self.fs,
                num_filters=DEFAULT_MEL_FILTERS,
                num_ceps=DEFAULT_MEL_FILTERS,
                frame_ms=params["frame_ms"],
                hop_ms=params["hop_ms"],
                fmin=DEFAULT_MEL_FMIN_HZ,
                fmax=DEFAULT_MEL_FMAX_HZ,
                pre_emphasis=params["pre_emphasis"],
            )
        if feature_type == "bark":
            return compute_bark_band_energies(
                samples,
                self.fs,
                frame_ms=params["frame_ms"],
                hop_ms=params["hop_ms"],
                pre_emphasis=params["pre_emphasis"],
            )
        if feature_type == "lpc":
            return compute_lpc_features(
                samples,
                self.fs,
                order=params["lpc_order"],
                frame_ms=params["frame_ms"],
                hop_ms=params["hop_ms"],
                pre_emphasis=params["pre_emphasis"],
            )
        return compute_wavelet_features(
            samples,
            self.fs,
            min_scale=params["wav_min"],
            max_scale=params["wav_max"],
            frame_ms=params["frame_ms"],
            hop_ms=params["hop_ms"],
            pre_emphasis=params["pre_emphasis"],
        )

    def _confirm_legacy_extraction(self, config: dict, assumptions: tuple) -> bool:
        """Require acknowledgement before training with incomplete extraction provenance."""
        answer = QMessageBox.question(
            self, "Legacy extraction assumptions",
            "Some dictionary records have missing DSP metadata. Their actual settings cannot be verified.\n\n"
            + format_extraction_config(config, assumptions)
            + "\n\nTrain using these assumptions? Regenerate features if they are incorrect.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _extract_model_features(self, samples: np.ndarray, feature_type: str, config: Optional[dict], expected_dim: Optional[int]) -> Optional[np.ndarray]:
        """Saved models own extraction settings; unknown legacy settings require explicit consent."""
        if config is None:
            params = self._current_params()
            config = default_extraction_config(feature_type)
            config.update(sampling_rate_hz=self.fs, frame_ms=params["frame_ms"],
                          hop_ms=params["hop_ms"], pre_emphasis=params["pre_emphasis"])
            if feature_type == "mfcc":
                config["n_fft"] = int(self.fs * params["frame_ms"] / 1000)
            elif feature_type == "lpc":
                config["order"] = params["lpc_order"]
            elif feature_type == "wavelet":
                config.update(min_scale=params["wav_min"], max_scale=params["wav_max"])
            config = validate_extraction_config(config, feature_type, expected_dim)
            answer = QMessageBox.question(
                self, "Unknown model extraction settings",
                "This legacy model does not record its DSP settings. Retraining is recommended.\n\n"
                + format_extraction_config(config)
                + "\n\nUse these CURRENT settings for this query only? Compatibility cannot be verified.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return None
        config = validate_extraction_config(config, feature_type, expected_dim)
        return extract_with_config(samples, self.fs, config)

    def _proximity_index_path(self) -> str:
        """Build default disk path for current proximity index selection."""
        feature_type = self.prox_feature_combo.currentText()
        index_type = self.prox_index_combo.currentText()
        out_dir = os.path.join(os.getcwd(), "proximity_indexes")
        os.makedirs(out_dir, exist_ok=True)
        return os.path.join(out_dir, f"{index_type}_{feature_type}.pidx.gz")

    def _format_bytes(self, value: float) -> str:
        """Human-readable memory size string."""
        units = ["B", "KB", "MB", "GB"]
        v = float(max(0.0, value))
        idx = 0
        while v >= 1024.0 and idx < len(units) - 1:
            v /= 1024.0
            idx += 1
        return f"{v:.2f} {units[idx]}"

    def prox_refresh_stats(self):
        """Refresh proximity index stats panel."""
        manager = self.prox_index_manager
        if manager is None or not manager.items:
            self.prox_stats_label.setText("No index loaded.")
            return
        stats = manager.get_stats()
        label_summary = ", ".join(
            f"{lab}:{cnt}" for lab, cnt in sorted(stats["label_counts"].items())[:8]
        )
        if len(stats["label_counts"]) > 8:
            label_summary += ", ..."
        self.prox_stats_label.setText(
            "\n".join(
                [
                    f"Index: {stats['index_type']} | Feature: {stats['feature_type']}",
                    f"Items: {stats['items']} | Labels: {stats['labels']} | Dim: {stats['feature_dims']}",
                    f"Frames total: {stats['total_frames']} | Avg frames/item: {stats['avg_frames_per_item']:.1f}",
                    f"Data memory: {self._format_bytes(stats['data_bytes'])}",
                    f"Index state: {self._format_bytes(stats['index_state_bytes'])}",
                    f"Estimated total: {self._format_bytes(stats['estimated_total_bytes'])}",
                    f"Last build: {self.prox_last_build_ms:.1f} ms | Last load: {self.prox_last_load_ms:.1f} ms | Last query: {self.prox_last_query_ms:.1f} ms",
                    f"Labels detail: {label_summary if label_summary else 'n/a'}",
                ]
            )
        )

    def _ensure_proximity_manager(self, reset_if_mismatch: bool = False) -> ProximityIndexManager:
        """Ensure proximity manager exists and matches selected feature/index types."""
        feature_type = self.prox_feature_combo.currentText()
        index_type = self.prox_index_combo.currentText()
        if self.prox_index_manager is None:
            self.prox_index_manager = ProximityIndexManager(feature_type=feature_type, index_type=index_type)
            return self.prox_index_manager
        if (
            self.prox_index_manager.feature_type != feature_type
            or self.prox_index_manager.index_type != index_type
        ):
            if reset_if_mismatch:
                self.prox_index_manager.reset(feature_type=feature_type, index_type=index_type)
            else:
                self.prox_index_manager = ProximityIndexManager(feature_type=feature_type, index_type=index_type)
        return self.prox_index_manager

    def prox_init_index(self):
        """Initialize an empty proximity index for current UI selections."""
        manager = self._ensure_proximity_manager(reset_if_mismatch=True)
        manager.reset(
            feature_type=self.prox_feature_combo.currentText(),
            index_type=self.prox_index_combo.currentText(),
        )
        self.prox_ax.clear()
        self.prox_ax.set_title("LSH Alignment Constellation")
        self.prox_ax.set_xlabel("Alignment Position")
        self.prox_ax.set_ylabel("Feature Row")
        self.prox_canvas.draw()
        self.prox_status_label.setText(
            f"Initialized empty index ({manager.index_type}, feature={manager.feature_type})."
        )
        self.prox_last_build_ms = 0.0
        self.prox_last_query_ms = 0.0
        self.prox_refresh_stats()

    def _show_dictionary_error(self, action: str, error: Exception) -> None:
        QMessageBox.critical(
            self, "Dictionary error",
            f"Cannot {action}.\n\n{error}\n\n"
            "The dictionary has not been overwritten. Restore a valid backup or "
            "repair the file before retrying.",
        )

    def _load_dictionary_for_action(self) -> Optional[List[dict]]:
        try:
            return load_dictionary(self.dictionary_file)
        except (DictionaryCorruptionError, OSError) as error:
            self._show_dictionary_error("read the dictionary", error)
            return None

    def prox_add_one_entry(self):
        """Add one dictionary entry into the current proximity index."""
        dictionary = self._load_dictionary_for_action()
        if dictionary is None:
            return
        if not dictionary:
            QMessageBox.warning(self, "No dictionary", "Dictionary is empty. Save some words first.")
            return
        manager = self._ensure_proximity_manager(reset_if_mismatch=False)
        if (
            manager.feature_type != self.prox_feature_combo.currentText()
            or manager.index_type != self.prox_index_combo.currentText()
        ):
            QMessageBox.information(
                self,
                "Index mismatch",
                "Feature/index selection changed. Click 'Init Empty Index' before adding entries.",
            )
            return

        indexed_sources = {item.source_index for item in manager.items.values() if item.source_index >= 0}
        feature_type = self.prox_feature_combo.currentText()
        options = []
        option_idxs = []
        for idx, entry in enumerate(dictionary):
            if entry.get("feature_type", "mfcc") != feature_type:
                continue
            if idx in indexed_sources:
                continue
            options.append(f"{idx}: {entry.get('label', f'entry_{idx}')}")
            option_idxs.append(idx)
        if not options:
            QMessageBox.information(self, "No pending entries", "No remaining dictionary entries to add.")
            return

        choice, ok = QInputDialog.getItem(
            self,
            "Add Dictionary Entry",
            "Select one entry to insert:",
            options,
            0,
            False,
        )
        if not ok:
            return
        src_idx = option_idxs[options.index(choice)]
        try:
            inserted = manager.add_dictionary_entry(dictionary[src_idx], source_index=src_idx)
        except (TypeError, ValueError) as error:
            QMessageBox.warning(self, "Incompatible index entry", str(error))
            return
        if not inserted:
            QMessageBox.warning(self, "Skipped", "Selected dictionary entry has invalid feature data.")
            return
        self.prox_status_label.setText(
            f"Inserted one entry. Indexed words: {len(manager.items)}."
        )
        self.prox_refresh_stats()

    def prox_build_full_index(self):
        """Build index from all dictionary entries matching selected feature type."""
        dictionary = self._load_dictionary_for_action()
        if dictionary is None:
            return
        if not dictionary:
            QMessageBox.warning(self, "No dictionary", "Dictionary is empty. Save some words first.")
            return
        t0 = time.perf_counter()
        manager = ProximityIndexManager(
            feature_type=self.prox_feature_combo.currentText(),
            index_type=self.prox_index_combo.currentText(),
        )
        try:
            added = manager.ingest_dictionary(dictionary)
        except (TypeError, ValueError) as error:
            QMessageBox.warning(self, "Incompatible dictionary", str(error))
            return
        self.prox_index_manager = manager
        self.prox_last_build_ms = (time.perf_counter() - t0) * 1000.0
        self.prox_status_label.setText(
            f"Built index: {added} entries ({manager.index_type}, feature={manager.feature_type}) in {self.prox_last_build_ms:.1f} ms."
        )
        self.prox_refresh_stats()

    def prox_save_index(self):
        """Save active proximity index to compressed disk format."""
        manager = self._ensure_proximity_manager(reset_if_mismatch=False)
        if not manager.items:
            QMessageBox.information(self, "Empty index", "No indexed words to save.")
            return
        path = self._proximity_index_path()
        try:
            manager.save(path)
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "Could not save index", str(error))
            return
        self.prox_status_label.setText(f"Index saved to {path}")
        self.prox_refresh_stats()

    def prox_load_index(self):
        """Load proximity index from compressed disk format."""
        path = self._proximity_index_path()
        if not os.path.exists(path):
            QMessageBox.warning(self, "Missing index", f"No index file found at:\n{path}")
            return
        t0 = time.perf_counter()
        try:
            manager = ProximityIndexManager.load(path)
        except (ValueError, TypeError, KeyError, OSError, EOFError) as error:
            QMessageBox.warning(self, "Could not load index", str(error))
            return
        self.prox_last_load_ms = (time.perf_counter() - t0) * 1000.0
        self.prox_index_manager = manager
        self.prox_feature_combo.setCurrentText(manager.feature_type)
        self.prox_index_combo.setCurrentText(manager.index_type)
        self.prox_status_label.setText(
            f"Loaded index: {len(manager.items)} entries ({manager.index_type}, feature={manager.feature_type}) in {self.prox_last_load_ms:.1f} ms."
        )
        self.prox_refresh_stats()

    def prox_query_index(self):
        """Query indexed dictionary words using selected segmented utterance."""
        if self.audio_data.size == 0:
            QMessageBox.warning(self, "No audio", "Record audio before querying.")
            return
        if not self.segments:
            QMessageBox.warning(self, "No segments", "Segment audio before querying.")
            return
        manager = self._ensure_proximity_manager(reset_if_mismatch=False)
        if not manager.items:
            QMessageBox.warning(self, "No index", "Build or load an index first.")
            return
        if (
            manager.feature_type != self.prox_feature_combo.currentText()
            or manager.index_type != self.prox_index_combo.currentText()
        ):
            QMessageBox.information(
                self,
                "Index mismatch",
                "Current selection differs from loaded index. Load/rebuild index for current selection.",
            )
            return

        seg_idx = self._select_segment_index("query indexed recognition")
        if seg_idx < 0:
            return
        start, end = self.segments[seg_idx]
        config = manager.extraction_config
        if config is None:
            QMessageBox.warning(self, "Unknown index extraction settings", "Rebuild this index from the dictionary.")
            return
        if manager.extraction_assumptions and not self._confirm_legacy_extraction(config, manager.extraction_assumptions):
            return
        t0 = time.perf_counter()
        try:
            features = extract_with_config(self.audio_data[start:end], self.fs, config)
            if features.size == 0:
                QMessageBox.information(self, "No features", "Could not extract features from selected segment.")
                return
            result = manager.query(
                features,
                top_k=int(self.prox_topk_spin.value()),
                candidate_pool=int(self.prox_pool_spin.value()),
                extraction_config=config,
            )
        except (TypeError, ValueError) as error:
            QMessageBox.warning(self, "Incompatible index query", str(error))
            return
        self.prox_last_query_ms = (time.perf_counter() - t0) * 1000.0
        matches = result.get("matches", [])
        if not matches:
            QMessageBox.information(self, "No match", "No matches returned by index.")
            return

        lines = [
            f"{i + 1}. {m['label']} (DTW={m['distance']:.3f}, item_id={m['item_id']})"
            for i, m in enumerate(matches)
        ]
        QMessageBox.information(
            self,
            "Indexed Recognition",
            (
                f"Index type: {manager.index_type}\n"
                f"Feature type: {manager.feature_type}\n"
                f"Candidates evaluated: {result.get('candidate_count', 0)}\n\n"
                + "\n".join(lines)
            ),
        )
        self.prox_status_label.setText(
            f"Best match: {matches[0]['label']} (DTW={matches[0]['distance']:.3f}) in {self.prox_last_query_ms:.1f} ms."
        )
        self.prox_refresh_stats()

        alignment = result.get("lsh_alignment")
        if alignment and isinstance(alignment.get("constellation"), list):
            matrix = np.array(alignment["constellation"], dtype=float)
            self.prox_ax.clear()
            self.prox_ax.imshow(matrix, origin="lower", aspect="auto", cmap="magma")
            self.prox_ax.set_title(
                f"LSH Constellation vs {alignment.get('best_label', '?')} (DTW={alignment.get('distance', np.nan):.3f})"
            )
            self.prox_ax.set_xlabel("Alignment Position")
            self.prox_ax.set_ylabel("Feature Row")
            self.prox_canvas.draw()

    def import_mswc_dataset(self):
        """Import MSWC utterances into dictionary as MFCC entries."""
        dataset_root = os.path.join(os.getcwd(), "mswc_microset")
        if not os.path.isdir(dataset_root):
            QMessageBox.warning(self, "Dataset missing", f"MSWC dataset folder not found:\n{dataset_root}")
            return
        params = self._current_params()
        lang_sel = self.mswc_lang_combo.currentText()
        langs = ("es", "en") if lang_sel == "es+en" else (lang_sel,)
        max_per_label = int(self.mswc_limit_spin.value())
        if max_per_label <= 0:
            max_per_label = None
        max_per_lang = int(self.mswc_lang_cap_spin.value())
        if max_per_lang <= 0:
            max_per_lang = None

        self.prox_status_label.setText("Importing MSWC to dictionary (MFCC)...")
        self.repaint()
        try:
            stats = import_mswc_to_dictionary(
                dictionary_path=self.dictionary_file,
                dataset_root=dataset_root,
                fs=self.fs,
                frame_ms=params["frame_ms"],
                hop_ms=params["hop_ms"],
                pre_emphasis=params["pre_emphasis"],
                languages=langs,
                max_per_label=max_per_label,
                max_total_per_language=max_per_lang,
            )
        except (DictionaryCorruptionError, OSError) as error:
            self.prox_status_label.setText("MSWC import stopped; dictionary unchanged.")
            self._show_dictionary_error("import MSWC utterances", error)
            return
        self.prox_status_label.setText(
            f"MSWC import done: +{stats['added']} entries, skipped existing={stats['skipped_existing']}, invalid={stats['skipped_invalid']}."
        )
        QMessageBox.information(
            self,
            "MSWC Import",
            (
                f"Added: {stats['added']}\n"
                f"Skipped existing: {stats['skipped_existing']}\n"
                f"Skipped invalid: {stats['skipped_invalid']}\n"
                f"Labels touched: {stats['labels_touched']}\n"
                f"Candidates scanned: {stats['total_candidates']}"
            ),
        )

    def _ann_model_path(self) -> str:
        out_dir = os.path.join(os.getcwd(), "trained_models")
        os.makedirs(out_dir, exist_ok=True)
        return os.path.join(out_dir, f"ann_{self.ann_feature_combo.currentText()}.ann.gz")

    def _hmm_bundle_path(self) -> str:
        out_dir = os.path.join(os.getcwd(), "trained_models")
        os.makedirs(out_dir, exist_ok=True)
        feature = self.hmm_p_feature_combo.currentText()
        mtype = self.hmm_p_type_combo.currentText()
        return os.path.join(out_dir, f"hmm_{mtype}_{feature}.hmm.gz")

    def ann_train_model(self):
        """Train ANN model from dictionary entries."""
        dictionary = self._load_dictionary_for_action()
        if dictionary is None:
            return
        if not dictionary:
            QMessageBox.warning(self, "No dictionary", "Dictionary is empty. Import/save entries first.")
            return
        feature_type = self.ann_feature_combo.currentText()
        try:
            dataset = prepare_ann_dataset(dictionary, feature_type)
        except ValueError as error:
            QMessageBox.warning(self, "Invalid ANN data", str(error))
            return
        X, y, idx_to_label = dataset.X, dataset.y, dataset.idx_to_label
        if X.size == 0 or y.size == 0 or len(idx_to_label) < 2:
            QMessageBox.warning(self, "Insufficient data", "Need at least 2 labels for ANN training.")
            return
        if dataset.extraction_assumptions and not self._confirm_legacy_extraction(
            dataset.extraction_config, dataset.extraction_assumptions,
        ):
            return
        try:
            split, tr_idx, te_idx = create_ann_evaluation_split(
                dataset, test_ratio=float(self.ann_test_ratio_spin.value()), seed=13,
            )
        except ValueError as error:
            QMessageBox.warning(self, "Invalid ANN split", str(error))
            return
        split_scope = "speaker-disjoint" if split.version == 2 else "recording-only; speakers may overlap"
        model, history = train_ann(
            X_train=X[tr_idx],
            y_train=y[tr_idx],
            idx_to_label=idx_to_label,
            feature_type=feature_type,
            hidden_dim=int(self.ann_hidden_spin.value()),
            epochs=int(self.ann_epochs_spin.value()),
            lr=float(self.ann_lr_spin.value()),
            batch_size=16,
            seed=13,
            extraction_config=dataset.extraction_config,
            extraction_assumptions=dataset.extraction_assumptions,
        )
        model.evaluation_split = split
        self.ann_model = model
        self.ann_config_label.setText(format_extraction_config(model.extraction_config, model.extraction_assumptions))
        if te_idx.size > 0:
            self.ann_last_test_metrics = evaluate_ann(model, X[te_idx], y[te_idx])
            test_summary = f"test_acc={self.ann_last_test_metrics['accuracy']:.3f} (samples={te_idx.size})"
        else:
            self.ann_last_test_metrics = None
            test_summary = "test_acc=n/a (not enough separable evaluation examples)"
        training_only_count = len(set(y) - set(y[te_idx]))
        self.ann_status_label.setText(
            f"ANN trained: train_samples={tr_idx.size}, labels={len(idx_to_label)}, "
            f"final_train_acc={history['acc'][-1]:.3f}, {test_summary}. "
            f"Training-only labels={training_only_count}. Split: {split_scope}."
        )

    def ann_test_model(self):
        """Evaluate exactly the model's saved held-out records and vocabulary."""
        if self.ann_model is None:
            QMessageBox.warning(self, "No ANN model", "Train or load ANN model first.")
            return
        self.ann_last_test_metrics = None
        dictionary = self._load_dictionary_for_action()
        if dictionary is None:
            return
        try:
            X_test, y_test = resolve_ann_test_set(self.ann_model, dictionary)
        except ValueError as error:
            self.ann_status_label.setText(f"ANN test unavailable: {error}")
            QMessageBox.warning(self, "ANN test unavailable", str(error))
            return
        if y_test.size == 0:
            self.ann_status_label.setText("ANN test unavailable: saved split has no held-out samples.")
            QMessageBox.warning(self, "No test samples", "Add separable recordings or speakers for each label, then retrain.")
            return
        metrics = evaluate_ann(self.ann_model, X_test, y_test)
        split_scope = ("speaker-disjoint" if self.ann_model.evaluation_split.version == 2
                       else "recording-only; speakers may overlap")
        self.ann_last_test_metrics = metrics
        self.ann_status_label.setText(
            f"ANN held-out test: accuracy={metrics['accuracy']:.3f}, loss={metrics['loss']:.4f}, "
            f"samples={y_test.size} ({split_scope}, seed={self.ann_model.evaluation_split.seed})."
        )

    def ann_save_model(self):
        """Save ANN model to disk."""
        if self.ann_model is None:
            QMessageBox.warning(self, "No ANN model", "Train or load ANN model first.")
            return
        path = self._ann_model_path()
        save_ann_model(self.ann_model, path)
        self.ann_status_label.setText(f"ANN model saved: {path}")

    def ann_load_model(self):
        """Load ANN model from disk."""
        path = self._ann_model_path()
        if not os.path.exists(path):
            QMessageBox.warning(self, "Missing model", f"ANN model file not found:\n{path}")
            return
        try:
            model = load_ann_model(path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Cannot load ANN", str(error))
            return
        self.ann_model = model
        self.ann_last_test_metrics = None
        self.ann_feature_combo.setCurrentText(self.ann_model.feature_type)
        self.ann_config_label.setText(format_extraction_config(model.extraction_config, model.extraction_assumptions))
        split_summary = "saved held-out split available" if model.evaluation_split is not None else "legacy model; retrain to enable Test ANN"
        self.ann_status_label.setText(
            f"ANN model loaded: feature={self.ann_model.feature_type}, hidden={self.ann_model.hidden_dim}, "
            f"classes={self.ann_model.n_classes}; {split_summary}."
        )

    def ann_classify_segment(self):
        """Classify selected segment with trained ANN."""
        if self.ann_model is None:
            QMessageBox.warning(self, "No ANN model", "Train or load ANN model first.")
            return
        if self.audio_data.size == 0 or not self.segments:
            QMessageBox.warning(self, "No segment", "Record and segment audio first.")
            return
        seg_idx = self._select_segment_index("classify with ANN")
        if seg_idx < 0:
            return
        start, end = self.segments[seg_idx]
        try:
            feats = self._extract_model_features(
                self.audio_data[start:end], self.ann_model.feature_type,
                self.ann_model.extraction_config, self.ann_model.input_dim // 2,
            )
        except ValueError as error:
            QMessageBox.warning(self, "Incompatible ANN extraction", str(error))
            return
        if feats is None:
            return
        if feats.size == 0:
            QMessageBox.warning(self, "No features", "Feature extraction failed for selected segment.")
            return
        vec = feature_matrix_to_vector(feats)
        label, conf = classify_query_vector(self.ann_model, vec)
        self.ann_status_label.setText(f"ANN prediction: {label} (confidence={conf:.3f}).")
        QMessageBox.information(self, "ANN Recognition", f"Predicted label: {label}\nConfidence: {conf:.3f}")

    def hmm_p_train(self):
        """Train persisted HMM bundle from dictionary entries."""
        dictionary = self._load_dictionary_for_action()
        if dictionary is None:
            return
        if not dictionary:
            QMessageBox.warning(self, "No dictionary", "Dictionary is empty. Import/save entries first.")
            return
        feature_type = self.hmm_p_feature_combo.currentText()
        model_type = self.hmm_p_type_combo.currentText()
        try:
            _, config, assumptions = collect_feature_records(dictionary, feature_type)
            if assumptions and not self._confirm_legacy_extraction(config, assumptions):
                return
            bundle = train_persisted_hmm_models(
                dictionary=dictionary,
                feature_type=feature_type,
                model_type=model_type,
                n_states=int(self.hmm_p_states_spin.value()),
                codebook_size=int(self.hmm_p_codebook_spin.value()),
                n_iters=int(self.hmm_p_iters_spin.value()),
            )
        except ValueError as error:
            QMessageBox.warning(self, "Invalid HMM data", str(error))
            return
        if not bundle.get("models"):
            QMessageBox.warning(self, "Training failed", "No valid sequences found to train persisted HMM.")
            return
        self.hmm_persist_bundle = bundle
        self.hmm_p_config_label.setText(format_extraction_config(bundle.get("extraction_config"), bundle.get("extraction_assumptions", ())))
        self.hmm_p_status_label.setText(
            f"Persisted HMM trained: labels={len(bundle['models'])}, type={model_type}, feature={feature_type}."
        )

    def hmm_p_save_bundle(self):
        """Save persisted HMM bundle."""
        if self.hmm_persist_bundle is None:
            QMessageBox.warning(self, "No bundle", "Train or load persisted HMM bundle first.")
            return
        path = self._hmm_bundle_path()
        try:
            save_hmm_bundle(self.hmm_persist_bundle, path)
        except (OSError, PicklingError, TypeError) as error:
            QMessageBox.warning(self, "Cannot save HMM", str(error))
            return
        self.hmm_p_status_label.setText(f"Persisted HMM bundle saved: {path}")

    def hmm_p_load_bundle(self):
        """Load persisted HMM bundle."""
        path = self._hmm_bundle_path()
        if not os.path.exists(path):
            QMessageBox.warning(self, "Missing bundle", f"HMM bundle file not found:\n{path}")
            return
        try:
            bundle = load_hmm_bundle(path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Cannot load HMM", str(error))
            return
        self.hmm_persist_bundle = bundle
        self.hmm_p_config_label.setText(format_extraction_config(bundle.get("extraction_config"), bundle.get("extraction_assumptions", ())))
        self.hmm_p_feature_combo.setCurrentText(bundle.get("feature_type", "mfcc"))
        self.hmm_p_type_combo.setCurrentText(bundle.get("model_type", "discrete"))
        self.hmm_p_status_label.setText(
            f"Loaded persisted HMM bundle: labels={len(bundle.get('models', {}))}, type={bundle.get('model_type')}."
        )

    def hmm_p_classify_segment(self):
        """Classify selected segment with persisted HMM models."""
        if self.hmm_persist_bundle is None:
            QMessageBox.warning(self, "No bundle", "Train or load persisted HMM bundle first.")
            return
        if self.audio_data.size == 0 or not self.segments:
            QMessageBox.warning(self, "No segment", "Record and segment audio first.")
            return
        seg_idx = self._select_segment_index("classify with persisted HMM")
        if seg_idx < 0:
            return
        start, end = self.segments[seg_idx]
        feature_type = self.hmm_persist_bundle.get("feature_type", "mfcc")
        try:
            feats = self._extract_model_features(
                self.audio_data[start:end], feature_type, self.hmm_persist_bundle.get("extraction_config"),
                hmm_bundle_feature_dim(self.hmm_persist_bundle),
            )
        except ValueError as error:
            QMessageBox.warning(self, "Incompatible HMM extraction", str(error))
            return
        if feats is None:
            return
        if feats.size == 0:
            QMessageBox.warning(self, "No features", "Feature extraction failed for selected segment.")
            return
        try:
            label, score, ranking = query_persisted_hmm(self.hmm_persist_bundle, feats)
        except ValueError as error:
            QMessageBox.warning(self, "Incompatible HMM query", str(error))
            return
        if label is None:
            QMessageBox.information(self, "No match", "No persisted HMM match found.")
            return
        top_lines = [f"{i+1}. {lab}: {sc:.3f}" for i, (lab, sc) in enumerate(ranking[:5])]
        self.hmm_p_status_label.setText(
            f"Persisted HMM prediction: {label} (score={score:.3f})."
        )
        QMessageBox.information(
            self,
            "Persisted HMM Recognition",
            f"Best: {label} (score={score:.3f})\n\nTop scores:\n" + "\n".join(top_lines),
        )

    def _select_audio_for_view(self) -> np.ndarray:
        """Select whole recording or one detected segment for visualization."""
        if self.audio_data.size == 0:
            return np.array([])
        if not self.segments:
            return self.audio_data
        items = ["Whole recording"] + [
            f"Segment {i+1}: {start/self.fs:.2f}s–{end/self.fs:.2f}s"
            for i, (start, end) in enumerate(self.segments)
        ]
        selection, ok = QInputDialog.getItem(
            self, "Select Audio", "Select audio to visualize:", items, 0, False
        )
        if not ok:
            return np.array([])
        if selection == "Whole recording":
            return self.audio_data
        seg_idx = items.index(selection) - 1
        start, end = self.segments[seg_idx]
        return self.audio_data[start:end]

    def _best_segment_index(self) -> int:
        """Select best segment candidate based on duration and energy."""
        if not self.segments:
            return -1
        best_idx = 0
        best_score = -np.inf
        for idx, (start, end) in enumerate(self.segments):
            segment = self.audio_data[start:end]
            if segment.size == 0:
                continue
            duration_samples = end - start
            energy = float(np.mean(segment.astype(float) ** 2))
            # Prioritize duration, then average energy.
            score = duration_samples + 0.1 * duration_samples * energy
            if score > best_score:
                best_score = score
                best_idx = idx
        return best_idx

    def _select_segment_index(self, action_label: str) -> int:
        """Return segment index using manual or auto-best strategy."""
        if not self.segments:
            return -1
        pick_mode = self.segment_pick_combo.currentText()
        if pick_mode == "auto-best":
            idx = self._best_segment_index()
            if idx >= 0:
                start, end = self.segments[idx]
                self.status_label.setText(
                    f"Auto-selected segment {idx+1} ({start/self.fs:.2f}s-{end/self.fs:.2f}s) for {action_label}."
                )
            return idx

        segment_items = [
            f"Segment {i+1}: {start/self.fs:.2f}s–{end/self.fs:.2f}s"
            for i, (start, end) in enumerate(self.segments)
        ]
        segment_index, ok = QInputDialog.getItem(
            self, "Select Segment", f"Choose a segment to {action_label}:", segment_items, 0, False
        )
        if not ok:
            return -1
        return segment_items.index(segment_index)

    def _select_audio_for_kalman(self) -> np.ndarray:
        """Select source audio for Kalman demo according to source mode."""
        if self.audio_data.size == 0:
            return np.array([])
        mode = self.kalman_source_combo.currentText()
        if mode == "whole recording" or not self.segments:
            return self.audio_data
        if mode == "auto-best segment":
            idx = self._best_segment_index()
            if idx < 0:
                return np.array([])
            start, end = self.segments[idx]
            return self.audio_data[start:end]
        # manual segment
        idx = self._select_segment_index("use in Kalman demo")
        if idx < 0:
            return np.array([])
        start, end = self.segments[idx]
        return self.audio_data[start:end]

    def run_kalman_demo(self):
        """Run Kalman tracking over short-time energy and plot following behavior."""
        if self.audio_data.size == 0:
            QMessageBox.warning(self, "No audio", "Please record audio first.")
            return
        params = self._current_params()
        samples = self._select_audio_for_kalman()
        if samples.size == 0:
            return
        times, energy = compute_energy_trajectory(
            samples,
            self.fs,
            frame_ms=params["frame_ms"],
            hop_ms=params["hop_ms"],
            pre_emphasis=params["pre_emphasis"],
        )
        if energy.size == 0:
            QMessageBox.information(self, "No data", "Not enough audio for Kalman demo.")
            return
        estimate = kalman_filter_1d(
            energy,
            process_var=float(self.kalman_q_spin.value()),
            measurement_var=float(self.kalman_r_spin.value()),
            init_state=float(energy[0]),
            init_var=1.0,
        )
        self.kalman_ax.clear()
        self.kalman_ax.plot(times, energy, label="Measured Energy", color="tab:blue", alpha=0.7)
        self.kalman_ax.plot(times, estimate, label="Kalman Estimate", color="tab:red", linewidth=2.0)
        self.kalman_ax.set_title("Kalman Speech Following (Energy Tracking)")
        self.kalman_ax.set_xlabel("Time (s)")
        self.kalman_ax.set_ylabel("Normalized Energy")
        self.kalman_ax.grid(True, alpha=0.2)
        self.kalman_ax.legend(loc="upper right")
        self.kalman_canvas.draw()
        self.kalman_status_label.setText(
            f"Kalman demo done: {len(energy)} frames, Q={self.kalman_q_spin.value():.6f}, R={self.kalman_r_spin.value():.6f}."
        )

    def play_kalman_source(self):
        """Play currently selected Kalman source audio."""
        if not is_available():
            QMessageBox.critical(self, "Missing Dependency", "sounddevice is not installed.")
            return
        samples = self._select_audio_for_kalman()
        if samples.size == 0:
            return
        try:
            try:
                stop_playback()
            except Exception:
                pass
            play_audio_buffer(samples, self.fs, blocking=False)
        except AudioIOError as exc:
            QMessageBox.critical(self, "Playback Error", str(exc))

    def show_spectrogram_view(self):
        """Display spectrogram for selected audio."""
        params = self._current_params()
        samples = self._select_audio_for_view()
        if samples.size == 0:
            return
        spec = compute_spectrogram(
            samples,
            self.fs,
            frame_ms=params["frame_ms"],
            hop_ms=params["hop_ms"],
            pre_emphasis=params["pre_emphasis"],
        )
        if spec.size == 0:
            QMessageBox.information(self, "No data", "Not enough audio for spectrogram.")
            return
        plt.figure("Spectrogram")
        plt.imshow(20 * np.log10(spec.T + 1e-12), origin="lower", aspect="auto", cmap="magma")
        plt.title("Spectrogram (dB)")
        plt.xlabel("Frame")
        plt.ylabel("Frequency bin")
        plt.colorbar()
        plt.tight_layout()
        plt.show()

    def show_cepstrogram_view(self):
        """Display cepstrogram for selected audio."""
        params = self._current_params()
        samples = self._select_audio_for_view()
        if samples.size == 0:
            return
        cep = compute_cepstrogram(
            samples,
            self.fs,
            frame_ms=params["frame_ms"],
            hop_ms=params["hop_ms"],
            pre_emphasis=params["pre_emphasis"],
        )
        if cep.size == 0:
            QMessageBox.information(self, "No data", "Not enough audio for cepstrogram.")
            return
        plt.figure("Cepstrogram")
        plt.imshow(cep.T, origin="lower", aspect="auto", cmap="viridis")
        plt.title("Cepstrogram")
        plt.xlabel("Frame")
        plt.ylabel("Quefrency bin")
        plt.colorbar()
        plt.tight_layout()
        plt.show()

    def show_wavelet_view(self):
        """Display wavelet scalogram-like diagram for selected audio."""
        params = self._current_params()
        samples = self._select_audio_for_view()
        if samples.size == 0:
            return
        feats = compute_wavelet_features(
            samples,
            self.fs,
            min_scale=params["wav_min"],
            max_scale=params["wav_max"],
            frame_ms=params["frame_ms"],
            hop_ms=params["hop_ms"],
            pre_emphasis=params["pre_emphasis"],
        )
        if feats.size == 0:
            QMessageBox.information(self, "No data", "Not enough audio for wavelet diagram.")
            return
        plt.figure("Wavelet Diagram")
        plt.imshow(feats.T, origin="lower", aspect="auto", cmap="plasma")
        plt.title("Wavelet Scalogram (Frame-Scale Energy)")
        plt.xlabel("Frame")
        plt.ylabel("Scale index")
        plt.colorbar()
        plt.tight_layout()
        plt.show()

    def synthesize_lpc_audio(self):
        """Synthesize speech from selected audio using LPC analysis-synthesis."""
        params = self._current_params()
        samples = self._select_audio_for_view()
        if samples.size == 0:
            return
        synth = synthesize_lpc_speech(
            samples,
            self.fs,
            order=params["lpc_order"],
            frame_ms=params["frame_ms"],
            hop_ms=params["hop_ms"],
            pre_emphasis=params["pre_emphasis"],
        )
        if synth.size == 0:
            QMessageBox.information(self, "No data", "Not enough audio for LPC synthesis.")
            return
        peak = float(np.max(np.abs(synth))) + 1e-12
        self.lpc_synth_audio = (0.9 * synth / peak).astype(np.float32)
        self.status_label.setText("LPC synthesis ready. Click Play LPC.")

    def play_lpc_audio(self):
        """Play latest LPC-synthesized audio."""
        if not is_available():
            QMessageBox.critical(self, "Missing Dependency", "sounddevice is not installed.")
            return
        if self.lpc_synth_audio.size == 0:
            QMessageBox.information(self, "No LPC audio", "Run Synthesize LPC first.")
            return
        try:
            try:
                stop_playback()
            except Exception:
                pass
            play_audio_buffer(self.lpc_synth_audio, self.fs, blocking=False)
        except AudioIOError as exc:
            QMessageBox.critical(self, "Playback Error", str(exc))

    def closeEvent(self, event):
        """Ensure realtime resources are released on app close."""
        try:
            self.stop_realtime_kalman()
        except Exception:
            pass
        super().closeEvent(event)

    def record_audio(self):
        """Record audio from the microphone and plot the waveform."""
        if not is_available():
            QMessageBox.critical(self, "Missing Dependency", "sounddevice is not installed.")
            return
        try:
            self.status_label.setText("Recording...")
            self.repaint()
            recording = record_audio(self.fs, self.record_duration)
            if recording.ndim != 1 or recording.size == 0 or not np.isfinite(recording).all():
                raise AudioIOError("Recording did not contain valid mono audio.")
            self.audio_data = recording
            self.segments = []
            self.lpc_synth_audio = np.array([])
            self.status_label.setText(f"Recorded {len(self.audio_data)/self.fs:.2f} seconds of audio.")
            self.plot_waveform()
        except AudioIOError as exc:
            QMessageBox.critical(self, "Recording Error", str(exc))
        except Exception as exc:
            QMessageBox.critical(self, "Recording Error", str(exc))

    def play_audio(self):
        """Play back the recorded audio or a selected segment."""
        if not is_available():
            QMessageBox.critical(self, "Missing Dependency", "sounddevice is not installed.")
            return
        if self.audio_data.size == 0:
            QMessageBox.warning(self, "No audio", "Please record audio before playing.")
            return

        data_to_play: np.ndarray
        if self.segments:
            items = ["Whole recording"] + [
                f"Segment {i+1}: {start/self.fs:.2f}s–{end/self.fs:.2f}s"
                for i, (start, end) in enumerate(self.segments)
            ]
            selection, ok = QInputDialog.getItem(
                self,
                "Play Audio",
                "Select what to play:",
                items,
                0,
                False,
            )
            if not ok:
                return
            if selection and selection != "Whole recording":
                seg_idx = items.index(selection) - 1
                start, end = self.segments[seg_idx]
                data_to_play = self.audio_data[start:end]
            else:
                data_to_play = self.audio_data
        else:
            data_to_play = self.audio_data

        try:
            try:
                stop_playback()
            except Exception:
                pass
            play_audio_buffer(data_to_play, self.fs, blocking=False)
        except AudioIOError as exc:
            QMessageBox.critical(self, "Playback Error", str(exc))
        except Exception as exc:
            QMessageBox.critical(self, "Playback Error", str(exc))

    def plot_waveform(self):
        """Plot the current audio waveform and segmentation marks."""
        self.ax.clear()
        if self.audio_data.size == 0:
            self.ax.set_title("No audio recorded")
        else:
            t = np.arange(len(self.audio_data)) / self.fs
            self.ax.plot(t, self.audio_data, color="blue")
            self.ax.set_title("Waveform")
            self.ax.set_xlabel("Time (s)")
            self.ax.set_ylabel("Amplitude")
            for start, end in self.segments:
                start_t = start / self.fs
                end_t = end / self.fs
                self.ax.axvspan(start_t, end_t, facecolor="orange", alpha=0.2)
                self.ax.axvline(start_t, color="red", linestyle="--")
                self.ax.axvline(end_t, color="green", linestyle="--")
        self.canvas.draw()

    def segment_audio(self):
        """Run segmentation on the recorded audio using the selected method."""
        if self.audio_data.size == 0:
            QMessageBox.warning(self, "No audio", "Please record audio before segmenting.")
            return
        params = self._current_params()
        method = self.method_combo.currentText()
        try:
            self.segments = detect_segments(
                self.audio_data,
                self.fs,
                method=method,
                frame_ms=params["frame_ms"],
                hop_ms=params["hop_ms"],
                energy_threshold_ratio=params["energy_th"],
                zcr_threshold_ratio=params["zcr_th"],
                entropy_threshold_ratio=params["entropy_th"],
                onset_preroll_ms=params["onset_preroll_ms"],
                fricative_band_low_hz=params["fricative_band_low_hz"],
            )
            if not self.segments:
                QMessageBox.information(self, "Segmentation", "No segments detected.")
            else:
                self.status_label.setText(f"Detected {len(self.segments)} segment(s).")
            self.plot_waveform()
        except Exception as exc:
            QMessageBox.critical(self, "Segmentation Error", str(exc))

    def clear_segments(self):
        """Clear current segmentation markers from the waveform."""
        self.segments = []
        self.status_label.setText("Segmentation cleared.")
        self.plot_waveform()

    def save_segment(self):
        """Save a selected segment with label and extracted features."""
        if self.audio_data.size == 0 or not self.segments:
            QMessageBox.warning(self, "No segment", "Record and segment audio before saving.")
            return

        selected_idx = self._select_segment_index("save")
        if selected_idx < 0:
            return
        start, end = self.segments[selected_idx]

        label, ok = QInputDialog.getText(self, "Label", "Enter the word label:")
        if not ok or not label:
            return

        params = self._current_params()
        segment_samples = self.audio_data[start:end]
        spect = compute_spectrogram(
            segment_samples,
            self.fs,
            frame_ms=params["frame_ms"],
            hop_ms=params["hop_ms"],
            pre_emphasis=params["pre_emphasis"],
        )
        feature_type = self.feature_combo.currentText()
        if feature_type == "mfcc":
            try:
                feature_matrix = compute_mfcc(
                    segment_samples,
                    self.fs,
                    extraction_version=2,
                    num_filters=DEFAULT_MEL_FILTERS,
                    num_ceps=DEFAULT_MEL_FILTERS,
                    frame_ms=params["frame_ms"],
                    hop_ms=params["hop_ms"],
                    fmin=DEFAULT_MEL_FMIN_HZ,
                    fmax=DEFAULT_MEL_FMAX_HZ,
                    pre_emphasis=params["pre_emphasis"],
                )
            except ValueError as error:
                QMessageBox.warning(self, "Invalid MFCC settings", str(error))
                return
        elif feature_type == "bark":
            feature_matrix = compute_bark_band_energies(
                segment_samples,
                self.fs,
                frame_ms=params["frame_ms"],
                hop_ms=params["hop_ms"],
                pre_emphasis=params["pre_emphasis"],
            )
        elif feature_type == "lpc":
            feature_matrix = compute_lpc_features(
                segment_samples,
                self.fs,
                order=params["lpc_order"],
                frame_ms=params["frame_ms"],
                hop_ms=params["hop_ms"],
                pre_emphasis=params["pre_emphasis"],
            )
        else:
            feature_matrix = compute_wavelet_features(
                segment_samples,
                self.fs,
                min_scale=params["wav_min"],
                max_scale=params["wav_max"],
                frame_ms=params["frame_ms"],
                hop_ms=params["hop_ms"],
                pre_emphasis=params["pre_emphasis"],
            )
        if feature_matrix.size == 0:
            QMessageBox.information(
                self,
                "No features",
                f"Could not extract {feature_type} features from the selected segment.",
            )
            return

        entry = build_entry(
            label=label,
            fs=self.fs,
            segment_seconds=(start / self.fs, end / self.fs),
            spectrogram=spect,
            feature_type=feature_type,
            feature_matrix=feature_matrix,
            frame_ms=params["frame_ms"],
            hop_ms=params["hop_ms"],
            mel_filters=DEFAULT_MEL_FILTERS,
            mel_fmin_hz=DEFAULT_MEL_FMIN_HZ,
            mel_fmax_hz=DEFAULT_MEL_FMAX_HZ,
            pre_emphasis=params["pre_emphasis"],
            lpc_order=params["lpc_order"],
            wavelet_min_scale=params["wav_min"],
            wavelet_max_scale=params["wav_max"],
        )
        if feature_type == "mfcc":
            entry["extraction_version"] = 2

        def validate(entries: list[dict]) -> None:
            # Apply the same compatibility check as Compare before committing the append.
            collect_feature_records(entries, feature_type)

        try:
            append_entry(self.dictionary_file, entry, validate=validate)
        except (DictionaryCorruptionError, OSError) as error:
            self._show_dictionary_error("save the segment", error)
            return
        except (ValueError, TypeError, OverflowError) as error:
            QMessageBox.warning(
                self, "Cannot save segment",
                f"{error}\n\nThe dictionary was not changed. Restore the prior preset or "
                f"match the DSP settings of the existing {feature_type} entries. "
                "To use different settings, launch the app from a different working "
                "directory to use a separate dictionary.",
            )
            return

        QMessageBox.information(self, "Saved", f"Segment saved under label '{label}'.")

    def compare_audio(self):
        """Compare a selected segmented utterance against dictionary entries."""
        dictionary = self._load_dictionary_for_action()
        if dictionary is None:
            return
        if not dictionary:
            QMessageBox.warning(
                self,
                "No dictionary",
                "Dictionary is missing or empty. Save some segments first.",
            )
            return

        if self.audio_data.size == 0:
            QMessageBox.warning(self, "No audio", "Please record audio before comparing.")
            return
        if not self.segments:
            QMessageBox.warning(self, "No segments", "Please segment audio before comparing.")
            return

        selected_idx = self._select_segment_index("compare")
        if selected_idx < 0:
            return
        start, end = self.segments[selected_idx]
        segment_samples = self.audio_data[start:end]

        self.status_label.setText("Comparing selected segment...")
        self.repaint()

        params = self._current_params()
        feature_type = self.feature_combo.currentText()
        try:
            records, profile, assumptions = collect_feature_records(dictionary, feature_type)
            if profile is None:
                QMessageBox.warning(self, "No match", f"No valid {feature_type} templates found.")
                return
            if assumptions and not self._confirm_legacy_extraction(profile, assumptions):
                return
            query_features = extract_with_config(segment_samples, self.fs, profile)
        except (ValueError, TypeError, OverflowError) as error:
            QMessageBox.warning(self, "Incompatible recognition data", str(error))
            return
        if query_features.size == 0:
            QMessageBox.information(
                self,
                "No features",
                f"Could not extract {feature_type} features from the recording.",
            )
            return

        backend = self.recognition_backend_combo.currentText()
        if backend == "dtw":
            best_label, best_distance = find_best_match_label(
                [entry for entry, _ in records], query_features, feature_type,
            )
        else:
            grouped = defaultdict(list)
            for entry, matrix in records:
                grouped[entry["label"]].append(matrix)
            if backend == "hmm-discrete":
                best_label, best_distance = recognize_with_hmm_discrete(
                    grouped,
                    query_features,
                    n_states=params["hmm_states"],
                    codebook_size=params["codebook_size"],
                    n_iters=params["hmm_iters"],
                )
            else:
                best_label, best_distance = recognize_with_hmm_continuous(
                    grouped,
                    query_features,
                    n_states=params["hmm_states"],
                    n_iters=params["hmm_iters"],
                )

        if best_label is None:
            QMessageBox.information(
                self,
                "No match",
                f"No comparable entries found for feature type '{feature_type}'.",
            )
        else:
            QMessageBox.information(
                self,
                "Recognition Result",
                f"Closest match: {best_label} (score={best_distance:.3f}, backend={backend})",
            )


def main():
    """Entry point for the GUI application."""
    if QtWidgets is None or FigureCanvas is None:
        print(
            "Error: PyQt6 and matplotlib are required to run this application."
            " Please install them with 'pip install PyQt6 matplotlib'."
        )
        sys.exit(1)
    app = QApplication(sys.argv)
    window = SpeechRecognitionApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
