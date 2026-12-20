"""Desktop layout builders. Actions and state belong to the window."""
from ..dsp.defaults import (
    DEFAULT_FRAME_MS, DEFAULT_HOP_MS, DEFAULT_LPC_ORDER, DEFAULT_PRE_EMPHASIS,
    DEFAULT_WAVELET_MIN_SCALE, DEFAULT_WAVELET_MAX_SCALE,
)
from ..dsp.segmentation import FRICATIVE_BAND_LOW_HZ, ONSET_PREROLL_MS
from ..recognition.proximity import INDEX_TYPES
from .widgets import (
    Figure, FigureCanvas, QComboBox, QDoubleSpinBox, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QPushButton, QSpinBox,
    QToolButton, QVBoxLayout, QWidget,
)


class DesktopPages:
    """Build the five original pages using the host window's action callbacks."""

    def _build_recognition_page(self, page: QWidget):
        """Build speech processing/recognition page."""
        root_layout = QVBoxLayout(page)

        self.figure = Figure(figsize=(6, 3), layout="constrained")
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumHeight(185)
        self.ax = self.figure.add_subplot(111)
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

        self.record_btn.setObjectName("record")
        self.segment_btn.setObjectName("segment")
        self.open_wav_btn = QPushButton("Open WAV")
        self.open_wav_btn.clicked.connect(self.open_wav)
        self.example_btn = QPushButton("Example")
        self.example_btn.setToolTip("Load two synthetic syllables into the workspace")
        self.example_btn.clicked.connect(self.load_example)
        self.input_buttons = (self.record_btn, self.open_wav_btn, self.example_btn, self.play_btn)
        for btn in self.input_buttons:
            self.workspace.tools.addWidget(btn)
        self.workspace.tools.addStretch()
        self.workspace.tools.addWidget(self.segment_btn)
        self.workspace.tools.addWidget(self.clear_segments_btn)

        views = QHBoxLayout()
        self.waveform_btn = QPushButton("Waveform")
        self.waveform_btn.clicked.connect(self._show_waveform)
        self.view_buttons = (self.waveform_btn, self.show_spec_btn, self.show_cep_btn, self.show_wavelet_btn)
        for btn, text in zip(self.view_buttons, ("Waveform", "Spectrogram", "Cepstrogram", "Wavelet")):
            btn.setText(text)
            btn.setCheckable(True)
            btn.clicked.connect(self._mark_view)
            views.addWidget(btn)
        views.addStretch()
        self.voice_btn = QPushButton("Voice analysis...")
        self.voice_btn.setToolTip("Compare pitch, formants and LPC vocoder output on a session copy")
        self.voice_btn.setEnabled(False)
        self.voice_btn.clicked.connect(self.show_voice_analysis)
        views.addWidget(self.voice_btn)
        root_layout.addLayout(views)
        root_layout.addWidget(self.canvas, 1)

        groups = QHBoxLayout()
        mode_group = QGroupBox("Analysis settings")
        mode_layout = QGridLayout(mode_group)
        for i, (title, field) in enumerate((
            ("Segmentation", self.method_combo), ("Feature", self.feature_combo),
            ("Segment selection", self.segment_pick_combo), ("Backend", self.recognition_backend_combo),
        )):
            row, column = divmod(i, 2)
            label = QLabel(title)
            label.setBuddy(field)
            mode_layout.addWidget(label, row*2, column)
            mode_layout.addWidget(field, row*2+1, column)
        groups.addWidget(mode_group, 3)
        actions = QGroupBox("Selected segment")
        buttons = QGridLayout(actions)
        self.compare_btn.setProperty("primary", True)
        for i, btn in enumerate((self.save_btn, self.compare_btn, self.lpc_synth_btn, self.play_lpc_btn)):
            buttons.addWidget(btn, i//2, i%2)
        groups.addWidget(actions, 2)
        root_layout.addLayout(groups)

        self.advanced_toggle_btn = QToolButton()
        self.advanced_toggle_btn.setObjectName("advanced")
        self.advanced_toggle_btn.setText("Show Advanced Parameters")
        self.advanced_toggle_btn.setCheckable(True)
        self.advanced_toggle_btn.toggled.connect(self.toggle_advanced_params)
        root_layout.addWidget(self.advanced_toggle_btn)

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
        root_layout.addWidget(params_group)
        self.params_group.setVisible(False)

        self.status_label = self.workspace.feedback

    def _build_kalman_page(self, page: QWidget):
        """Build Kalman speech-following demo page."""
        layout = QVBoxLayout(page)

        self.kalman_figure = Figure(figsize=(6, 3), layout="constrained")
        self.kalman_canvas = FigureCanvas(self.kalman_figure)
        self.kalman_canvas.setMinimumHeight(195)
        layout.addWidget(self.kalman_canvas, stretch=3)
        self.kalman_ax = self.kalman_figure.add_subplot(111)
        self.kalman_ax.set_title("Kalman Speech Following")
        self.kalman_ax.set_xlabel("Time (s)")
        self.kalman_ax.set_ylabel("Normalized Energy")

        controls_group = QGroupBox("Kalman Demo Controls")
        controls_layout = QGridLayout(controls_group)
        layout.addWidget(controls_group)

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
        self.run_kalman_btn.setProperty("primary", True)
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

        self.prox_figure = Figure(figsize=(6, 3), layout="constrained")
        self.prox_canvas = FigureCanvas(self.prox_figure)
        self.prox_canvas.setMinimumHeight(152)
        layout.addWidget(self.prox_canvas, stretch=3)
        self.prox_ax = self.prox_figure.add_subplot(111)
        self.prox_ax.set_title("LSH Alignment Constellation")
        self.prox_ax.set_xlabel("Alignment Position")
        self.prox_ax.set_ylabel("Feature Row")

        controls_group = QGroupBox("Proximity Index Controls")
        controls = QGridLayout(controls_group)
        layout.addWidget(controls_group)

        controls.addWidget(QLabel("Feature type"), 0, 0)
        self.prox_feature_combo = QComboBox()
        self.prox_feature_combo.addItems(["mfcc", "bark", "lpc", "wavelet"])
        controls.addWidget(self.prox_feature_combo, 0, 1)

        controls.addWidget(QLabel("Index type"), 1, 0)
        self.prox_index_combo = QComboBox()
        self.prox_index_combo.addItems(list(INDEX_TYPES))
        self.prox_index_combo.currentTextChanged.connect(self._refresh_preview)
        self.prox_feature_combo.currentTextChanged.connect(self._refresh_preview)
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
        self.prox_query_btn.setProperty("primary", True)
        self.prox_query_btn.clicked.connect(self.prox_query_index)
        controls.addWidget(self.prox_query_btn, 5, 2)

        self.import_toggle = QPushButton("MSWC import settings")
        self.import_toggle.setCheckable(True)
        self.import_panel = QGroupBox("MSWC dictionary import")
        self.import_toggle.toggled.connect(self.import_panel.setVisible)
        self.import_panel.hide()
        controls = QGridLayout(self.import_panel)
        controls.addWidget(QLabel("Language"), 0, 0)
        self.mswc_lang_combo = QComboBox()
        self.mswc_lang_combo.addItems(["es", "en", "es+en"])
        controls.addWidget(self.mswc_lang_combo, 0, 1)

        controls.addWidget(QLabel("Max per label (0 = all)"), 1, 0)
        self.mswc_limit_spin = QSpinBox()
        self.mswc_limit_spin.setRange(0, 5000)
        self.mswc_limit_spin.setValue(20)
        controls.addWidget(self.mswc_limit_spin, 1, 1)

        controls.addWidget(QLabel("Max per language (0 = all)"), 2, 0)
        self.mswc_lang_cap_spin = QSpinBox()
        self.mswc_lang_cap_spin.setRange(0, 50000)
        self.mswc_lang_cap_spin.setValue(2000)
        controls.addWidget(self.mswc_lang_cap_spin, 2, 1)

        self.import_mswc_btn = QPushButton("Import MSWC -> Dictionary (MFCC)")
        self.import_mswc_btn.clicked.connect(self.import_mswc_dataset)
        controls.addWidget(self.import_mswc_btn, 3, 0, 1, 2)

        self.prox_status_label = QLabel(
            "Initialize or load an index, add dictionary words, then query with a segmented utterance."
        )
        self.prox_status_label.setWordWrap(True)
        layout.addWidget(self.prox_status_label)

        stats_group = QGroupBox("Index Stats")
        footer = QHBoxLayout()
        self.stats_toggle = QPushButton("Index statistics")
        self.stats_toggle.setCheckable(True)
        self.stats_toggle.toggled.connect(stats_group.setVisible)
        stats_group.hide()
        footer.addWidget(self.stats_toggle)
        footer.addWidget(self.import_toggle)
        footer.addStretch()
        layout.addLayout(footer)
        stats_layout = QVBoxLayout(stats_group)
        self.prox_stats_label = QLabel("No index loaded.")
        self.prox_stats_label.setWordWrap(True)
        stats_layout.addWidget(self.prox_stats_label)
        self.prox_refresh_stats_btn = QPushButton("Refresh Stats")
        self.prox_refresh_stats_btn.clicked.connect(self.prox_refresh_stats)
        stats_layout.addWidget(self.prox_refresh_stats_btn)
        layout.addWidget(stats_group)
        layout.addWidget(self.import_panel)

    def _add_preview(self, page):
        page.preview = FigureCanvas(Figure(figsize=(6, 2), layout="constrained"))
        page.preview.setMinimumHeight(150)
        page.layout().addWidget(page.preview, 1)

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
        self.ann_classify_btn.setProperty("primary", True)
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
        self._add_preview(page)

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
        self.hmm_p_classify_btn.setProperty("primary", True)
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
        self._add_preview(page)
