"""Lazy PyQt page for the standalone signal laboratory."""
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6 import QtWidgets as q

import audio_io
from .analysis import analyze
from .formant_view import FormantPanel
from .formant_tracking_view import FormantTrackingPanel
from .robust_formant_view import RobustPanel
from .lpc_selection_view import SelectorPanel
from .multiorder_view import MultiorderPanel
from .vowel_space_view import VowelSpacePanel
from .pitch_view import Reference, draw_pitch
from .tracking_view import TrackingControls
from .sources import KINDS, generate, load_wav, save_wav
from .transforms import WINDOWS, window


def spin(lo, hi, value, decimals=0):
    control = q.QDoubleSpinBox() if decimals else q.QSpinBox()
    if decimals:
        control.setDecimals(decimals)
        control.setSingleStep(10**(1-decimals))
    control.setRange(lo,hi)
    control.setValue(value)
    return control


def combo(items):
    control = q.QComboBox()
    control.addItems(items)
    return control


def button(title, action):
    control = q.QPushButton(title)
    control.clicked.connect(action)
    return control


class SignalLab(q.QWidget):
    def __init__(self):
        super().__init__()
        layout = q.QHBoxLayout(self)
        sidebar = q.QScrollArea()
        sidebar.setWidgetResizable(True)
        sidebar.setMinimumWidth(295)
        sidebar.setMaximumWidth(345)
        controls = q.QWidget()
        sidebar.setWidget(controls)
        left = q.QVBoxLayout(controls)
        layout.addWidget(sidebar)

        group = q.QGroupBox("Signal generator")
        form = q.QFormLayout(group)
        self.kind = combo(KINDS)
        self.rate = combo(["8000", "16000", "22050", "44100", "48000"])
        self.duration = spin(.01,30.,1.,2)
        self.frequency = spin(.1,23999.,440.,1)
        self.second = spin(.1,23999.,1200.,1)
        self.phase = spin(-360,360,0)
        self.peak = spin(.01,1.,.6,2)
        self.noisy = q.QCheckBox("Add noise")
        self.snr = spin(-20,80,20)
        self.seed = spin(1,2147483646,13)
        form.addRow("Waveform",self.kind)
        form.addRow("Rate (Hz)",self.rate)
        form.addRow("Duration (s)",self.duration)
        form.addRow("Frequency (Hz)",self.frequency)
        form.addRow("2nd / end (Hz)",self.second)
        form.addRow("Phase (deg)",self.phase)
        form.addRow("Peak (FS)",self.peak)
        form.addRow(self.noisy)
        form.addRow("SNR (dB)",self.snr)
        form.addRow("Seed",self.seed)
        form.addRow(button("Generate",self.regenerate))
        self.kind.currentTextChanged.connect(self._enable)
        self.noisy.toggled.connect(self._enable)
        self.generator = group
        left.addWidget(group)
        self.robust = RobustPanel(self)
        left.addWidget(self.robust)
        self.selectors = SelectorPanel(self)
        left.addWidget(self.selectors)
        self.multiorder = MultiorderPanel(self)
        left.addWidget(self.multiorder)
        self.vowel_space = VowelSpacePanel(self)
        left.addWidget(self.vowel_space)
        self.formant_tracks = FormantTrackingPanel(self)
        left.addWidget(self.formant_tracks)
        self.formants = FormantPanel(self)
        left.addWidget(self.formants)
        left.addWidget(button("Import WAV...",self.open_file))
        left.addWidget(button("Export new WAV...",self.save_file))

        group = q.QGroupBox("Analysis / 2 s view")
        form = q.QFormLayout(group)
        self.window_type = combo(WINDOWS)
        self.frame = spin(20,40,30)
        self.hop = spin(5,15,10)
        self.offset = spin(0.,30.,0.,3)
        self.offset.setSingleStep(.1)
        form.addRow("Window",self.window_type)
        form.addRow("Frame (ms)",self.frame)
        form.addRow("Hop (ms)",self.hop)
        form.addRow("Start (s)",self.offset)
        form.addRow(button("Apply analysis",self.refresh))
        left.addWidget(group)
        left.addStretch()

        right = q.QVBoxLayout()
        layout.addLayout(right,1)
        self.title = q.QLabel()
        self.title.setWordWrap(True)
        right.addWidget(self.title)
        tools = q.QHBoxLayout()
        self.view = combo(["Waveform + STFT", "Spectrum + correlation",
                           "Mel + DCT", "Window comparison", "Numerical audit",
                           "Pitch comparison", "Pitch tracking", "Formants", "Formants 4.1",
                           "LPC selectors", "LPC multi-order 4.2", "Vowel space 4.3",
                           "Formant tracking 4.5"])
        tools.addWidget(self.view,1)
        tools.addWidget(button("Play view",self.play))
        tools.addWidget(button("Stop",self.stop))
        right.addLayout(tools)
        self.tracking = TrackingControls(self.draw)
        right.addWidget(self.tracking)
        self.stack = q.QStackedWidget()
        self.figure = Figure(figsize=(6,4),layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.mpl_connect("button_press_event",self.formants.click)
        self.canvas.mpl_connect("button_press_event",self.vowel_space.click)
        self.canvas.mpl_connect("button_press_event",self.formant_tracks.click)
        self.canvas.setMinimumSize(300,280)
        self.stack.addWidget(self.canvas)
        self.audit = q.QTableWidget(0,2)
        self.audit.setHorizontalHeaderLabels(["Measurement","Max absolute error"])
        self.audit.horizontalHeader().setSectionResizeMode(0,q.QHeaderView.ResizeMode.Stretch)
        self.audit.horizontalHeader().setSectionResizeMode(1,q.QHeaderView.ResizeMode.ResizeToContents)
        self.audit.setEditTriggers(q.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.audit.verticalHeader().hide()
        self.audit.setAlternatingRowColors(True)
        self.stack.addWidget(self.audit)
        right.addWidget(self.stack,1)
        self.summary = q.QLabel()
        self.summary.setWordWrap(True)
        right.addWidget(self.summary)
        self.view.currentIndexChanged.connect(self.draw)
        self.playing = False
        self._enable()
        self.regenerate()

    def _enable(self):
        kind = self.kind.currentText()
        tonal = kind not in ("Silence","Impulse","Step","White noise")
        self.frequency.setEnabled(tonal)
        self.phase.setEnabled(tonal)
        self.second.setEnabled(kind in ("Two tones","Chirp"))
        self.peak.setEnabled(kind != "Silence")
        self.noisy.setEnabled(kind not in ("Silence","White noise"))
        self.snr.setEnabled(self.noisy.isEnabled() and self.noisy.isChecked())
        self.seed.setEnabled(kind == "White noise" or self.snr.isEnabled())

    def regenerate(self):
        try:
            audio = generate(self.kind.currentText(),int(self.rate.currentText()),
                             self.duration.value(),self.frequency.value(),self.second.value(),
                             self.peak.value(),self.phase.value(),self.seed.value(),
                             self.snr.value() if self.snr.isEnabled() else None)
            reference = Reference.generated(audio.description,self.frequency.value(),self.second.value())
            self._replace(audio,0.,reference)
        except ValueError as exc:
            q.QMessageBox.warning(self,"Generator",str(exc))

    def open_file(self):
        name, _ = q.QFileDialog.getOpenFileName(self,"Import PCM","","WAV files (*.wav *.WAV)")
        if name:
            try:
                self._replace(load_wav(name),0.)
            except (ValueError,OSError) as exc:
                q.QMessageBox.warning(self,"Cannot import WAV",str(exc))

    def save_file(self):
        name, _ = q.QFileDialog.getSaveFileName(self,"Export full signal","","WAV files (*.wav)")
        if name:
            try:
                path = Path(name)
                save_wav(path if path.suffix.lower()==".wav" else Path(name+".wav"),self.audio)
            except (ValueError,OSError) as exc:
                q.QMessageBox.warning(self,"Cannot export WAV",str(exc))

    def refresh(self):
        try:
            self._replace(self.audio,self.offset.value(),self.reference,self.tract)
        except ValueError as exc:
            q.QMessageBox.warning(self,"Analysis",str(exc))

    def _replace(self,audio,start,reference=None,tract=None):
        kind = self.window_type.currentText()
        result = analyze(audio,kind,self.frame.value(),self.hop.value(),start)
        self.stop()
        self.audio, self.result, self.active_window = audio, result, kind
        self.reference = reference
        self.tract = tract
        self.formants.key = None
        self.framing = (self.frame.value(),self.hop.value())
        self.offset.setMaximum(((len(audio.samples)-1)*1000//audio.fs)/1000)
        self.offset.setValue(start)
        self.title.setText(f"{audio.description}  |  {audio.fs} Hz  |  "
                           f"{len(audio.samples)} samples  |  {len(audio.samples)/audio.fs:.3f} s")
        self.audit.setRowCount(len(result.errors))
        for row,(name,value) in enumerate(result.errors.items()):
            self.audit.setItem(row,0,q.QTableWidgetItem(name))
            self.audit.setItem(row,1,q.QTableWidgetItem(f"{value:.3e}"))
        n = len(result.spec.weights)
        center = (result.offset+result.frame_index*result.spec.hop)/audio.fs
        self.analysis_summary = (f"{kind}  |  Frame {n}, hop {result.spec.hop} samples  |  "
                                 f"Bin spacing {audio.fs/n:.2f} Hz  |  Audit frame at {center:.3f} s"
                                 f"  |  Peak {np.max(np.abs(result.signal)):.3f} FS")
        self.draw()

    def play(self):
        try:
            audio_io.play_audio(self.result.signal,self.audio.fs)
            self.playing = True
        except Exception as exc:
            q.QMessageBox.warning(self,"Playback",str(exc))

    def stop(self):
        if self.playing:
            self.playing = False
            try:
                audio_io.stop_playback()
            except audio_io.AudioIOError:
                pass

    def hideEvent(self,event):
        self.stop()
        super().hideEvent(event)

    def draw(self):
        mode = self.view.currentIndex()
        self.tracking.setVisible(mode == 6)
        vowel_mode = mode in (7,8,9,10,11,12)
        self.generator.setVisible(not vowel_mode)
        self.robust.setVisible(mode == 8)
        self.selectors.setVisible(mode == 9)
        self.multiorder.setVisible(mode == 10)
        self.vowel_space.setVisible(mode == 11)
        self.formant_tracks.setVisible(mode == 12)
        self.frame.setEnabled(mode != 11)
        self.hop.setEnabled(mode != 11)
        self.formants.setVisible(vowel_mode)
        self.window_type.setEnabled(not vowel_mode)
        if vowel_mode:
            # Share the vowel source, but not the stage 4 analysis controls.
            grid = self.formants.layout()
            first = grid.getItemPosition(grid.indexOf(self.formants.order))[0]
            for i in range(grid.count()):
                if grid.getItemPosition(i)[0] >= first:
                    grid.itemAt(i).widget().setVisible(mode == 7)
        self.summary.setText(self.analysis_summary)
        if mode == 4:
            self.stack.setCurrentWidget(self.audit)
            return
        self.stack.setCurrentWidget(self.canvas)
        a, fs = self.result, self.audio.fs
        n, k = len(a.spec.weights), a.frame_index
        self.figure.clear()
        if mode in (8,9,10,11,12):
            self.formants.map_axes = None
            panel = {8:self.robust,9:self.selectors,10:self.multiorder,11:self.vowel_space,
                     12:self.formant_tracks}[mode]
            self.summary.setText(panel.plot())
            self.canvas.draw_idle()
            return
        if mode == 7:
            self.summary.setText(self.formants.plot())
            self.canvas.draw_idle()
            return
        if mode == 6:
            self.summary.setText(self.tracking.plot(self.figure,self.audio,a,
                                                     self.framing[1],self.reference))
            self.canvas.draw_idle()
            return
        if mode == 5:
            self.summary.setText(draw_pitch(self.figure,self.audio,a,self.framing,self.reference))
            self.canvas.draw_idle()
            return
        top, bottom = self.figure.subplots(2,1,sharex=mode in (0,2,3))
        teal, orange = "#006f76", "#bb4a15"
        dt = a.spec.hop/fs
        t0 = a.offset/fs
        center = t0 + k*dt

        def heat(ax, matrix, low, high, label, limits):
            img = ax.imshow(matrix.T,extent=(t0-dt/2,t0+(len(matrix)-.5)*dt,low,high),
                            cmap="magma",origin="lower",aspect="auto",interpolation="nearest",
                            vmin=limits[0],vmax=limits[1])
            self.figure.colorbar(img,ax=ax,label=label)
            ax.axvline(center,color="white",ls=":",lw=1)
            ax.set_xlim(t0,t0+len(a.signal)/fs)

        if mode == 0:
            top.plot(t0+np.arange(len(a.signal))/fs,a.signal,color=teal,lw=.8)
            top.axvspan(center-n/(2*fs),center+n/(2*fs),color=orange,alpha=.2)
            top.set(ylabel="Amplitude (FS)",ylim=(-1.05,1.05))
            df = fs/n
            heat(bottom,a.magnitude_db,-df/2,a.frequencies[-1]+df/2,"dBFS",(-100,0))
            bottom.set(xlabel="Time (s)",ylabel="Frequency (Hz)")
        elif mode == 1:
            top.plot(a.frequencies,a.magnitude_db[k],color=teal)
            top.set(xlabel="Frequency (Hz)",ylabel="Level (dBFS)",ylim=(-120,6))
            bottom.plot(np.arange(1-n,n)*1000/fs,a.correlation,color=orange)
            bottom.set(xlabel="Lag (ms)",ylabel="Autocorrelation")
        elif mode == 2:
            heat(top,10*np.log10(np.maximum(a.mel,1e-12)),.5,15.5,"dB",(None,None))
            top.set_ylabel("Mel filter")
            heat(bottom,a.cepstra,-.5,14.5,"Coefficient",(None,None))
            bottom.set(xlabel="Time (s)",ylabel="DCT index")
        else:
            for name in dict.fromkeys(("Legacy v1","Hamming",self.active_window)):
                w = window(name,n)
                top.plot(w,label=name)
                bottom.plot(w-w[::-1],label=name)
            top.legend(fontsize="small")
            top.set_ylabel("Weight")
            bottom.set(xlabel="Sample",ylabel="Mirror difference")
        self.canvas.draw_idle()
