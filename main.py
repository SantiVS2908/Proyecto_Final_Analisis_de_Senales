import sys
import numpy as np
from scipy.io import wavfile
import sounddevice as sd

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QPushButton, QSlider, QCheckBox, QComboBox,
    QTabWidget, QGroupBox, QScrollArea, QFileDialog, QMessageBox, QDoubleSpinBox
)
import pyqtgraph as pg

from synthesizer import FourierSynthesizer
from audio_engine import AudioEngine
from spectral_analyzer import analyze_spectrum, reconstruct_from_top_percent


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Fourier Synth Lab - Sintetizador Digital y Analizador Espectral")
        self.resize(1320, 820)

        # Núcleo DSP y motor de audio
        self.fs = 48000
        self.synth = FourierSynthesizer(num_oscillators=12, fs=self.fs)
        self.audio = AudioEngine(self.synth, block_size=512, buffer_size=8192)

        # Parámetros de análisis espectral
        self.fft_size = 4096
        self.window_type = "hann"
        self.mag_scale = "linear"

        # Variables para modo reconstrucción WAV
        self.wav_fs = None
        self.wav_original = None
        self.wav_reconstructed = None

        # Configurar estilo limpio para gráficas
        pg.setConfigOption("background", "#181a1f")
        pg.setConfigOption("foreground", "#e0e0e0")
        pg.setConfigOptions(antialias=True)

        self._build_ui()
        self._sync_oscillator_widgets_from_synth()

        # Timer de actualización gráfica (~25 FPS)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._update_realtime_plots)
        self.timer.start(40)

    def _build_ui(self):
        tabs = QTabWidget()
        self.setCentralWidget(tabs)

        # Pestaña 1: Síntesis + Tiempo Real
        synth_tab = QWidget()
        self._build_synth_tab(synth_tab)
        tabs.addTab(synth_tab, "1. Síntesis y Análisis en Tiempo Real")

        # Pestaña 2: Reconstrucción IDFT
        recon_tab = QWidget()
        self._build_reconstruction_tab(recon_tab)
        tabs.addTab(recon_tab, "2. Reconstrucción de Audio (IDFT)")

    # =========================================================================
    # PESTAÑA 1: SÍNTESIS Y ANÁLISIS EN TIEMPO REAL
    # =========================================================================
    def _build_synth_tab(self, parent: QWidget):
        root_layout = QVBoxLayout(parent)

        # --- PANEL SUPERIOR: CONFIGURACIÓN GENERAL ---
        top_group = QGroupBox("Panel de Configuración General")
        top_layout = QHBoxLayout(top_group)

        # Play / Pausa
        self.btn_play = QPushButton("▶ Iniciar Audio")
        self.btn_play.setCheckable(True)
        self.btn_play.setStyleSheet("font-weight: bold; padding: 6px 14px;")
        self.btn_play.toggled.connect(self._toggle_audio)
        top_layout.addWidget(self.btn_play)

        # Frecuencia fundamental f0
        top_layout.addWidget(QLabel("Frecuencia f₀ (Hz):"))
        self.spin_f0 = QDoubleSpinBox()
        self.spin_f0.setRange(20.0, 5000.0)
        self.spin_f0.setValue(440.0)
        self.spin_f0.setSingleStep(10.0)
        self.spin_f0.valueChanged.connect(self._on_f0_changed)
        top_layout.addWidget(self.spin_f0)

        self.slider_f0 = QSlider(Qt.Horizontal)
        self.slider_f0.setRange(50, 2000)
        self.slider_f0.setValue(440)
        self.slider_f0.setFixedWidth(160)
        self.slider_f0.valueChanged.connect(lambda v: self.spin_f0.setValue(float(v)))
        top_layout.addWidget(self.slider_f0)

        # Volumen general
        top_layout.addWidget(QLabel("Volumen:"))
        self.slider_vol = QSlider(Qt.Horizontal)
        self.slider_vol.setRange(0, 100)
        self.slider_vol.setValue(30)
        self.slider_vol.setFixedWidth(110)
        self.slider_vol.valueChanged.connect(self._on_volume_changed)
        top_layout.addWidget(self.slider_vol)
        self.lbl_vol = QLabel("30%")
        top_layout.addWidget(self.lbl_vol)

        # Presets de formas de onda
        top_layout.addWidget(QLabel("Forma de onda:"))
        for name, key in [("Senoidal", "sine"), ("Cuadrada", "square"),
                          ("Triangular", "triangle"), ("Sierra", "sawtooth")]:
            btn = QPushButton(name)
            btn.clicked.connect(lambda checked=False, k=key: self._apply_preset(k))
            top_layout.addWidget(btn)

        # Protección Anti-Aliasing
        self.chk_antialias = QCheckBox("Anti-Aliasing (< fs/2)")
        self.chk_antialias.setChecked(True)
        self.chk_antialias.toggled.connect(self._on_antialias_toggled)
        top_layout.addWidget(self.chk_antialias)

        root_layout.addWidget(top_group)

        # --- CUERPO CENTRAL: IZQUIERDA (OSCILADORES) + DERECHA (GRÁFICAS) ---
        body_layout = QHBoxLayout()

        # Panel izquierdo: Banco de 12 Osciladores
        osc_group = QGroupBox("Banco de Osciladores Armónicos (12)")
        osc_group.setFixedWidth(430)
        osc_vbox = QVBoxLayout(osc_group)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_content = QWidget()
        grid = QGridLayout(scroll_content)
        grid.setSpacing(6)

        grid.addWidget(QLabel("<b>Act</b>"), 0, 0)
        grid.addWidget(QLabel("<b>Armónico / Freq</b>"), 0, 1)
        grid.addWidget(QLabel("<b>Amplitud</b>"), 0, 2)
        grid.addWidget(QLabel("<b>Fase (rad)</b>"), 0, 3)

        self.osc_widgets = []
        for idx, osc in enumerate(self.synth.bank.oscillators):
            row = idx + 1
            chk = QCheckBox()
            chk.setChecked(osc.enabled)

            lbl_freq = QLabel(f"k={osc.harmonic_number} ({osc.harmonic_number * 440:.0f} Hz)")
            lbl_freq.setFixedWidth(115)

            sld_amp = QSlider(Qt.Horizontal)
            sld_amp.setRange(0, 100)
            sld_amp.setValue(int(osc.amplitude * 100))

            sld_phase = QSlider(Qt.Horizontal)
            sld_phase.setRange(0, 628)  # 0 a 2*pi * 100
            sld_phase.setValue(0)

            chk.toggled.connect(lambda state, i=idx: self._on_osc_enabled(i, state))
            sld_amp.valueChanged.connect(lambda val, i=idx: self._on_osc_amp(i, val / 100.0))
            sld_phase.valueChanged.connect(lambda val, i=idx: self._on_osc_phase(i, val / 100.0))

            grid.addWidget(chk, row, 0)
            grid.addWidget(lbl_freq, row, 1)
            grid.addWidget(sld_amp, row, 2)
            grid.addWidget(sld_phase, row, 3)

            self.osc_widgets.append({
                "chk": chk,
                "lbl_freq": lbl_freq,
                "sld_amp": sld_amp,
                "sld_phase": sld_phase
            })

        scroll.setWidget(scroll_content)
        osc_vbox.addWidget(scroll)
        body_layout.addWidget(osc_group)

        # Panel derecho: Gráficas y Configuración del Analizador
        right_vbox = QVBoxLayout()

        analysis_bar = QGroupBox("Configuración del Análisis Espectral")
        abar_layout = QHBoxLayout(analysis_bar)

        abar_layout.addWidget(QLabel("Bloque FFT (N):"))
        self.combo_n = QComboBox()
        self.combo_n.addItems(["1024", "2048", "4096", "8192"])
        self.combo_n.setCurrentText("4096")
        self.combo_n.currentTextChanged.connect(self._on_analysis_params_changed)
        abar_layout.addWidget(self.combo_n)

        abar_layout.addWidget(QLabel("Ventana:"))
        self.combo_win = QComboBox()
        self.combo_win.addItems(["Hann", "Rectangular"])
        self.combo_win.currentTextChanged.connect(self._on_analysis_params_changed)
        abar_layout.addWidget(self.combo_win)

        abar_layout.addWidget(QLabel("Escala Magnitud:"))
        self.combo_scale = QComboBox()
        self.combo_scale.addItems(["Lineal", "Decibeles (dB)"])
        self.combo_scale.currentTextChanged.connect(self._on_analysis_params_changed)
        abar_layout.addWidget(self.combo_scale)

        self.lbl_detected_f0 = QLabel("f₀ detectada: -- Hz | Δf: 11.72 Hz")
        self.lbl_detected_f0.setStyleSheet("color: #4fc3f7; font-weight: bold;")
        abar_layout.addWidget(self.lbl_detected_f0)

        right_vbox.addWidget(analysis_bar)

        # Gráfica 1: Osciloscopio (Dominio del Tiempo)
        self.plot_time = pg.PlotWidget(title="Monitor en el Dominio del Tiempo (Osciloscopio)")
        self.plot_time.setLabel("bottom", "Tiempo", units="ms")
        self.plot_time.setLabel("left", "Amplitud")
        self.plot_time.setYRange(-1.1, 1.1)
        self.plot_time.showGrid(x=True, y=True, alpha=0.3)
        self.curve_time = self.plot_time.plot(pen=pg.mkPen("#00e676", width=2))
        right_vbox.addWidget(self.plot_time)

        # Gráfica 2: Espectro de Magnitud
        self.plot_mag = pg.PlotWidget(title="Analizador Espectral - Magnitud (FFT)")
        self.plot_mag.setLabel("bottom", "Frecuencia", units="Hz")
        self.plot_mag.setLabel("left", "Magnitud")
        self.plot_mag.setXRange(0, 8000)
        self.plot_mag.showGrid(x=True, y=True, alpha=0.3)
        self.curve_mag = self.plot_mag.plot(pen=pg.mkPen("#29b6f6", width=2))
        right_vbox.addWidget(self.plot_mag)

        # Gráfica 3: Espectro de Fase
        self.plot_phase = pg.PlotWidget(title="Espectro de Fase (rad)")
        self.plot_phase.setLabel("bottom", "Frecuencia", units="Hz")
        self.plot_phase.setLabel("left", "Fase (rad)")
        self.plot_phase.setXRange(0, 8000)
        self.plot_phase.setYRange(-3.5, 3.5)
        self.plot_phase.showGrid(x=True, y=True, alpha=0.3)
        self.curve_phase = self.plot_phase.plot(pen=pg.mkPen("#ffb74d", width=1.5))
        right_vbox.addWidget(self.plot_phase)

        body_layout.addLayout(right_vbox)
        root_layout.addLayout(body_layout)

    # =========================================================================
    # PESTAÑA 2: RECONSTRUCCIÓN POR IDFT (MODO RECONSTRUCCIÓN / EXPERIMENTO C)
    # =========================================================================
    def _build_reconstruction_tab(self, parent: QWidget):
        layout = QVBoxLayout(parent)

        ctrl_group = QGroupBox("Control de Reconstrucción Espectral (IDFT)")
        ctrl_layout = QHBoxLayout(ctrl_group)

        btn_load = QPushButton("📂 Cargar Archivo WAV")
        btn_load.clicked.connect(self._load_wav_file)
        ctrl_layout.addWidget(btn_load)

        self.lbl_wav_info = QLabel("Ningún archivo cargado (o usa señal de prueba)")
        ctrl_layout.addWidget(self.lbl_wav_info)

        btn_gen_test = QPushButton("Generar Señal Compleja de Prueba")
        btn_gen_test.clicked.connect(self._generate_demo_signal_for_idft)
        ctrl_layout.addWidget(btn_gen_test)

        ctrl_layout.addWidget(QLabel("Componentes conservadas (%):"))
        self.slider_keep = QSlider(Qt.Horizontal)
        self.slider_keep.setRange(1, 100)
        self.slider_keep.setValue(10)
        self.slider_keep.setFixedWidth(180)
        self.slider_keep.valueChanged.connect(self._update_idft_reconstruction)
        ctrl_layout.addWidget(self.slider_keep)

        self.lbl_keep_pct = QLabel("10%")
        self.lbl_keep_pct.setStyleSheet("font-weight: bold;")
        ctrl_layout.addWidget(self.lbl_keep_pct)

        btn_play_orig = QPushButton("▶ Escuchar Original")
        btn_play_orig.clicked.connect(lambda: self._play_wav_array(self.wav_original))
        ctrl_layout.addWidget(btn_play_orig)

        btn_play_rec = QPushButton("▶ Escuchar Reconstruida")
        btn_play_rec.clicked.connect(lambda: self._play_wav_array(self.wav_reconstructed))
        ctrl_layout.addWidget(btn_play_rec)

        layout.addWidget(ctrl_group)

        # Métricas MSE y SER
        self.lbl_metrics = QLabel("MSE: -- | SER: -- dB | Coeficientes activos: -- / --")
        self.lbl_metrics.setStyleSheet("font-size: 14px; font-weight: bold; color: #81c784; padding: 6px;")
        layout.addWidget(self.lbl_metrics)

        # Gráficas de comparación temporal
        self.plot_idft_time = pg.PlotWidget(title="Comparación Temporal: Original (Verde) vs Reconstruida IDFT (Naranja)")
        self.plot_idft_time.setLabel("bottom", "Tiempo", units="s")
        self.plot_idft_time.setLabel("left", "Amplitud")
        self.plot_idft_time.addLegend()
        self.plot_idft_time.showGrid(x=True, y=True, alpha=0.3)
        self.curve_idft_orig = self.plot_idft_time.plot(pen=pg.mkPen("#00e676", width=1.5), name="Original")
        self.curve_idft_rec = self.plot_idft_time.plot(pen=pg.mkPen("#ff7043", width=1.5), name="Reconstruida")
        layout.addWidget(self.plot_idft_time)

    # =========================================================================
    # CALLBACKS Y LÓGICA DE INTERFAZ
    # =========================================================================
    def _toggle_audio(self, checked: bool):
        if checked:
            self.btn_play.setText("⏸ Pausar Audio")
            self.audio.start()
        else:
            self.btn_play.setText("▶ Iniciar Audio")
            self.audio.pause()

    def _on_f0_changed(self, val: float):
        with self.audio.lock:
            self.synth.f0 = val
        self.slider_f0.blockSignals(True)
        self.slider_f0.setValue(int(min(2000, max(50, val))))
        self.slider_f0.blockSignals(False)
        self._update_oscillator_freq_labels()

    def _on_volume_changed(self, val: int):
        self.lbl_vol.setText(f"{val}%")
        with self.audio.lock:
            self.synth.master_gain = val / 100.0

    def _on_antialias_toggled(self, checked: bool):
        with self.audio.lock:
            self.synth.anti_aliasing = checked
        self._update_oscillator_freq_labels()

    def _apply_preset(self, waveform_key: str):
        with self.audio.lock:
            self.synth.set_waveform_preset(waveform_key)
        self._sync_oscillator_widgets_from_synth()

    def _on_osc_enabled(self, idx: int, state: bool):
        with self.audio.lock:
            self.synth.bank.oscillators[idx].enabled = state

    def _on_osc_amp(self, idx: int, amp: float):
        with self.audio.lock:
            self.synth.bank.oscillators[idx].amplitude = amp

    def _on_osc_phase(self, idx: int, phase: float):
        with self.audio.lock:
            self.synth.bank.oscillators[idx].phase = phase

    def _sync_oscillator_widgets_from_synth(self):
        for osc, w in zip(self.synth.bank.oscillators, self.osc_widgets):
            w["chk"].blockSignals(True)
            w["sld_amp"].blockSignals(True)
            w["sld_phase"].blockSignals(True)

            w["chk"].setChecked(osc.enabled)
            w["sld_amp"].setValue(int(round(osc.amplitude * 100)))
            w["sld_phase"].setValue(int(round(osc.phase * 100)))

            w["chk"].blockSignals(False)
            w["sld_amp"].blockSignals(False)
            w["sld_phase"].blockSignals(False)
        self._update_oscillator_freq_labels()

    def _update_oscillator_freq_labels(self):
        f0 = self.synth.f0
        nyquist = self.fs / 2.0
        for osc, w in zip(self.synth.bank.oscillators, self.osc_widgets):
            fk = osc.harmonic_number * f0
            w["lbl_freq"].setText(f"k={osc.harmonic_number} ({fk:.0f} Hz)")
            if fk >= nyquist:
                w["lbl_freq"].setStyleSheet("color: #ef5350;")
            else:
                w["lbl_freq"].setStyleSheet("color: #e0e0e0;")

    def _on_analysis_params_changed(self):
        self.fft_size = int(self.combo_n.currentText())
        self.window_type = "hann" if self.combo_win.currentText() == "Hann" else "rectangular"
        self.mag_scale = "db" if "Decibeles" in self.combo_scale.currentText() else "linear"

    def _update_realtime_plots(self):
        if self.audio.is_playing:
            samples = self.audio.get_latest_samples(self.fft_size)
        else:
            temp_synth = FourierSynthesizer(num_oscillators=12, fs=self.fs)
            temp_synth.f0 = self.synth.f0
            temp_synth.master_gain = self.synth.master_gain
            temp_synth.anti_aliasing = self.synth.anti_aliasing
            for src, dst in zip(self.synth.bank.oscillators, temp_synth.bank.oscillators):
                dst.enabled = src.enabled
                dst.amplitude = src.amplitude
                dst.phase = src.phase
            samples = temp_synth.synthesize_block(self.fft_size)

        # 1. Actualizar Osciloscopio (~15 ms = 720 muestras)
        vis_samples = min(720, len(samples))
        t_ms = np.arange(vis_samples) / self.fs * 1000.0
        self.curve_time.setData(t_ms, samples[:vis_samples])

        # 2. Calcular y actualizar Espectros de Magnitud y Fase
        freqs, mag, phases, f0_det = analyze_spectrum(
            samples, self.fs, window_type=self.window_type, scale=self.mag_scale
        )
        self.curve_mag.setData(freqs, mag)
        self.curve_phase.setData(freqs, phases)

        df = self.fs / self.fft_size
        self.lbl_detected_f0.setText(f"f₀ detectada: {f0_det:.1f} Hz | Δf: {df:.2f} Hz")

    # =========================================================================
    # LÓGICA DE RECONSTRUCCIÓN WAV (IDFT)
    # =========================================================================
    def _load_wav_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Seleccionar archivo WAV", "", "Archivos WAV (*.wav)")
        if not path:
            return
        try:
            fs, data = wavfile.read(path)
            if data.ndim > 1:
                data = np.mean(data, axis=1)
            if np.issubdtype(data.dtype, np.integer):
                max_val = np.iinfo(data.dtype).max
                data = data.astype(np.float32) / max_val
            else:
                data = data.astype(np.float32)

            max_samples = fs * 5
            if len(data) > max_samples:
                data = data[:max_samples]

            self.wav_fs = fs
            self.wav_original = data
            self.lbl_wav_info.setText(f"Cargado ({fs} Hz, {len(data)/fs:.2f} s)")
            self._update_idft_reconstruction()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"No se pudo leer el WAV:\n{e}")

    def _generate_demo_signal_for_idft(self):
        self.wav_fs = 48000
        t = np.arange(self.wav_fs * 1.5) / self.wav_fs
        sig = (
            0.5 * np.sin(2 * np.pi * 220 * t)
            + 0.25 * np.sin(2 * np.pi * 440 * t + 0.5)
            + 0.15 * np.sin(2 * np.pi * 880 * t)
            + 0.08 * np.sin(2 * np.pi * 1760 * t)
            + 0.02 * np.random.normal(0, 1, len(t))
        )
        self.wav_original = np.clip(sig, -1.0, 1.0).astype(np.float32)
        self.lbl_wav_info.setText("Señal de prueba (48000 Hz, 1.50 s)")
        self._update_idft_reconstruction()

    def _update_idft_reconstruction(self):
        pct = self.slider_keep.value()
        self.lbl_keep_pct.setText(f"{pct}%")
        if self.wav_original is None:
            return

        rec, mse, ser_db, k_keep, total_bins = reconstruct_from_top_percent(self.wav_original, float(pct))
        self.wav_reconstructed = rec

        ser_str = "∞" if np.isinf(ser_db) else f"{ser_db:.2f}"
        self.lbl_metrics.setText(
            f"MSE: {mse:.6e}  |  SER: {ser_str} dB  |  Coeficientes conservados: {k_keep} / {total_bins} ({pct}%)"
        )

        n_vis = min(2000, len(self.wav_original))
        t = np.arange(n_vis) / self.wav_fs
        self.curve_idft_orig.setData(t, self.wav_original[:n_vis])
        self.curve_idft_rec.setData(t, self.wav_reconstructed[:n_vis])

    def _play_wav_array(self, arr):
        if arr is None or self.wav_fs is None:
            return
        self.btn_play.setChecked(False)
        sd.stop()
        sd.play(arr, self.wav_fs)

    def closeEvent(self, event):
        self.audio.stop_stream()
        sd.stop()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())