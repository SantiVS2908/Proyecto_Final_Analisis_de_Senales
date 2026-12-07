import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from synthesizer import FourierSynthesizer
from spectral_analyzer import analyze_spectrum, reconstruct_from_top_percent

FS = 48000
N_FFT = 4096

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f8f9fa",
    "axes.grid": True,
    "grid.alpha": 0.4,
    "font.size": 9.5
})


def experimento_a():
    """Experimento A: Síntesis de formas de onda clásicas (f0 = 440 Hz)."""
    print("=" * 72)
    print("EXPERIMENTO A: SÍNTESIS DE FORMAS DE ONDA CLÁSICAS (f0 = 440 Hz)")
    print("=" * 72)

    waveforms = [
        ("sine", "Senoidal"),
        ("square", "Cuadrada"),
        ("triangle", "Triangular"),
        ("sawtooth", "Diente de Sierra")
    ]

    fig, axes = plt.subplots(4, 2, figsize=(13, 12))
    fig.suptitle("Experimento A: Formas de Onda Clásicas en Tiempo y Frecuencia (f₀ = 440 Hz)",
                 fontsize=13, fontweight="bold")

    vis_samples = int(0.010 * FS)
    t_ms = np.arange(vis_samples) / FS * 1000.0

    for row, (key, title) in enumerate(waveforms):
        synth = FourierSynthesizer(num_oscillators=12, fs=FS)
        synth.f0 = 440.0
        synth.master_gain = 1.0
        synth.set_waveform_preset(key)

        signal = synth.synthesize_block(N_FFT)
        freqs, mag, _, f0_det = analyze_spectrum(signal, FS, window_type="hann", scale="linear")

        axes[row, 0].plot(t_ms, signal[:vis_samples], color="#1b5e20", linewidth=1.6)
        axes[row, 0].set_title(f"{title} - Dominio del Tiempo")
        axes[row, 0].set_xlabel("Tiempo (ms)")
        axes[row, 0].set_ylabel("Amplitud")
        axes[row, 0].set_ylim(-1.35, 1.35)

        axes[row, 1].plot(freqs, mag, color="#0d47a1", linewidth=1.4)
        axes[row, 1].set_title(f"{title} - Espectro de Magnitud FFT (f₀ det = {f0_det:.2f} Hz)")
        axes[row, 1].set_xlabel("Frecuencia (Hz)")
        axes[row, 1].set_ylabel("Magnitud")
        axes[row, 1].set_xlim(0, 6000)

        print(f"\n--- {title} (f0 detectada: {f0_det:.2f} Hz) ---")
        print(f"{'k':<4} {'Freq (Hz)':<12} {'Amp Teórica':<15} {'Mag FFT Medida':<16} {'Error Abs':<12}")
        for osc in synth.bank.oscillators[:7]:
            if not osc.enabled or osc.amplitude == 0:
                continue
            fk = osc.harmonic_number * 440.0
            idx_bin = np.argmin(np.abs(freqs - fk))
            local_slice = mag[max(0, idx_bin - 2):min(len(mag), idx_bin + 3)]
            measured = float(np.max(local_slice))
            err = abs(osc.amplitude - measured)
            print(f"{osc.harmonic_number:<4} {fk:<12.1f} {osc.amplitude:<15.4f} {measured:<16.4f} {err:<12.4f}")

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig("exp_a_formas_onda.png", dpi=300)
    print("\n[OK] Gráfica guardada: exp_a_formas_onda.png\n")


def experimento_b():
    """Experimento B: x(t) = A sin(w0 t) + (A/3) sin(3 w0 t + phi) con f0 alineada a bin DFT."""
    print("=" * 72)
    print("EXPERIMENTO B: INFLUENCIA DE LA FASE (DOS COMPONENTES, BIN ALINEADO)")
    print("=" * 72)

    # Frecuencia fundamental alineada exactamente al bin 38 (38 * 48000 / 4096 = 445.3125 Hz)
    f0_aligned = 38 * (FS / N_FFT)
    print(f"Frecuencia fundamental alineada (bin 38): f0 = {f0_aligned:.4f} Hz | 3*f0 = {3*f0_aligned:.4f} Hz\n")

    configs = [
        ("φ = 0 rad (0°)", 0.0),
        ("φ = π/4 rad (45°)", np.pi / 4.0),
        ("φ = π/2 rad (90°)", np.pi / 2.0),
        ("φ = π rad (180°)", np.pi)
    ]

    vis_samples = int(0.009 * FS)
    t_ms = np.arange(vis_samples) / FS * 1000.0

    fig, axes = plt.subplots(4, 3, figsize=(15, 11))
    fig.suptitle(f"Experimento B: Influencia de la Fase en x(t) = sin(ω₀t) + (1/3)sin(3ω₀t + φ) (f₀ = {f0_aligned:.2f} Hz)",
                 fontsize=13, fontweight="bold")

    for row, (label, phi) in enumerate(configs):
        synth = FourierSynthesizer(num_oscillators=12, fs=FS)
        synth.f0 = f0_aligned
        synth.master_gain = 1.0
        for osc in synth.bank.oscillators:
            osc.enabled = False

        # k = 1 -> A = 1.0, fase = 0
        synth.bank.oscillators[0].enabled = True
        synth.bank.oscillators[0].amplitude = 1.0
        synth.bank.oscillators[0].phase = 0.0

        # k = 3 -> A = 1/3, fase = phi
        synth.bank.oscillators[2].enabled = True
        synth.bank.oscillators[2].amplitude = 1.0 / 3.0
        synth.bank.oscillators[2].phase = phi

        signal = synth.synthesize_block(N_FFT)

        # FFT con ventana rectangular (sin fuga espectral al estar alineada al bin)
        X = np.fft.rfft(signal)
        freqs = np.fft.rfftfreq(N_FFT, d=1.0 / FS)
        mag = np.abs(X) * 2.0 / N_FFT
        mag[0] /= 2.0

        # Fase en grados solo en componentes significativas (mag > 0.05) para visualización limpia
        phase_deg = np.where(mag > 0.05, np.degrees(np.angle(X)), 0.0)

        peak_val = float(np.max(np.abs(signal)))
        rms_val = float(np.sqrt(np.mean(signal ** 2)))
        crest_factor = peak_val / rms_val

        mag_f0 = mag[38]
        mag_3f0 = mag[114]
        ang_f0 = phase_deg[38]
        ang_3f0 = phase_deg[114]

        print(f"{label:<20} | Pico: {peak_val:.4f} | RMS: {rms_val:.4f} | Cresta: {crest_factor:.4f} "
              f"| |X(f0)|={mag_f0:.4f}, |X(3f0)|={mag_3f0:.4f} | ∠X(f0)={ang_f0:.1f}°, ∠X(3f0)={ang_3f0:.1f}°")

        # Tiempo
        axes[row, 0].plot(t_ms, signal[:vis_samples], color="#6a1b9a", linewidth=1.6)
        axes[row, 0].set_title(f"{label} - Tiempo (Pico={peak_val:.2f}, RMS={rms_val:.2f})")
        axes[row, 0].set_xlabel("Tiempo (ms)")
        axes[row, 0].set_ylabel("Amplitud")
        axes[row, 0].set_ylim(-1.45, 1.45)

        # Magnitud
        axes[row, 1].stem(freqs[:160], mag[:160], linefmt="#00838f", markerfmt="o", basefmt=" ")
        axes[row, 1].set_title(f"{label} - Espectro de Magnitud")
        axes[row, 1].set_xlabel("Frecuencia (Hz)")
        axes[row, 1].set_ylabel("Magnitud")
        axes[row, 1].set_xlim(0, 1800)
        axes[row, 1].set_ylim(0, 1.15)

        # Fase
        axes[row, 2].stem(freqs[:160], phase_deg[:160], linefmt="#d84315", markerfmt="s", basefmt=" ")
        axes[row, 2].set_title(f"{label} - Espectro de Fase (°)")
        axes[row, 2].set_xlabel("Frecuencia (Hz)")
        axes[row, 2].set_ylabel("Fase (grados)")
        axes[row, 2].set_xlim(0, 1800)
        axes[row, 2].set_ylim(-195, 195)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("exp_b_influencia_fase.png", dpi=300)
    print("\n[OK] Gráfica guardada: exp_b_influencia_fase.png\n")


def _get_or_create_wav():
    """Busca un archivo WAV de entrada (no generado por reconstrucción) o crea uno armónico."""
    candidates = [f for f in sorted(glob.glob("*.wav")) if not f.startswith("rec_")]
    if candidates:
        return candidates[0]

    wav_name = "audio_prueba.wav"
    fs_wav = 44100
    dur = 1.5
    t = np.arange(int(fs_wav * dur)) / fs_wav
    # Envolvente acústica + armónicos tipo instrumento musical + ruido ambiente leve
    env = np.exp(-2.2 * t) * (1.0 - np.exp(-40.0 * t))
    rng = np.random.default_rng(42)
    sig = env * (
        0.55 * np.sin(2 * np.pi * 220.0 * t)
        + 0.30 * np.sin(2 * np.pi * 440.0 * t + 0.4)
        + 0.18 * np.sin(2 * np.pi * 660.0 * t + 1.1)
        + 0.10 * np.sin(2 * np.pi * 1100.0 * t)
        + 0.06 * np.sin(2 * np.pi * 1760.0 * t)
    ) + 0.015 * rng.normal(0, 1, len(t))
    sig = sig / np.max(np.abs(sig)) * 0.9
    wavfile.write(wav_name, fs_wav, (sig * 32767).astype(np.int16))
    return wav_name


def experimento_c():
    """Experimento C: Carga de audio WAV, análisis DFT y reconstrucción IDFT (100%, 10%, 1%)."""
    print("=" * 72)
    print("EXPERIMENTO C: ANÁLISIS Y RECONSTRUCCIÓN DE AUDIO WAV MEDIANTE IDFT")
    print("=" * 72)

    wav_file = _get_or_create_wav()
    fs_wav, data = wavfile.read(wav_file)
    channels = 1 if data.ndim == 1 else data.shape[1]

    if data.ndim > 1:
        data = np.mean(data, axis=1)

    if np.issubdtype(data.dtype, np.integer):
        max_int = float(np.iinfo(data.dtype).max)
        original = (data.astype(np.float32) / max_int)
    else:
        original = data.astype(np.float32)

    print(f"Archivo analizado: {wav_file} | fs = {fs_wav} Hz | Canales orig: {channels} -> Mono | Muestras: {len(original)}\n")

    percentages = [100.0, 10.0, 1.0]
    print(f"{'% Conservado':<15} {'Bins Activos':<18} {'MSE':<16} {'SER (dB)':<12} {'Archivo WAV'}")
    print("-" * 80)

    results = {}
    for pct in percentages:
        rec, mse, ser_db, k_keep, total_bins = reconstruct_from_top_percent(original, pct)
        ser_str = "Infinito" if np.isinf(ser_db) else f"{ser_db:.2f}"
        out_wav = f"rec_{int(pct)}pct.wav"
        rec_norm = np.clip(rec, -1.0, 1.0)
        wavfile.write(out_wav, fs_wav, (rec_norm * 32767).astype(np.int16))
        print(f"{pct:<15.1f} {f'{k_keep}/{total_bins}':<18} {mse:<16.6e} {ser_str:<12} {out_wav}")
        results[pct] = (rec, mse, ser_db, k_keep, total_bins)

    fig, axes = plt.subplots(3, 2, figsize=(13, 9.5))
    fig.suptitle(f"Experimento C: Reconstrucción IDFT de Audio ({wav_file}, fs = {fs_wav} Hz)",
                 fontsize=13, fontweight="bold")

    start_idx = int(0.10 * fs_wav)
    n_vis = int(0.015 * fs_wav)
    t_ms = np.arange(n_vis) / fs_wav * 1000.0

    freqs_orig = np.fft.rfftfreq(len(original), d=1.0 / fs_wav)
    mag_orig = np.abs(np.fft.rfft(original)) * 2.0 / len(original)

    for row, pct in enumerate(percentages):
        rec, mse, ser_db, k_keep, total_bins = results[pct]
        ser_label = "∞ dB" if np.isinf(ser_db) else f"{ser_db:.2f} dB"

        # Tiempo
        axes[row, 0].plot(t_ms, original[start_idx:start_idx + n_vis], color="#2e7d32", linewidth=1.6, label="Original")
        axes[row, 0].plot(t_ms, rec[start_idx:start_idx + n_vis], color="#e65100", linestyle="--", linewidth=1.3, label="IDFT")
        axes[row, 0].set_title(f"{pct:.0f}% Coeficientes ({k_keep}/{total_bins}) - Tiempo | SER = {ser_label}")
        axes[row, 0].set_xlabel("Tiempo (ms)")
        axes[row, 0].set_ylabel("Amplitud")
        axes[row, 0].legend(loc="upper right")

        # Espectro
        mag_rec = np.abs(np.fft.rfft(rec)) * 2.0 / len(rec)
        axes[row, 1].plot(freqs_orig, mag_orig, color="#1565c0", linewidth=1.4, label="Original")
        axes[row, 1].plot(freqs_orig, mag_rec, color="#ef6c00", linestyle="--", linewidth=1.2, label="Reconstruido")
        axes[row, 1].set_title(f"{pct:.0f}% Coeficientes - Espectro | MSE = {mse:.3e}")
        axes[row, 1].set_xlabel("Frecuencia (Hz)")
        axes[row, 1].set_ylabel("Magnitud")
        axes[row, 1].set_xlim(0, 3000)
        axes[row, 1].legend(loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("exp_c_reconstruccion_idft.png", dpi=300)
    print("\n[OK] Gráfica guardada: exp_c_reconstruccion_idft.png\n")


if __name__ == "__main__":
    experimento_a()
    experimento_b()
    experimento_c()
    print("Todos los experimentos finalizaron correctamente.")