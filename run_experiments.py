import numpy as np
import matplotlib.pyplot as plt
from synthesizer import FourierSynthesizer
from spectral_analyzer import analyze_spectrum, reconstruct_from_top_percent

FS = 48000
N_FFT = 4096

# Estilo limpio para gráficas de reporte técnico
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f8f9fa",
    "axes.grid": True,
    "grid.alpha": 0.4,
    "font.size": 10
})


def experimento_a():
    """Experimento A: Síntesis de formas de onda clásicas (Senoidal, Cuadrada, Triangular, Sierra)
    y comparación entre espectro teórico y espectro FFT medido."""
    print("=" * 70)
    print("EXPERIMENTO A: SÍNTESIS DE FORMAS DE ONDA CLÁSICAS (f0 = 440 Hz)")
    print("=" * 70)

    waveforms = [
        ("sine", "Senoidal"),
        ("square", "Cuadrada"),
        ("triangle", "Triangular"),
        ("sawtooth", "Diente de Sierra")
    ]

    fig, axes = plt.subplots(4, 2, figsize=(13, 12))
    fig.suptitle("Experimento A: Formas de Onda Clásicas en Tiempo y Frecuencia (f₀ = 440 Hz)",
                 fontsize=13, fontweight="bold")

    vis_samples = int(0.010 * FS)  # 10 ms (~4.4 periodos de 440 Hz)
    t_ms = np.arange(vis_samples) / FS * 1000.0

    for row, (key, title) in enumerate(waveforms):
        synth = FourierSynthesizer(num_oscillators=12, fs=FS)
        synth.f0 = 440.0
        synth.master_gain = 1.0  # Ganancia unitaria para comparar amplitudes teóricas directas
        synth.set_waveform_preset(key)

        signal = synth.synthesize_block(N_FFT)
        freqs, mag, _, f0_det = analyze_spectrum(signal, FS, window_type="hann", scale="linear")

        # Dominio del tiempo
        axes[row, 0].plot(t_ms, signal[:vis_samples], color="#1b5e20", linewidth=1.6)
        axes[row, 0].set_title(f"{title} - Dominio del Tiempo")
        axes[row, 0].set_xlabel("Tiempo (ms)")
        axes[row, 0].set_ylabel("Amplitud")
        axes[row, 0].set_ylim(-1.35, 1.35)

        # Dominio de la frecuencia
        axes[row, 1].plot(freqs, mag, color="#0d47a1", linewidth=1.4)
        axes[row, 1].set_title(f"{title} - Espectro de Magnitud FFT (f₀ det = {f0_det:.1f} Hz)")
        axes[row, 1].set_xlabel("Frecuencia (Hz)")
        axes[row, 1].set_ylabel("Magnitud")
        axes[row, 1].set_xlim(0, 6000)

        # Tabla numérica de los primeros 5 armónicos activos
        print(f"\n--- {title} (f0 detectada: {f0_det:.2f} Hz) ---")
        print(f"{'k':<4} {'Freq (Hz)':<12} {'Amp Teórica':<15} {'Mag FFT Medida':<16} {'Error Abs':<12}")
        for osc in synth.bank.oscillators[:7]:
            if not osc.enabled or osc.amplitude == 0:
                continue
            fk = osc.harmonic_number * 440.0
            idx_bin = np.argmin(np.abs(freqs - fk))
            # Buscar pico local en +-2 bins por fuga espectral
            local_slice = mag[max(0, idx_bin - 2):min(len(mag), idx_bin + 3)]
            measured = float(np.max(local_slice))
            err = abs(osc.amplitude - measured)
            print(f"{osc.harmonic_number:<4} {fk:<12.1f} {osc.amplitude:<15.4f} {measured:<16.4f} {err:<12.4f}")

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig("exp_a_formas_onda.png", dpi=300)
    print("\n[OK] Gráfica guardada: exp_a_formas_onda.png\n")


def experimento_b():
    """Experimento B: Influencia de la fase manteniendo idéntico el espectro de magnitud."""
    print("=" * 70)
    print("EXPERIMENTO B: INFLUENCIA DE LA FASE (MISMA MAGNITUD, DISTINTA FORMA)")
    print("=" * 70)

    configs = [
        ("Fase Cero (φ_k = 0)", [0.0, 0.0, 0.0, 0.0]),
        ("Fase Alternada (0, π, 0, π)", [0.0, np.pi, 0.0, np.pi]),
        ("Fase Cuadrática / Schroeder", [0.0, np.pi / 2, np.pi, 3 * np.pi / 2])
    ]

    amps = [1.0, 0.5, 0.333, 0.25]
    vis_samples = int(0.010 * FS)
    t_ms = np.arange(vis_samples) / FS * 1000.0

    fig, axes = plt.subplots(3, 2, figsize=(13, 9))
    fig.suptitle("Experimento B: Efecto de la Fase con Espectro de Magnitud Constante (f₀ = 440 Hz)",
                 fontsize=13, fontweight="bold")

    for row, (label, phases) in enumerate(configs):
        synth = FourierSynthesizer(num_oscillators=12, fs=FS)
        synth.f0 = 440.0
        synth.master_gain = 1.0
        for osc in synth.bank.oscillators:
            osc.enabled = False

        for k_idx, (a, p) in enumerate(zip(amps, phases)):
            synth.bank.oscillators[k_idx].enabled = True
            synth.bank.oscillators[k_idx].amplitude = a
            synth.bank.oscillators[k_idx].phase = p

        signal = synth.synthesize_block(N_FFT)
        freqs, mag, _, _ = analyze_spectrum(signal, FS, window_type="hann", scale="linear")

        peak_val = float(np.max(np.abs(signal)))
        rms_val = float(np.sqrt(np.mean(signal ** 2)))
        crest_factor = peak_val / rms_val

        print(f"{label:<32} | Pico: {peak_val:.4f} | RMS: {rms_val:.4f} | Factor de Cresta: {crest_factor:.4f}")

        axes[row, 0].plot(t_ms, signal[:vis_samples], color="#6a1b9a", linewidth=1.6)
        axes[row, 0].set_title(f"{label} - Forma de Onda (Pico={peak_val:.2f}, RMS={rms_val:.2f})")
        axes[row, 0].set_xlabel("Tiempo (ms)")
        axes[row, 0].set_ylabel("Amplitud")
        axes[row, 0].set_ylim(-2.2, 2.2)

        axes[row, 1].plot(freqs, mag, color="#00838f", linewidth=1.4)
        axes[row, 1].set_title(f"{label} - Espectro de Magnitud (Invariante)")
        axes[row, 1].set_xlabel("Frecuencia (Hz)")
        axes[row, 1].set_ylabel("Magnitud")
        axes[row, 1].set_xlim(0, 2500)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("exp_b_influencia_fase.png", dpi=300)
    print("\n[OK] Gráfica guardada: exp_b_influencia_fase.png\n")


def experimento_c():
    """Experimento C: Reconstrucción espectral mediante IDFT y cálculo de MSE / SER."""
    print("=" * 70)
    print("EXPERIMENTO C: RECONSTRUCCIÓN DE SEÑAL POR IDFT (COMPRESIÓN ESPECTRAL)")
    print("=" * 70)

    # Señal compleja multi-componente + ruido leve
    rng = np.random.default_rng(42)
    t = np.arange(FS * 1.0) / FS
    original = (
        0.50 * np.sin(2 * np.pi * 220 * t)
        + 0.25 * np.sin(2 * np.pi * 440 * t + 0.5)
        + 0.15 * np.sin(2 * np.pi * 880 * t)
        + 0.08 * np.sin(2 * np.pi * 1760 * t)
        + 0.02 * rng.normal(0, 1, len(t))
    ).astype(np.float32)

    percentages = [1.0, 5.0, 10.0, 25.0, 50.0, 100.0]
    plot_pcts = [1.0, 5.0, 25.0]

    print(f"{'% Conservado':<15} {'Bins Activos':<18} {'MSE':<16} {'SER (dB)':<12}")
    print("-" * 65)

    reconstructions = {}
    for pct in percentages:
        rec, mse, ser_db, k_keep, total_bins = reconstruct_from_top_percent(original, pct)
        ser_str = "Infinito" if np.isinf(ser_db) else f"{ser_db:.2f}"
        print(f"{pct:<15.1f} {f'{k_keep}/{total_bins}':<18} {mse:<16.6e} {ser_str:<12}")
        if pct in plot_pcts:
            reconstructions[pct] = (rec, mse, ser_db)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9))
    fig.suptitle("Experimento C: Reconstrucción Temporal por IDFT según Porcentaje de Coeficientes",
                 fontsize=13, fontweight="bold")

    n_vis = 600  # 12.5 ms
    t_ms = np.arange(n_vis) / FS * 1000.0

    for idx, pct in enumerate(plot_pcts):
        rec, mse, ser_db = reconstructions[pct]
        axes[idx].plot(t_ms, original[:n_vis], color="#2e7d32", linewidth=1.8, label="Original")
        axes[idx].plot(t_ms, rec[:n_vis], color="#e65100", linestyle="--", linewidth=1.4, label="Reconstruida (IDFT)")
        axes[idx].set_title(f"Conservando {pct:.0f}% de componentes | MSE = {mse:.3e} | SER = {ser_db:.2f} dB")
        axes[idx].set_xlabel("Tiempo (ms)")
        axes[idx].set_ylabel("Amplitud")
        axes[idx].legend(loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("exp_c_reconstruccion_idft.png", dpi=300)
    print("\n[OK] Gráfica guardada: exp_c_reconstruccion_idft.png\n")


if __name__ == "__main__":
    experimento_a()
    experimento_b()
    experimento_c()
    print("Todos los experimentos finalizaron correctamente.")