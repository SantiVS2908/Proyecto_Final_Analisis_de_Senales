import numpy as np
from oscillators import OscillatorBank


class FourierSynthesizer:
    """
    Motor de síntesis aditiva.
    Combina el banco de osciladores, aplica ganancia general y configura
    los presets de formas de onda (Senoidal, Cuadrada, Triangular y Diente de sierra).
    """
    def __init__(self, num_oscillators: int = 12, fs: int = 48000):
        self.fs = fs
        self.f0 = 440.0                 # Frecuencia fundamental inicial (Hz)
        self.master_gain = 0.3          # Volumen inicial reducido por seguridad
        self.anti_aliasing = True       # Bloqueo de armónicos >= fs/2
        self.bank = OscillatorBank(num_oscillators)
        self.set_waveform_preset("sine")

    def set_waveform_preset(self, waveform: str):
        """
        Configura amplitudes y fases de los osciladores según la Tabla 1 del proyecto.
        Los coeficientes negativos se implementan con amplitud positiva y fase = pi rad.
        """
        waveform = waveform.lower()
        for osc in self.bank.oscillators:
            k = osc.harmonic_number
            osc.enabled = True

            if waveform == "sine":
                osc.amplitude = 1.0 if k == 1 else 0.0
                osc.phase = 0.0

            elif waveform == "square":
                # Solo armónicos impares: A_k = 1/k, fase = 0
                if k % 2 == 1:
                    osc.amplitude = 1.0 / k
                    osc.phase = 0.0
                else:
                    osc.amplitude = 0.0
                    osc.phase = 0.0

            elif waveform == "triangle":
                # Solo armónicos impares: (-1)^m / k^2 donde k = 2m + 1
                if k % 2 == 1:
                    m = (k - 1) // 2
                    osc.amplitude = 1.0 / (k ** 2)
                    osc.phase = np.pi if (m % 2 == 1) else 0.0
                else:
                    osc.amplitude = 0.0
                    osc.phase = 0.0

            elif waveform == "sawtooth":
                # Todos los armónicos: (-1)^(k+1) / k
                osc.amplitude = 1.0 / k
                osc.phase = np.pi if (k % 2 == 0) else 0.0

    def synthesize_block(self, num_samples: int) -> np.ndarray:
        """
        Genera un bloque de muestras mezclado y con ganancia general aplicada.
        """
        raw_signal = self.bank.generate_signals(
            f0=self.f0,
            fs=self.fs,
            num_samples=num_samples,
            anti_aliasing=self.anti_aliasing
        )
        output = raw_signal * self.master_gain
        return np.clip(output, -1.0, 1.0).astype(np.float32)