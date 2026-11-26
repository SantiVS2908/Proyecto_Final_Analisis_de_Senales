import numpy as np


class Oscillator:
    """
    Representa un oscilador sinusoidal individual con acumulador de fase
    para garantizar continuidad entre bloques de audio consecutivos.
    """
    def __init__(self, harmonic_number: int, amplitude: float = 0.0, phase: float = 0.0, enabled: bool = True):
        self.harmonic_number = harmonic_number  # k = 1, 2, 3, ...
        self.amplitude = amplitude              # A_k
        self.phase = phase                      # phi_k en radianes
        self.enabled = enabled                  # Encendido / Apagado
        self.phase_acc = 0.0                    # theta_k[n] acumulado

    def reset_phase(self):
        self.phase_acc = 0.0

    def generate(self, f0: float, fs: int, num_samples: int, anti_aliasing: bool = True) -> np.ndarray:
        """
        Genera 'num_samples' muestras de la componente sinusoidal k * f0.
        """
        if not self.enabled or self.amplitude == 0.0:
            freq = self.harmonic_number * f0
            phase_inc = 2.0 * np.pi * freq / fs
            self.phase_acc = (self.phase_acc + num_samples * phase_inc) % (2.0 * np.pi)
            return np.zeros(num_samples, dtype=np.float32)

        freq = self.harmonic_number * f0

        # Protección Anti-Aliasing: k * f0 < fs / 2 (Teorema de Nyquist)
        if anti_aliasing and freq >= (fs / 2.0):
            return np.zeros(num_samples, dtype=np.float32)

        # Incremento de fase por muestra: 2 * pi * f_k / f_s
        phase_inc = 2.0 * np.pi * freq / fs

        # Vector de fases instantáneas para este bloque
        n = np.arange(num_samples, dtype=np.float64)
        instant_phases = self.phase_acc + n * phase_inc + self.phase

        # Actualizamos el acumulador para el siguiente bloque (módulo 2*pi)
        self.phase_acc = (self.phase_acc + num_samples * phase_inc) % (2.0 * np.pi)

        signal = self.amplitude * np.sin(instant_phases)
        return signal.astype(np.float32)


class OscillatorBank:
    """
    Banco de N osciladores armónicos (por defecto 12, cumple RF01 >= 8).
    """
    def __init__(self, num_oscillators: int = 12):
        self.num_oscillators = num_oscillators
        self.oscillators = [
            Oscillator(harmonic_number=k + 1, amplitude=(1.0 if k == 0 else 0.0), enabled=True)
            for k in range(num_oscillators)
        ]

    def reset_all_phases(self):
        for osc in self.oscillators:
            osc.reset_phase()

    def generate_signals(self, f0: float, fs: int, num_samples: int, anti_aliasing: bool = True) -> np.ndarray:
        """
        Devuelve la suma (superposición) de todos los osciladores activos.
        """
        total_signal = np.zeros(num_samples, dtype=np.float32)
        for osc in self.oscillators:
            total_signal += osc.generate(f0, fs, num_samples, anti_aliasing)
        return total_signal