import numpy as np


def compute_dft_manual(x: np.ndarray) -> np.ndarray:
    """
    Calcula la Transformada Discreta de Fourier (DFT) directamente
    a partir de su definición matemática (Ecuación 27 del proyecto).
    Se usa para validar la precisión frente a np.fft.fft.
    """
    x = np.asarray(x, dtype=np.float64)
    N = x.shape[0]
    n = np.arange(N)
    m = n.reshape((N, 1))
    # Matriz exponencial e^(-j * 2 * pi * m * n / N)
    W = np.exp(-2j * np.pi * m * n / N)
    return np.dot(W, x)


def get_window(window_type: str, N: int) -> np.ndarray:
    """
    Genera la ventana de análisis: 'rectangular' o 'hann' (Ecuaciones 24 y 25).
    """
    window_type = window_type.lower()
    if window_type == "hann":
        if N <= 1:
            return np.ones(N, dtype=np.float64)
        n = np.arange(N, dtype=np.float64)
        return 0.5 * (1.0 - np.cos(2.0 * np.pi * n / (N - 1)))
    return np.ones(N, dtype=np.float64)


def analyze_spectrum(signal: np.ndarray, fs: int, window_type: str = "hann", scale: str = "linear"):
    """
    Calcula el espectro unilateral (0 a fs/2) normalizado (Ecuaciones 28, 29 y 30).
    Devuelve: freqs, magnitudes, phases_rad, f0_detected
    """
    N = len(signal)
    if N == 0:
        return np.array([]), np.array([]), np.array([]), 0.0

    # 1. Aplicar ventana
    w = get_window(window_type, N)
    xw = signal.astype(np.float64) * w

    # 2. Calcular FFT unilateral para señal real
    X = np.fft.rfft(xw)
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)

    # 3. Normalización de magnitud (Ecuación 28)
    window_sum = np.sum(w)
    mag = np.abs(X) / window_sum

    # Multiplicar por 2 las componentes interiores (excluyendo DC y Nyquist si N es par)
    if N % 2 == 0:
        mag[1:-1] *= 2.0
    else:
        mag[1:] *= 2.0

    # 4. Espectro de fase (en radianes, limpiando ruido numérico en amplitudes casi cero)
    phases = np.angle(X)
    phases[mag < 1e-4] = 0.0

    # 5. Detección de frecuencia fundamental (pico máximo ignorando DC)
    if len(mag) > 1:
        peak_idx = np.argmax(mag[1:]) + 1
        f0_detected = float(freqs[peak_idx])
    else:
        f0_detected = 0.0

    # 6. Escala lineal o en decibeles (Ecuación 30)
    if scale.lower() == "db":
        eps = 1e-12
        mag_out = 20.0 * np.log10(np.maximum(mag, eps))
    else:
        mag_out = mag

    return freqs, mag_out, phases, f0_detected


def reconstruct_from_top_percent(signal: np.ndarray, keep_percent: float):
    """
    Para el Modo Reconstrucción y Experimento C:
    Calcula rfft, conserva solo el 'keep_percent' % de coeficientes de mayor magnitud
    y reconstruye mediante irfft. Devuelve la señal reconstruida, MSE y SER (dB).
    """
    x = signal.astype(np.float64)
    N = len(x)
    X = np.fft.rfft(x)
    num_bins = len(X)

    # Cantidad de coeficientes a conservar (al menos 1)
    k_keep = max(1, int(np.round(num_bins * (keep_percent / 100.0))))

    if k_keep >= num_bins:
        X_filtered = X.copy()
    else:
        magnitudes = np.abs(X)
        # Índices ordenados de mayor a menor magnitud
        top_indices = np.argsort(magnitudes)[::-1][:k_keep]
        X_filtered = np.zeros_like(X)
        X_filtered[top_indices] = X[top_indices]

    # Reconstrucción inversa (IDFT real)
    x_hat = np.fft.irfft(X_filtered, n=N)

    # Cálculo de Error Cuadrático Medio (MSE, Ecuación 35)
    mse = float(np.mean((x - x_hat) ** 2))

    # Cálculo de Relación Señal a Error (SER en dB, Ecuación 36)
    signal_power = np.sum(x ** 2)
    error_power = np.sum((x - x_hat) ** 2)
    if error_power <= 1e-18:
        ser_db = float("inf")
    else:
        ser_db = float(10.0 * np.log10(signal_power / error_power))

    return x_hat.astype(np.float32), mse, ser_db, k_keep, num_bins