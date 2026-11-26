import threading
import numpy as np
import sounddevice as sd
from synthesizer import FourierSynthesizer


class AudioEngine:
    """
    Motor de reproducción continua por bloques (B = 512) y búfer circular
    compartido (4096 muestras) para visualización y análisis espectral.
    """
    def __init__(self, synthesizer: FourierSynthesizer, block_size: int = 512, buffer_size: int = 8192):
        self.synth = synthesizer
        self.block_size = block_size
        self.buffer_size = buffer_size
        self.ring_buffer = np.zeros(buffer_size, dtype=np.float32)
        self.lock = threading.Lock()
        self.is_playing = False
        self.stream = None

    def _audio_callback(self, outdata, frames, time_info, status):
        """
        Función llamada automáticamente por sounddevice cada vez que necesita audio.
        No contiene gráficas ni FFT para evitar cortes en el sonido.
        """
        with self.lock:
            if self.is_playing:
                block = self.synth.synthesize_block(frames)
            else:
                block = np.zeros(frames, dtype=np.float32)

            # Actualizamos el búfer circular desplazando hacia la izquierda
            if frames < self.buffer_size:
                self.ring_buffer = np.roll(self.ring_buffer, -frames)
                self.ring_buffer[-frames:] = block
            else:
                self.ring_buffer[:] = block[-self.buffer_size:]

        outdata[:, 0] = block

    def start(self):
        if self.stream is None:
            self.stream = sd.OutputStream(
                samplerate=self.synth.fs,
                blocksize=self.block_size,
                channels=1,
                dtype="float32",
                callback=self._audio_callback
            )
            self.stream.start()
        self.is_playing = True

    def pause(self):
        self.is_playing = False

    def stop_stream(self):
        self.is_playing = False
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def get_latest_samples(self, num_samples: int) -> np.ndarray:
        """
        Devuelve las últimas 'num_samples' muestras generadas para osciloscopio y FFT.
        """
        num_samples = min(num_samples, self.buffer_size)
        with self.lock:
            return self.ring_buffer[-num_samples:].copy()