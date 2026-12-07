# Programa sintetizador digital de señales

Proyecto final para la materia de Análisis de Señales. Es una aplicación de escritorio desarrollada en Python para generar y analizar señales de audio en tiempo real, así como probar su reconstrucción mediante transformadas de Fourier.

## Qué hace el programa

- Reproduce audio en tiempo real con la ayuda de la combinación de osciladores (armónicos), pudiendo modificar la frecuencia, amplitud y fase de cada uno.
- Permite cargar archivos de audio para analizarlos dentro de la aplicación.
- Incluye 4 formas de onda preestablecidas: senoidal, cuadrada, triangular y diente de sierra.
- Muestra en vivo la forma de onda con un osciloscopio y el espectro de frecuencias aplicando distintas ventanas (Rectangular y de Hann).
- Permite reconstruir la señal con diferentes porcentajes de coeficientes de la IDFT, calculando el error de reconstrucción (MSE y SER).

## Estructura del proyecto

- `main.py`: Interfaz gráfica hecha con PySide6 y pyqtgraph. Contiene los controles de los osciladores, el osciloscopio en vivo, el analizador de espectro y el módulo de reconstrucción.
- `oscillators.py`: Banco de osciladores sinusoidales con fase continua entre bloques para evitar cortes en el audio y protección anti-aliasing ($f < f_s / 2$).
- `synthesizer.py`: Combina los armónicos activos, aplica la ganancia general y genera las ondas preestablecidas.
- `audio_engine.py`: Gestiona la salida de audio continuo a 48 kHz mediante `sounddevice` y un búfer circular sincronizado.
- `spectral_analyzer.py`: Calcula la DFT y la FFT, aplica las ventanas de análisis, detecta la frecuencia fundamental y realiza la reconstrucción por IDFT con sus métricas de error.
- `run_experiments.py`: Script para ejecutar las pruebas experimentales (A, B y C) y guardar las gráficas y audios resultantes en `results/`.
- `requirements.txt`: Dependencias necesarias para ejecutar el proyecto.

## Requisitos e instalación (Windows)

Necesitas tener instalado **Python 3.10 o superior**.

1. Abre una terminal (PowerShell) dentro de la carpeta del proyecto.
2. Crea el entorno virtual:
   ```powershell
   python -m venv venv