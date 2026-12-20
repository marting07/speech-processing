# IV.1 | Algoritmos compartidos entre la aplicación y el laboratorio

**Decisión:** compartir primero la señal de entrada y su procedencia, no las
matrices calculadas. Un segmento de las mismas muestras no implica la misma
ventana, escala ni rejilla temporal. No sustituir extractores ni regenerar
diccionarios, modelos o resultados como parte de esta etapa.

## Alcance y reproducción

Referencia: `cfd7db5` (etapa III). Desde la raíz con las dependencias del proyecto:

```bash
python3 -B -m scripts.audit_algorithm_overlap
python3 -B -m unittest discover -s tests -p 'test_algorithm_overlap.py' -v
```

El [inventario](../scripts/audit_algorithm_overlap.py) compara los cuerpos de
funciones y métodos Python, incluidos los anidados, sin firma, ubicación ni
docstring inicial. Conserva los nombres internos y las operaciones. En la
referencia: **32 archivos y 267 funciones** en `speech_processing/`, **89 y
505** en `signal_lab/`, **0 cuerpos idénticos entre paquetes**. Esto no
descarta fórmulas repetidas, fragmentos, nombres cambiados ni equivalencia
matemática. La revisión manual sigue las rutas de uso de abajo; no clasifica
individualmente cada función de investigación. No se cuentan los alias de la
raíz, los experimentos CNN, los scripts ni las pruebas como otras implementaciones.

## Inventario y decisiones

Rutas relativas a [speech_processing](../speech_processing/) y
[signal_lab](../signal_lab/). **Candidato** significa una operación común
que aún necesita pruebas de compatibilidad, no un permiso para reemplazarla.

| Familia | Aplicación | Laboratorio | Decisión |
|---|---|---|---|
| Entrada y reproducción | `app/window.py:open_wav`, `load_example`; `data/audio.py` | `sources.load_wav`, `formants.analysis_audio`, `controlled_speech.synthesize`; vistas vía `audio_io` | Ya se reutilizan lector PCM, conversión a 8 kHz, generador y adaptador de reproducción. No crear otro lector para IV.2. |
| Importación de corpus | `data/dataset.py:load_audio_for_app`: SciPy, FFmpeg para Opus, polifase y float32 | `formants.analysis_audio`: sinc con ventana, bordes renormalizados, float64 | Separar. Open WAV y MSWC pueden dar muestras distintas a 8 kHz. Registrar la ruta de entrada. |
| Preénfasis | `dsp/preprocessing.py:apply_pre_emphasis` | `lpc_synthesis._emphasize`; también en `formants.analyze_formants` y `pole_models.prepare` | Candidato: conservar la primera muestra y restar α por la anterior. Limitar a mono flotante y 0 ≤ α < 1. No reiniciar en cada trama salvo en el modo en vivo. |
| Ventanas | `dsp/features.py:compute_mfcc`, `_frame_signal`, `compute_spectrogram`, `compute_bark_band_energies`; `synthesis/lpc.py` | `transforms.window`, `lpc_synthesis.analyze` | Candidato: factorizar la fórmula repetida **por perfil**. V1 usa cos(πn/N); v2 usa cos(2πn/(N−1)). El caso N=1 difiere para Legacy v1. |
| FFT y DCT-II ortonormal | `dsp/features.py:compute_mfcc`: NumPy y SciPy | `transforms.fft`, `dct`: radix-2/Bluestein y extensión especular | Equivalencia numérica acotada. Mantener implementaciones independientes para contraste; no añadir SciPy a los algoritmos del laboratorio. |
| STFT | `compute_spectrogram`: magnitud unilateral, tramas completas, sin extensión | `transforms.stft/istft`: complejo bilateral, centrado con ceros; `analysis.analyze` escala la amplitud para mostrarla | Separar. No alinear gráficas por número de fila ni descartar fase para invertir. |
| Mel y MFCC | `compute_mel_filterbank`: vértices discretos por piso; `compute_mfcc` sustituye ceros | `transforms.mel_bank`: triángulos sobre frecuencias reales; `analysis.analyze` aplica piso a 1e-12, sin preénfasis global | Separar. Guardado e importación MFCC usan v2; el espectrograma adjunto sigue con ventana histórica. No inferir perfil solo de «Hamming». |
| Cepstrum y wavelets | `compute_cepstrogram`: cepstrum real truncado; `compute_wavelet_features`: logenergía Ricker por escala | `pitch._curves`: Hann, relleno y umbral espectral relativo para F0; `transforms.haar/inverse_haar` multirresolución | No son duplicados. Tampoco confundir cepstrum real con DCT de log-Mel. |
| LPC y autocorrelación | `compute_lpc_features` y `synthesize_lpc_speech` ya usan `_levinson_durbin`; repiten el corte de retardos de `np.correlate` | `formants.lpc`, `lpc_synthesis._estimate`, `lpc_estimators.levinson` | Candidato interno: corte de retardos. No intercambiar coeficientes: predictor frente a denominador mónico, carga diagonal, silencio, reflexiones y estabilidad distintos. |
| Síntesis | `synthesis/lpc.py`: filtros SciPy por trama y suma solapada | `lpc_synthesis.analyze/reconstruct`: historial continuo por salto; `glottal` y `vocoder` ya los reutilizan | Separar. La reconstrucción continua conserva la cola y el vocoder LPC1 transmite parámetros, no el residual. |
| Energía y Kalman | `tracking/kalman.py`: paso escalar común; lote con máximo global, vivo con máximo acumulado y preénfasis local | `robust_pitch.PitchKalman`: frecuencia y velocidad; `formants.smooth`: tres frecuencias y tres velocidades | Compartir tiempos, no estados, Q/R ni unidades. La estabilidad de innovaciones no es probabilidad. |
| Segmentación y reconocimiento | `dsp/segmentation.py`, `app/window.py:_select_segment_index`, `recognition/` | `robust_pitch.voiced` y `vocoder.encode` deciden sonoridad por trama | No sustituir límites de palabras por actividad periódica. No hay otro backend de reconocimiento de palabras en las vistas del laboratorio. |

**Riesgo al importar:** `app/window.py:save_segment` comprueba los perfiles
con `collect_feature_records` antes de añadir una entrada. En cambio,
`data/dataset.py:import_mswc_to_dictionary` genera MFCC v2 y guarda el lote
sin esa comprobación. Una importación sobre un diccionario v1 podría mezclar
perfiles que luego no se pueden comparar juntos. Usar un diccionario aparte
si difieren. La auditoría no ejecutó importaciones ni cambió el guardado.

## Evidencia sintética

Señal determinista de 1.003 muestras a 8 kHz: 0,5 cos(2π·217t) + 0,2 sen(2π·931t).
Tramas de 240 muestras, salto 80, α=0,97, 15 filtros de 80 a 4.000 Hz y LPC 12.
La tabla muestra máximos absolutos de diferencias elemento a elemento, no
porcentajes ni errores respecto a una verdad acústica.

| Contraste | Resultado aproximado |
|---|---:|
| Preénfasis y ventana histórica frente a sus homólogos, por separado | 0 y 0 |
| Ventana histórica frente a simétrica | 0,920 |
| FFT en bins positivos y DCT-II en 15 valores | 5,69e-15 y 1,21e-17 |
| MFCC v1 y v2 frente a las primitivas del laboratorio con el mismo perfil respectivo | 1,11e-14 y 2,78e-13 |
| Pesos Mel; MFCC v2 cambiando **solo** el banco | 0,221 y 0,254 |
| LPC frente a formantes y síntesis continua, primera trama, signo corregido | 4,93e-6 y 4,92e-4 |
| Remuestreo 16 → 8 kHz, misma secuencia reinterpretada a 16 kHz en float32 | 0,138 |
| Kalman con observaciones e inicialización idénticas; energía normalizada lote frente a vivo | 0 y 0,0765 |
| Tramas STFT, aplicación / laboratorio | 10 / 14 |
| Muestras LPC reconstruidas, aplicación / laboratorio | 960 / 1.003 |

La comparación MFCC alineada usa las tramas completas, el banco y la política
de ceros del reconocedor. **No** compara dos flujos predeterminados equivalentes.
Para Kalman se repite la medición en vivo con x₀=0, P₀=1, Q=1e-4 y R=1e-2.
Las [pruebas](../tests/test_algorithm_overlap.py) distinguen coincidencia
(<1e-9) y diferencias observables (>1e-8) solo en esta señal. Los conteos
temporales se verifican exactamente. No miden precisión, latencia o calidad perceptual.

## Entrega a IV.2

1. Definir una entrada de solo lectura con frecuencia nativa, frecuencia de
   trabajo, procedencia de la conversión, revisión y segmentos [inicio, fin)
   expresados en muestras de una rejilla explícita. Mantener el original
   cuando exista; no convertir dos veces ni perder la frecuencia del WAV.
2. Ofrecer una copia explícita al laboratorio, no un enlace mutable. Probar
   cancelación, WAV inválido, cambio de entrada, invalidación de resultados,
   varias frecuencias y retorno desde cada modo sin perder la sesión.
3. Antes de extraer una primitiva común, comprobar silencio, impulsos, señales
   cortas, bordes, precisión numérica, perfiles guardados y paridad con la
   [base modular](architecture.md). No modificar las referencias congeladas.
