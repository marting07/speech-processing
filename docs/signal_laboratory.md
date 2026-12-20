# Laboratorio de señales: adquisición y auditoría matemática

Ejecutar desde la raíz del proyecto:

```sh
.venv/bin/python speech_recognition_app.py
```

Abrir **Mode > Signal Laboratory**. Es un modo de análisis aislado: no requiere micrófono,
no reemplaza la grabación del reconocedor y no escribe en diccionarios, modelos o índices.
Cambiar de página conserva la unidad de trabajo y detiene la reproducción iniciada en el
laboratorio. Los únicos archivos de audio escritos son exportaciones solicitadas por el usuario.

Para comparar autocorrelación, AMDF, cepstrum e YIN, elegir **Pitch comparison**.
Ver [experimento de F0: implementación y resultados](pitch.md).
Para el seguimiento con YIN+, fusión, sonoridad y Kalman, ver
[Pitch tracking: etapa 3.1](pitch_tracking.md).
Para sintetizar vocales y examinar F1, F2, F3 y sus anchos de banda, ver
[Formants: etapa 4](formants.md).
Para comparar LPC, orden adaptativo y seguimiento bajo ruido, ver
[Formants 4.1: robustez y límites](formants41.md).

## Primer recorrido

1. Elegir **Sine**, 8.000 Hz, 1 s, 500 Hz, fase 90°, pico 0,50 y pulsar **Generate**.
   En **Analysis** escoger Rectangular, 30 ms y salto 10 ms. Pulsar **Apply analysis**.
   En **Spectrum + correlation**, el tono ocupa el bin 15 de 240; el pico es
   20 log10(0,5) = −6,0206 dBFS. Volver a Hamming para observar el cambio de lóbulo.
2. Probar **Chirp** de 150 a 3.200 Hz, activar **Add noise**, 15 dB y semilla 13.
   **Waveform + STFT** comparte el tiempo en segundos. La franja indica la trama que se
   usa en las comparaciones locales. El espectrograma muestra niveles de −100 a 0 dBFS.
3. **Mel + DCT** presenta energías de 15 filtros en decibelios y coeficientes
   ortonormales del logaritmo natural de las energías. No mezclar con MFCC de diccionario.
4. **Window comparison** superpone las ventanas histórica, simétrica y seleccionada.
   Abajo se grafica w[n] − w[N−1−n]. **Numerical audit** da errores máximos absolutos;
   no son métricas de acierto de reconocimiento.
5. Para probar audio local autorizado, **Import WAV...**. Se analiza una vista de hasta
   dos segundos. Mover **Start (s)** y aplicar; cada vista tiene sus propios bordes.
   **Play view** reproduce esa vista, **Export new WAV...** escribe la señal completa
   como PCM16 mono, sin sobrescribir. Los controles de generación no alteran un WAV
   importado hasta pulsar **Generate**, que crea otra señal en el laboratorio.

## Señales y WAV

[Fuentes](../signal_lab/sources.py): seno, dos tonos, barrido lineal, hasta seis armónicos
con amplitud relativa 1/k bajo Nyquist, cuadrada, triangular, diente de sierra, ruido blanco,
impulso, escalón y silencio. El impulso y escalón comienzan en la muestra central. Las ondas
discontinuas se muestrean directamente; pueden presentar aliasing. Las frecuencias de entrada
deben estar estrictamente entre cero y Nyquist. El barrido usa fase en ciclos
f0 t + (f1−f0)t²/(2 t_final) + fase/360.

El generador uniforme Park-Miller usa multiplicador 16807, módulo 2147483647 y semilla
positiva. Box-Muller produce pares gaussianos. Para ruido aditivo se resta su media y
se multiplica por sqrt(sum(x²)/sum(r²)) · 10^(−SNR/20). La mezcla completa se escala una
sola vez al pico **muestreado** solicitado: conserva SNR, no la amplitud original del tono.
El SNR es global antes de cuantizar. La exportación redondea con saturación a PCM16.

El lector interpreta RIFF/WAVE little-endian PCM entero (formato 1), mono o estéreo,
8 bits sin signo y 16/24/32 bits con signo. Omite bloques auxiliares, respeta su alineación,
valida longitudes y conserva de 8 a 48 kHz sin remuestreo. Máximo 30 s y 12 MB.
Estéreo: media de canales después de escalar; señales en contrafase pueden cancelarse.
No acepta formatos comprimidos, flotantes o WAVE_FORMAT_EXTENSIBLE. No recorta silencios,
normaliza ni aplica preénfasis a las vistas. No usar grabaciones reservadas para pruebas.

## Matemática reproducible

El [motor](../signal_lab/transforms.py) usa vectores, operaciones elementales y productos
de NumPy. No usa rutinas de FFT, ventanas, filtros, convolución, wavelets ni generación
aleatoria de librerías. PyQt6 y Matplotlib presentan los resultados. Las referencias de
SciPy y NumPy se usan fuera del motor en pruebas; la auditoría invoca también el DSP anterior.

- DFT: X[k] = sum_n x[n] exp(−2πi kn/N); inversa con signo opuesto y factor 1/N.
  La FFT implementa reordenamiento por bits y mariposas radix 2. Para otros N se
  descompone 2nk = n²+k²−(n−k)² (Bluestein) y se calcula una convolución de longitud
  interna potencia de dos ≥ 2N−1. La cuadrícula final conserva N, incluso para N=240.
- STFT: tramas centradas en múltiplos del salto, ceros fuera de la vista, última trama
  hasta cubrir el final. La inversa multiplica otra vez por la ventana, solapa, suma y
  divide punto a punto por la suma de cuadrados de ventanas. Rechaza huecos. Para mostrar
  amplitud se divide por la suma de ventana y se duplican los bins positivos salvo Nyquist
  cuando existe. No se duplica DC. Parseval verifica sum |x|² = sum |X|²/N.
- Ventanas simétricas: Hamming, Hann, Blackman y Kaiser (beta 8,6, serie de I0).
  También rectangular y la ventana asimétrica histórica como control.
- Banco Mel triangular de 80 Hz a Nyquist, evaluado en frecuencias reales de cada bin
  sobre |X|²/N. DCT-II ortonormal del logaritmo con suelo 1e−12, mediante extensión
  par y corrección de fase; IDCT con simetría conjugada. El denominador es sqrt(N)
  para el término constante y sqrt(N/2) para el resto.
- Convolución lineal directa y por FFT con al menos N+M−1 puntos, correlación con
  inversión y conjugación del segundo vector, filtro FIR/IIR por recurrencia directa.
  La comprobación de convolución usa el núcleo [1, −0,97] sin alterar la vista.
- Haar: pares (a+b)/sqrt(2) y (a−b)/sqrt(2), tres niveles en la auditoría. Una muestra
  impar pasa sin cambio a la rama baja. Es una descomposición invertible; no sustituye
  las energías Ricker almacenadas en el proyecto.
- [Mediciones](../signal_lab/analysis.py): la DFT directa, Haar, Parseval y correlación
  usan la trama centrada en el salto inmediatamente anterior o igual al punto medio.
  La inversión STFT y la DCT se comprueban en toda la vista.

## Auditoría de compatibilidad

```sh
.venv/bin/python scripts/audit_signal_lab.py
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests
```

El [script](../scripts/audit_signal_lab.py) no recibe archivos. Genera un barrido de 8.296
muestras, de 150 a 3.200 Hz, a 8 kHz con SNR 15 dB y semilla 13. Reconstruye por separado
el preénfasis 0,97, las 101 tramas completas, los filtros Mel con bordes discretizados
históricos y el escalado del espectrograma. Compara con [speech_dsp.py](../speech_dsp.py).
La segunda prueba cubre 6 ventanas por 4 frecuencias (8, 16, 44,1 y 48 kHz), dos tonos,
103 ms y 20 dB. Falla si el error absoluto supera 1e−8 en compatibilidad o 1e−9 en el
laboratorio. Valores locales de referencia, no garantías para cualquier entrada:

| Contraste | Error máximo absoluto |
|---|---:|
| Espectrograma histórico | 1,11e−16 |
| Bark | 2,27e−12 |
| Cepstrum real | 2,65e−15 |
| Energías Ricker 6 a 24 | 1,51e−14 |
| MFCC v1 / v2 frente a su respectiva fórmula | 3,55e−14 / 6,22e−14 |
| Coeficientes LPC, orden 12 | 3,91e−13 |
| Síntesis LPC independiente frente a histórica | 1,89e−15 |
| FFT frente a DFT, 24 casos | 1,36e−13 |
| STFT e inversa, 24 casos | 5,55e−16 |
| DCT e inversa, 24 casos | 7,11e−15 |
| Haar e inversa, 24 casos | 4,44e−16 |

**Hallazgos.** La ventana v1, 0,54 − 0,46 cos(πn/N), va de 0,08 a 0,99996059
para N=240. La Hamming v2 usa 2πn/(N−1) y termina en 0,08. El cambio aislado entre
ambas versiones de MFCC produjo una diferencia RMS de 1,22939 en el barrido. No son
intercambiables. El espectrograma, Bark, cepstrum, LPC y Ricker históricos mantienen v1.
El espectrograma histórico divide por la suma de ventana sin duplicar los bins interiores.
La síntesis LPC histórica reconstruye el prefijo cubierto (error 6,88e−11), pero omite las
últimas 56 muestras (7 ms) en este ejemplo. No es un fallo de la inversión de LPC:
el encuadre solo usa tramas completas. El laboratorio conserva los extremos mediante
relleno y recorte. No se modificaron los perfiles antiguos ni se midió reconocimiento.
