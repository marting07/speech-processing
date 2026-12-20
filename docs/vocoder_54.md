# 5.4 | Vocoder LPC sin residual

El [codificador](../signal_lab/vocoder.py) sólo recibe muestras mono a
8 kHz. El decodificador sólo recibe bytes: no tiene acceso a las muestras,
al residual, a la palabra, a la frontera consonante-vocal ni al tono
sintético de referencia. Es un experimento por lotes, no un códec de
baja tasa ni un sistema de tiempo real.

## Uso

En **Mode > LPC Vocoder** elegir una vocal con ataque de fricación o
explosión y pulsar **Generate and encode**. También se puede abrir un WAV
PCM o tomar una copia de la grabación actual. La [vista](../signal_lab/vocoder_view.py)
convierte a 8 kHz con el interpolador sinc del laboratorio, sin modificar
la grabación, y procesa hasta los primeros dos segundos (mínimo 40 ms).

- Comparar **Original** y **Vocoder output** con la misma ganancia de
  escucha. Los dos gráficos comparten escala y eje temporal.
- **Synthetic excitation** reproduce la fuente antes del tracto vocal;
  **Before level control** permite escuchar el resultado del filtro antes
  de corregirlo. Ambas pistas auxiliares se atenúan por separado si
  fuera necesario. No comparar su volumen sin mirar las ganancias.
- El fondo arena señala bloques sordos y el gris silencio. La curva
  F0 muestra los Hz transmitidos. El panel de RMS compara los niveles
  reales sin atenuación, con suelo visual de −120 dBFS. Los controles
  de audio se probaron con un adaptador simulado, no por escucha humana.

## Reimplementación

1. Obtener las reflexiones del [LPC de 5.2](lpc_synthesis_52.md), de orden
   12 con preénfasis 0,97, Hamming de 240 muestras y salto de 80. Descartar
   el residual. Para cada bloque, incluido el último incompleto, calcular
   RMS de la entrada sin preénfasis. Llevar a cero los bloques por debajo
   o en el umbral máximo entre 1e-6 y el RMS máximo por 10^(-50/20).
2. Estimar F0 con [el seguimiento de 3.1](../signal_lab/robust_pitch.py):
   ventanas de 320 muestras, centradas en los bloques nominales de 80,
   ceros en los bordes, consenso de autocorrelación, AMDF, cepstrum y
   YIN+, validación de periodicidad y Kalman. Sin energía: silencio.
   Con energía pero sin estimación: sordo. En ambos casos enviar F0 cero.
   De otro modo enviar la estimación limitada a 80–500 Hz.
3. Empaquetar en memoria, little-endian. Cabecera de 8 bytes: ASCII
   `LPC1` y longitud en muestras como entero sin signo de 32 bits.
   Por salto, 14 números de 64 bits: 12 reflexiones, F0 y RMS. El perfil
   fija los demás parámetros. Un segundo ocupa 11.208 bytes, frente a
   16.000 bytes del PCM16 mono sin cabecera. No hay cuantización de los
   parámetros ni modelo de entropía. No se publican paquetes de voz.

   ```python
   from signal_lab.vocoder import encode, decode

   data = encode(samples_8khz)
   result = decode(data)
   # result.excitation, result.raw, result.output
   ```

4. Validar longitud, valores y estabilidad de cada reflexión. Interpolar
   F0 entre centros sonoros, sosteniendo los extremos. Integrar la frecuencia
   por trapecios, sin reiniciar fase entre tramas. Usar la diferencia del
   flujo [Rosenberg de 5.3](glottal_53.md). Aproximar su RMS por
   π√(15/16) F0/fs a partir de la integral del cuadrado de la derivada del
   flujo. Dividir por ese factor para compensar el cambio con F0.
5. Interpolar entre centros el indicador de sonoridad b y el RMS r. Usar
   e = r (√b pulso + √(1−b) ruido), con el generador gaussiano propio
   reiniciado en 540001 por clip. Si no hay bloques sonoros, usar sólo
   ruido por r. El fundido puede extenderse medio salto hacia un bloque
   silencioso. Alimentar el decodificador recursivo de 5.2 con e, las
   reflexiones y el desénfasis. La salida sin corrección se llama `raw`.
6. Calcular la ganancia por bloque r/max(RMS(raw), 1e-8), interpolarla
   entre centros y multiplicar por la salida sin corregir. No recortar
   las muestras para las métricas. Esta corrección de energía no equivale
   a un limitador de picos ni garantiza una amplitud máxima.

## Evaluación reproducible

[Protocolo previo](vocoder_protocol_54.md) · [Controles](vocoder_controls_54.sha256)
· [Evaluador](../scripts/benchmark_vocoder.py) · [Resultados por vocal](vocoder_54.csv)

Desde la raíz, con el entorno del proyecto y destinos nuevos:

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests -p 'test_vocoder.py'
.venv/bin/python scripts/benchmark_vocoder.py trained_models/vocoder54_synthetic
# Opcional, sólo con MSWC autorizado, FFmpeg y el panel sellado de 4.6.2:
.venv/bin/python scripts/benchmark_vocoder.py trained_models/vocoder54_full --include-dev
```

Los 820 paquetes se decodificaron dos veces sin diferencias. La referencia
con residual pasó las tolerancias de 5.2 y reprodujo los conteos históricos
de 5.3 por vocal. Dos ejecuciones locales completas generaron CSV idénticos.
Cada fila «all» se calcula sobre los clips del panel, no sobre sus medianas
por vocal. Sólo se publican agregados.

### Sonoridad y F0

En cada condición sintética hay 1.920 bloques de ataque no periódico y
5.760 bloques vocálicos. «Aciertos» incluye en el denominador las
abstenciones; se acepta un error de F0 de hasta el 5 % del valor de diseño.

| Entrada | Ataque marcado sonoro | Vocal marcada sonora | Aciertos de F0 codificada |
|---|---:|---:|---:|
| Limpia | 92/1.920 | 5.760/5.760 | 5.760/5.760 |
| 20 dB | 89/1.920 | 5.748/5.760 | 5.748/5.760 |
| 10 dB | 60/1.920 | 5.647/5.760 | 5.635/5.760 |

YIN sobre la salida, con ventanas de 40 ms cada 10 ms a partir de los
80 ms de ataque (5.040 por condición). La referencia 5.2 conserva la
forma de onda. Rosenberg 5.3 **recibió** el tono y la frontera reales;
5.4 no. Las diferencias no aíslan el efecto de una sola variable.

| Entrada | Residual 5.2 | Rosenberg 5.3 | Vocoder 5.4 |
|---|---:|---:|---:|
| Limpia | 100,00 % | 98,57 % | 4.885/5.040 (96,92 %) |
| 20 dB | 99,76 % | 99,11 % | 4.935/5.040 (97,92 %) |
| 10 dB | 93,85 % | 99,82 % | 4.906/5.040 (97,34 %) |

En desarrollo, 3.569 ventanas superaron el control de energía de 5.3;
YIN detectó tono en 2.515 de entrada y 2.724 de salida. La salida coincidió
a ±5 % en **2.133 de las 2.515** con tono de entrada (84,81 %). Es
concordancia entre estimaciones, no exactitud con etiquetas humanas.
No se compara directamente con el 91,34 % de 5.3: allí se imponían
150 Hz incluso en consonantes y el denominador era distinto.

### Nivel

Mediana entre clips de la media por clip del error absoluto de nivel
por bloque activo en dB, con suelo de 1e-8 para el RMS sintetizado.
Los dos últimos conteos corresponden a clips con pico absoluto superior
a 1 antes de la ganancia de escucha.

| Panel | Sin corregir | Corregido | Picos antes | Picos después |
|---|---:|---:|---:|---:|
| Limpio | 25,81 dB | 0,34 dB | 240/240 | 5/240 |
| 20 dB | 15,27 dB | 0,21 dB | 240/240 | 0/240 |
| 10 dB | 10,29 dB | 0,20 dB | 240/240 | 1/240 |
| Desarrollo | 24,23 dB | 0,62 dB | 96/100 | 2/100 |

Se cumplió el criterio de reducción en los cuatro paneles. El nivel inicial
es alto porque el RMS de la voz se usa para modular una fuente de potencia
aproximadamente unitaria **antes** de un filtro con ganancia propia. No es
el mismo diagnóstico que el cambio global de RMS de 5.3. Quedan ocho clips
por encima de la escala unitaria. Los resultados no demuestran naturalidad,
inteligibilidad, reducción de ruido ni mejora del reconocimiento.
