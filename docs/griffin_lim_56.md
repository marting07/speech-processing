# 5.6 | Reconstrucción de fase con Griffin-Lim

**Pregunta:** si se descarta la fase, ¿hasta qué punto se puede reconstruir
una señal cuyo espectrograma tenga la magnitud original? Griffin-Lim ajusta
esa magnitud, no la forma de onda. Por ejemplo, x y −x tienen la misma
magnitud y el reconstructor no puede distinguirlas.

[Protocolo previo](griffin_lim_protocol_56.md) · [Motor](../signal_lab/griffin_lim.py)
· [Evaluador](../scripts/benchmark_griffin_lim.py) · [CSV por vocal](griffin_lim_56.csv)
· [Controles congelados](griffin_lim_controls_56.sha256)

## Probar el diálogo

Abrir **Synthesis → Griffin-Lim phase recovery...**. Empieza con /a/
sintética y GL32 sin acceder al micrófono. El selector izquierdo ofrece
las cinco vocales y, si existe una sesión, la grabación o sus segmentos.
Para un WAV, abrirlo primero en la pantalla principal. Se copia la señal
de trabajo a 8 kHz, mínimo 40 ms, primeros dos segundos de la selección.
Abrir el diálogo detiene el seguimiento en vivo.

1. Seleccionar GL0, GL1, GL4, GL8, GL16 y GL32. El punto naranja marca
   la elección en la curva de error de magnitud. Se calculan los 33 puntos
   una vez por fuente. Las ondas comparten escala y tiempo de sesión.
2. Cambiar a CEP1, cepstrum completo con fase o LPC 5.2 con residual.
   La línea discontinua indica el error de la referencia elegida; la curva
   sigue siendo la de Griffin-Lim. El error RMS compara muestras alineadas
   por posición, sin desplazar, cambiar de signo ni normalizar la salida.
3. Comparar **Play original** y **Play selection**. La ganancia es la misma
   para las diez pistas, con pico de reproducción ≤ 0,95 y sin amplificar.
   Las medidas se calculan antes de atenuar. **Stop**, cambiar de fuente
   o método y cerrar detienen la reproducción. No se guardan pistas.

## Algoritmo desde cero

Se usan la FFT, la IFFT, las ventanas y la suma solapada del
[laboratorio](../signal_lab/transforms.py), sin funciones externas de
recuperación de fase ni de análisis espectral. No se cambia el código de
[CEP1](cepstral_55.md). El algoritmo clásico no usa momento ni aceleración.

1. **Análisis A.** A 8 kHz, centrar ventanas de 240 muestras en m·80
   desde m = 0 hasta ceil((L−1)/80). Completar los bordes con ceros y
   usar w[n] = 0,54 − 0,46 cos(2πn/239). Calcular la FFT de cada trama.
   Guardar M = |A(x)| solo para k = 0…120. Son magnitudes lineales,
   no potencia, decibelios, bandas Mel ni coeficientes cepstrales.
2. **Inicialización.** El reconstructor recibe M y L, no x. Generar L
   muestras de ruido con el generador del proyecto y semilla 560001.
   Calcular Z = A(ruido). Reiniciar la semilla por señal; no usar datos
   de la vocal ni la estimación de CEP1 como fase inicial.
3. **Proyección de magnitud.** Calcular U = Z/|Z| donde |Z| > 0 y U = 1
   en el resto. Forzar valores reales en continua y Nyquist. Construir
   B = M·U y reflejar por conjugación k = 119…1 para completar 240 bins.
4. **Proyección temporal.** Invertir con IFFT, multiplicar por w, sumar
   solapamientos y dividir muestra a muestra por la suma de w². Recortar
   el relleno a las L muestras originales. Esta primera onda es GL0.
5. **Medición.** Calcular Z = A(onda) y medir
   E = || |Z| − M ||₂ / ||M||₂ sobre todas las tramas. Contar dos veces
   la energía de los bins interiores y una vez continua y Nyquist. Si ambos
   espectros son nulos, E = 0. Medir sobre B en vez de Z daría cero por
   construcción y ocultaría la inconsistencia entre tramas.
6. **Iteración.** Volver al paso 3 con la fase de Z, manteniendo M fija.
   Repetir 32 veces. Se conservan seis ondas para comparar; no se escoge
   retrospectivamente el paso que más se parece al original.

## Resultados

Panel 4.7: 240 señales por nivel, 48 por vocal. En **720/720** disminuyó
el error entre GL0 y GL32. Ninguno de los 23.040 pasos aumentó el error
más de 1e-10. Las tres referencias reprodujeron los conteos de 5.5.

| Entrada | Error mediano GL0 | GL4 | GL8 | GL16 | GL32 | CEP1 |
|---|---:|---:|---:|---:|---:|---:|
| Limpia | 44,83 % | 27,73 % | 23,45 % | 18,10 % | 14,17 % | 42,62 % |
| 20 dB | 44,67 % | 27,65 % | 23,39 % | 18,05 % | 13,93 % | 41,76 % |
| 10 dB | 43,84 % | 27,43 % | 23,15 % | 18,08 % | 13,78 % | 45,44 % |

| Entrada | RMS mediano GL0 → GL32 | F0 GL32 | F0 CEP1 | Pico > 1 GL32 / CEP1 |
|---|---:|---:|---:|---:|
| Limpia | 0,257 → 0,281 | 5.012/5.040 | 5.013/5.040 | 4 / 20 |
| 20 dB | 0,259 → 0,282 | 5.002/5.040 | 5.015/5.040 | 4 / 90 |
| 10 dB | 0,275 → 0,302 | 4.799/5.040 | 4.875/5.040 | 14 / 207 |

El error de magnitud bajó, pero el error temporal mediano **subió** en
los tres niveles. GL32 conservó la F0 de diseño dentro de ±5 % según YIN
en 14.813/15.120 ventanas (97,97 %), frente a 14.903 de CEP1 (98,56 %).
Se cuentan todas las ventanas vocálicas de 40/10 ms, incluidas las
abstenciones como fallos. Son ventanas solapadas, no hablantes independientes.

GL32 tuvo 22 señales con exceso de amplitud, frente a 317 de CEP1. Esto
no justifica sustituir CEP1: Griffin-Lim recibe 121 magnitudes por trama,
CEP1 solo 13 coeficientes, F0 y nivel. El objetivo con ruido es el espectro
**ruidoso**, no la señal limpia. No es una prueba de eliminación de ruido,
inteligibilidad, calidad perceptual ni reconocimiento de palabras.

En el CSV, `median_error` y `max_error` son fracciones, `rms` es la mediana
del error RMS por señal, `jump` el máximo salto del error en fronteras de
80 muestras, `over` el número de señales con pico absoluto mayor que uno
y `hits/windows` los aciertos y ventanas YIN. Las filas `all` ya incluyen
las cinco vocales. No se publican señales ni parámetros individuales.

## Reproducción

Desde la raíz, con el entorno activado. Usar directorios nuevos. Se
verifican los controles de 5.5 antes y después de cada ejecución.

```bash
set -e
export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m unittest discover -s tests -p 'test_griffin_lim*.py' -v
work=$(mktemp -d)
python -B -m scripts.benchmark_griffin_lim "$work/first" --workers 4
python -B -m scripts.benchmark_griffin_lim "$work/second" --workers 3
cmp "$work/first/griffin_lim_56.csv" "$work/second/griffin_lim_56.csv"
```

Los CSV fueron idénticos en la Mac con Python 3.13.3. No se exige identidad
binaria entre plataformas. Las [pruebas numéricas](../tests/test_griffin_lim.py)
incluyen DFT directa e inversión explícita de GL0 y GL1; las
[pruebas de interfaz](../tests/test_griffin_lim_dialog.py) simulan reproducción.
