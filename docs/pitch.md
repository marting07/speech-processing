# Comparación de frecuencia fundamental (F0)

En **Mode > Signal Laboratory > Pitch comparison**, elegir **Chirp**, 8.000 Hz,
1 s, 110 y 360 Hz, ruido a 5 dB y semilla 13. Pulsar **Generate**. Comparar con
**Harmonics** a 203 Hz. Para cambiar duración de trama, salto o inicio de la vista,
usar **Apply analysis**. El gráfico muestra la mediana y el número de tramas con
estimación para cada método, no una confianza. Cada hueco es una abstención.
La línea discontinua es la referencia del generador, nunca una entrada del detector.
Un WAV, dos tonos, impulso, escalón, silencio o ruido no reciben esa referencia.
Una frecuencia fuera del rango puede producir subarmónicos dentro de él.

[Motor](../signal_lab/pitch.py) · [Vista](../signal_lab/pitch_view.py) ·
[Benchmark](../scripts/benchmark_pitch.py) · [CSV](pitch_results.csv) ·
[Pruebas](../tests/test_pitch.py)

## Implementación

Sin bibliotecas de estimación de pitch. Se usa aritmética de NumPy y la FFT propia.
No hay entrenamiento ni corrección de octavas, seguimiento entre tramas, Kalman o
votación entre métodos. No se llama al reconocedor. Se sustrae la media de cada trama
completa; para RMS ≤ 1e−6 se abstienen todos. La vista no usa relleno temporal.
Con N muestras, el instante de referencia es (inicio + (N−1)/2)/Fs. El intervalo
predeterminado es [max(80, 2 Fs/N), 500] Hz: por ejemplo, con 20 ms a 8 kHz
sube a 100 Hz el límite inferior. La ventana del espectrograma general no cambia
las condiciones de los detectores; el cepstrum emplea su propia Hann.

Explorar retardos enteros de floor(Fs/Fmax) a ceil(Fs/Fmin), incluir una muestra
vecina en cada extremo para interpolar y buscar extremos locales. En cada método:

1. **Autocorrelación normalizada.** Calcular R[k] lineal con IFFT de |FFT(x)|²,
   con relleno a potencia de dos ≥ 2N−1 para no envolver la señal. Dividir por la
   raíz del producto de las energías de los dos tramos solapados. Elegir el primer
   máximo local ≥ 0,50 a no más de 0,06 del máximo local más alto.
2. **AMDF.** Definir L = ceil(Fs/Fmin)+1. Para cada retardo k, promediar
   |x[j]−x[j+k]| sobre j=0..N−L−1. Dividir por la media de las diferencias
   de los retardos 1..L. Primer mínimo local ≤ 0,65 a no más de 0,08 del mejor.
3. **Cepstrum real regularizado.** Usar M = |FFT(x · Hann)| y piso
   B = max(0,15 max(M), 2,5 mediana(M)), protegiendo contra cero. Calcular
   IFFT(log(max(M/B, 1))) y normalizar por su valor en quefrencia cero. Exigir
   pico espectral ≥ 4,5 veces la mediana. Primer máximo local ≥ 0,15 a no más
   de 0,03 del mayor. Es una variante con piso, no el cepstrograma histórico.
4. **YIN por trama.** Con el mismo soporte fijo de AMDF, sumar las diferencias
   al cuadrado d[k]. Normalizar con d'[0]=1 y d'[k]=k d[k]/sum(d[1:k+1]).
   Primer mínimo local ≤ 0,15. Si no existe, usar el menor mínimo local solo
   si es ≤ 0,50. Este rechazo es una decisión de esta implementación.

Para el extremo en k, con muestras vecinas a,b,c, estimar el período con
k + (a−c)/(2(a−2b+c)). Admitir hasta media muestra de tolerancia en los bordes y
limitar Fs/período al intervalo declarado. Sin candidato se devuelve NaN, no cero.
No interpretar el resultado como diagnóstico de sonoridad en voz humana.

## Repetición del experimento

Desde la raíz, sin leer WAV ni corpus:

```sh
.venv/bin/python scripts/benchmark_pitch.py | cmp - docs/pitch_results.csv
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests
```

El CSV de referencia contiene resultados por señal y filas ALL por nivel y método.
No sumar las filas ALL con sus componentes. El programa escribe en stdout. Se reprodujo
por bytes en el entorno local; el redondeo o la plataforma pueden afectar los últimos
decimales. Parámetros fijados después de inspecciones preliminares de tonos y ruido,
antes de generar la tabla. No es una validación independiente de habla real.

- 8 kHz, señales de 0,5 s, tramas de 30 ms y salto de 10 ms: 48 tramas por ejemplo.
- 15 señales: seno y seis armónicos con amplitud 1/k a 90, 127, 203, 293 y 417 Hz;
  armónicos 2 a 6 sin fundamental a 127 y 203 Hz; barridos de 110 a 320 Hz y
  viceversa; vibrato centrado en 200 Hz, excursión de 15 Hz a 5 ciclos por segundo.
  F0 dinámica = derivada de la fase en ciclos evaluada en el centro de la trama.
- Cada señal limpia se cuenta una vez. Siete SNR con cinco realizaciones gaussianas
  por señal y nivel. Semillas 1009, 2027, 3037, 4051 y 5059 más 10000 por índice
  de señal desde cero. Mismo ruido escalado por nivel; misma mezcla para todos los
  métodos. Se verifica el SNR global antes de aplicar una ganancia común. Los controles
  sin F0 son silencio, ruido blanco y ruido filtrado por [1, −0,97], sin SNR ficticio.
- Acierto principal: |F0 estimada/F0 real − 1| ≤ 0,05 sobre **todas** las tramas
  con F0 real, incluidas las omitidas en el denominador. Cobertura: fracción con
  estimación. MAE (Hz), MAPE (%) y octavas solo sobre detecciones con F0 real.
  Error de octava: distancia absoluta en cents a 1200 de hasta 100, en ambos sentidos.
  Sin detecciones, los errores condicionales se dejan vacíos. Falsos positivos:
  estimaciones sobre el total de tramas sin F0. Las tramas solapadas no son independientes.

## Resultados

Aciertos dentro de ±5 % de F0, en porcentaje. 720 tramas limpias y 3.600 por nivel
de ruido, 25.920 tramas periódicas más 528 de control por método.

| SNR | Autocorrelación | AMDF | Cepstrum | YIN |
|---|---:|---:|---:|---:|
| Limpio | 100,00 | 100,00 | 93,33 | 100,00 |
| 30 dB | 100,00 | 100,00 | 93,33 | 100,00 |
| 20 dB | 100,00 | 100,00 | 92,86 | 100,00 |
| 15 dB | 100,00 | 100,00 | 92,17 | 100,00 |
| 10 dB | 99,67 | 99,67 | 91,33 | 99,28 |
| 5 dB | 95,61 | 92,83 | 89,97 | 63,64 |
| 0 dB | 56,92 | 21,94 | 88,28 | 46,17 |
| −5 dB | 0,00 | 0,00 | 52,58 | 0,08 |

| A 5 dB | Cobertura (%) | MAE (Hz) | MAPE (%) | Octavas |
|---|---:|---:|---:|---:|
| Autocorrelación | 100,00 | 3,52 | 1,62 | 33/3600 |
| AMDF | 100,00 | 3,93 | 1,91 | 24/3600 |
| Cepstrum | 99,72 | 2,63 | 2,08 | 0/3590 |
| YIN | 100,00 | 65,44 | 21,81 | 783/3600 |

En limpio, las 48 tramas fuera de tolerancia del cepstrum fueron el seno de 90 Hz.
Con ruido alto el cepstrum preservó más estimaciones correctas, pero produjo 78/240
falsas alarmas en el ruido filtrado (32,5 %), 0/240 con ruido blanco y 0/48 con
silencio. Los otros tres métodos tuvieron 0/528 falsas alarmas. A −5 dB AMDF no
devolvió ninguna F0 y autocorrelación solo una. El 0 % de acierto no significa que
todas las frecuencias estimadas estuvieran mal: casi siempre se abstuvieron.

A 5 dB YIN devolvió 125 errores de octava entre las 240 tramas del seno de 203 Hz.
Su búsqueda del mínimo global cuando no se cruza el umbral puede elegir un múltiplo
del período. Para comprobar esa explicación habría que registrar el mínimo elegido y
hacer una comparación separada en nuevas señales. No se retocaron las reglas con
estos resultados ni se seleccionó un método para producción.
