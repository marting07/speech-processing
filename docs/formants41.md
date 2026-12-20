# Formantes 4.1: robustez frente al ruido

**Experimento separado, no reemplazo de [Formants](formants.md).** F1, F2 y F3 son
frecuencias estimadas en Hz. No medimos reconocimiento de palabras. Los resultados
proceden del sintetizador del proyecto, no de hablantes ni de reservas anteriores.

## Recorrido

1. Abrir **Mode > Signal Laboratory > Formants 4.1**. Elegir **Start: a**, **Glide to: i**
   y pulsar **Synthesize vowel**. También se puede importar un WAV; entonces no hay
   trayectoria de referencia ni porcentaje de aciertos.
2. Dejar Burg, MDL, Temporal, Adaptive. Cambiar **SNR (dB)** de Off a 30, 20 o 10.
   Solo para analizar la vista se suma ruido gaussiano de semilla 3079, centrado y
   escalado por energía global al SNR elegido antes del remuestreo. No altera la
   reproducción ni la exportación. Off no quita el ruido que ya tenga el WAV.
3. En **Tracks** observar el objetivo discontinuo, la etapa 4 gris (siempre orden 8)
   y la estimación en color. Ambas ramas reciben exactamente las mismas muestras.
   Los huecos indican ausencia de tripleta, no frecuencia cero.
4. **Order + R** muestra el orden elegido en tramas periódicas y la raíz de cada
   varianza de observación en Hz, no una probabilidad. **Bandwidths** muestra los
   anchos de los polos elegidos antes de Kalman. Cambiar un factor por vez. Para
   reproducir el control usar Levinson, 8, Width, Fixed.
5. La ventana es Hamming. Para reproducir las medidas usar 30 ms y salto de 10 ms.
   Tras cambiar tiempos o inicio pulsar **Apply analysis**. El seguimiento arranca
   de nuevo al principio de cada vista (máximo 2 s).

## Implementación

[Predictores](../signal_lab/pole_models.py) y [seguimiento](../signal_lab/robust_formants.py)
usan operaciones aritméticas de NumPy, no estimadores LPC, solucionadores de raíces
ni filtros de bibliotecas. Se reutilizan el remuestreo, autocorrelación, FFT,
Durand-Kerner y control de Kalman propios. El estimador no recibe F0, SNR, vocal o
formantes verdaderos. El objetivo solo interviene al dibujar y puntuar.

1. Remuestrear a 8 kHz y usar tramas completas. En la señal sin preénfasis y sin
   media exigir desviación > 1e-5 y autocorrelación normalizada máxima >= 0,35 para
   retardos de 16 a min(100, N/2). Preénfasis continuo x[n] - 0,97 x[n-1], quitar
   la media de cada trama y aplicar Hamming.
2. **Levinson-Durbin** usa autocorrelaciones y multiplica r[0] por 1 + 1e-8.
   **Burg** inicia errores f = b = trama y A = [1]. En cada paso alinear u = f[1:]
   y v = b[:-1]. Con E = u² + v² calcular k = -2 sum(w u v)/sum(w E), limitado a
   ±0,999999. Actualizar A = [A,0] + k [0,reverse(A)] y simultáneamente
   f = u + k v, b = v + k u. Burg usa w = 1. **Weighted** es Burg ponderado:
   w = 0,75 + 0,25/(1 + E/(2 media(E))). Reduce de forma acotada la influencia de
   errores impulsivos; no identifica los instantes de cierre glotal.
3. Guardar p = 6, 8, 10, 12. Comparar siempre los mismos n = N - 12 residuos
   e[t] = x[t] + sum(a[j] x[t-j]) a partir de t = 12. Pérdida L = n ln(max(media(e²),1e-30)).
   Elegir el mínimo de **AIC** = L + 2p o **MDL** = L + p ln(n), menor orden en empate.
   Son criterios predictivos aproximados, no una medida de error de formantes.
4. Para cada raíz estable de parte imaginaria positiva: F = 8000 arg(z)/(2 pi),
   B = -8000 ln(|z|)/pi. Exigir F entre 100 y 3750 Hz, B entre 10 y 600 Hz, respaldo
   espectral a ±180 Hz de al menos -45 dB del máximo y separación mínima de 100 Hz.
   **Width** elige los tres polos más estrechos antes de comprobar respaldo y separación,
   como en la etapa 4. **Bands** comprueba respaldo primero y enumera tripletas ordenadas.
   Minimiza sum(B/300 + distancia(F,banda)/150) con bandas blandas
   [150,1050], [500,2800], [1700,3500] Hz. **Temporal** añade por polo
   min(|F - F anterior|/150, 3) respecto de la última medición consecutiva. Es una
   asociación causal local; perder una tripleta reinicia la memoria.
5. Kalman de frecuencia y velocidad por formante, paso h en segundos, Q = 4e9 ggᵀ
   por par, g = [h²/2,h]. **Fixed** usa R = 400 Hz². **Adaptive** usa por componente
   R = clip((B/5)² + 0,25 I, 100, 14400) Hz². I inicia en cero y solo después de
   actualizar se calcula I siguiente = 0,8 I + 0,2 innovación². Actualización de
   covarianza de Joseph. Sin interpolación: reiniciar ante hueco, innovación máxima
   > 350 Hz o cruce de estados filtrados. R es una heurística, no incertidumbre calibrada.

## Reproducción

Desde la raíz, sin descargar datos. Los comandos comparan en memoria sin sobrescribir resultados:

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
.venv/bin/python -B -m unittest discover -s tests -p test_robust_formants.py
.venv/bin/python -B scripts/benchmark_formants.py | cmp - docs/formant_results.csv
.venv/bin/python -B scripts/benchmark_robust_formants.py dev | cmp - docs/formants41_dev.csv
.venv/bin/python -B scripts/benchmark_robust_formants.py fresh | cmp - docs/formants41_fresh.csv
```

[Protocolo ejecutable](../scripts/benchmark_robust_formants.py): por cada predictor
se prueban seis órdenes/reglas con Width + Fixed y, para 8, AIC y MDL, tres pasos
adicionales: Bands + Fixed, Temporal + Fixed y Temporal + Adaptive. Total: 45
configuraciones, no un factorial completo. El control se contrasta con el original
en cada señal (tolerancia absoluta 1e-5 Hz y mismas ausencias).

**Acierto**: las tres frecuencias filtradas dentro de ±100 Hz simultáneamente en el
centro de la trama, sobre todas las tramas, incluidas omisiones. En los CSV,
detected cuenta tripletas completas, gains y losses cuentan cambios de acierto frente
al control en las mismas tramas. f1 a f3 y bw1 a bw3 son errores absolutos medios
en Hz solo sobre detecciones. change mide el error absoluto medio del incremento
por formante entre pares consecutivos válidos (Hz/salto). p6 a p12 cuentan elecciones
antes de validar polos. No comparar errores condicionados sin comprobar cobertura.

## Resultados

[Desarrollo](formants41_dev.csv): cinco vocales de 520 ms a F0 de 105, 145 y 215 Hz,
tres semillas por nivel de ruido, 20 transiciones limpias y seis controles. Se
reutilizó el panel de desarrollo de la etapa 4 sin puntuar su grupo extra.

| Vocal sostenida | Limpia | 30 dB | 20 dB | 10 dB |
|---|---:|---:|---:|---:|
| Etapa 4, orden 8 | 100 % | 75,69 % | 38,76 % | 13,91 % |
| Burg, MDL, Temporal, Adaptive | 100 % | 78,00 % | 56,93 % | 13,69 % |
| Burg, AIC, Temporal, Adaptive | 94,13 % | 74,40 % | 62,00 % | 20,22 % |
| Weighted, MDL, Temporal, Adaptive | 100 % | 77,33 % | 56,84 % | 13,56 % |

Se eligió **Burg + MDL + Temporal + Adaptive** antes de ejecutar el panel nuevo
para conservar el resultado limpio y mejorar a 30 y 20 dB en desarrollo. No es
ganador universal. Ambas ramas principales acertaron 1000/1000 tramas de transición
limpias y detectaron 0/300 tripletas en controles.

[Panel nuevo](formants41_fresh.csv): cuatro objetivos distintos, sostenidos y en
transición circular, anchos 79/112/158 Hz, F0 de 112, 169 y 223 Hz, 460 ms,
dos semillas por nivel de ruido y nueve controles de ruido blanco o coloreado.
No se reajustó la configuración con estos resultados.

| Señal | SNR | Tramas | Etapa 4 | 4.1 elegida | Gana / pierde |
|---|---:|---:|---:|---:|---:|
| Sostenida | Limpia | 528 | 100 % | 100 % | 0 / 0 |
| Sostenida | 30 | 1056 | 81,44 % | 80,59 % | 34 / 43 |
| Sostenida | 20 | 1056 | 55,87 % | 57,10 % | 79 / 66 |
| Sostenida | 10 | 1056 | 12,50 % | 19,89 % | 144 / 66 |
| Transición | Limpia | 528 | 100 % | 100 % | 0 / 0 |
| Transición | 30 | 1056 | 88,35 % | 90,91 % | 42 / 15 |
| Transición | 20 | 1056 | 52,37 % | 50,76 % | 58 / 75 |
| Transición | 10 | 1056 | 12,22 % | 13,07 % | 83 / 74 |

Ambos detectaron una tripleta espuria en 396 tramas de control. En transiciones
a 20 dB aumentó la cobertura (881 a 939), pero bajaron los aciertos (553 a 536).
F3 siguió siendo difícil: error medio de 211 Hz entre detecciones de 4.1.
Exploratoriamente, con Burg, Temporal y Adaptive, fijar p = 8 dio 58,14 % frente
a 50,76 % con MDL en esa condición. Esto sugiere contrastar la selección de orden
con nuevos estímulos; no se cambió el método tras observarlo.

Las tramas se solapan y se reutiliza cada realización de ruido entre niveles de SNR.
Estos conteos son descriptivos, no ensayos independientes. El panel nuevo comparte
el modelo de producción y no demuestra generalización a voces reales.
