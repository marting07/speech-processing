# Etapa 4.2: LPC multiorden por formante

**Resultado:** en el panel sintético nuevo con ruido, Fusion acertó los tres
formantes en 11 904 de 20 736 tramas (57,41 %), frente a 11 136 de Hybrid
(53,70 %) y 11 449 del control de fusión restringido a un solo orden (55,21 %).
No sustituye a [los selectores previos](lpc_selectors.md). No es una medida de
reconocimiento de palabras ni una validación en hablantes.

## Uso

1. Iniciar la aplicación y elegir **Mode > Signal Laboratory > LPC multi-order 4.2**.
2. Sintetizar una vocal, por ejemplo de a hacia i, o importar un WAV. Para reproducir
   el encuadre del experimento usar 30 ms, salto 10 ms y aplicar el análisis.
3. Elegir **Independent**, **Consensus** o **Fusion**. Comparar con Hybrid, Feasible
   MDL, orden fijo 8 o Single order. Este último usa el algoritmo de Fusion pero
   exige el mismo orden en los tres polos.
4. Seleccionar F1, F2 o F3 para la gráfica superior. El mapa inferior siempre muestra
   los tres órdenes de la rama experimental por trama. Gris: no se emitió tripleta.
   Las tramas mixtas usan al menos dos órdenes distintos.
5. El ruido añadido en la interfaz solo afecta al análisis de la vista, no a la
   reproducción ni a la exportación. En WAV se muestra cobertura sin puntuar.
   Con señal sintética se dibuja el objetivo y se puntúan el formante seleccionado
   y la tripleta. La referencia se consulta después de estimar, no para elegir polos.

## Diseño

[Estimador](../signal_lab/multiorder.py) · [Vista](../signal_lab/multiorder_view.py) ·
[Pruebas](../tests/test_multiorder.py). La entrada de compare es audio, frecuencia de
muestreo, encuadre y métodos. No recibe referencia, etiqueta, trayectoria, F0 ni SNR.
Usa NumPy para aritmética y las implementaciones del proyecto de remuestreo,
preénfasis 0,97, Hamming, periodicidad, FFT, Burg y Durand-Kerner. A 8 kHz hay
240 muestras por trama y 228 residuos comunes al calcular MDL.

Se reúnen los candidatos de los órdenes 6, 8, 10 y 12, incluso si un orden no
ofrece tres polos. Cada candidato conserva frecuencia f, ancho b y orden p.
Se aplican los [filtros de 4.1](formants41.md): semiplano superior, radio menor
que uno, frecuencia 100 a 3750 Hz, ancho 10 a 600 Hz, respaldo espectral a
±180 Hz de al menos −45 dB del máximo. Se enumeran tripletas de índices distintos
con frecuencias crecientes separadas al menos 180 Hz. Esto evita elegir dos polos
muy próximos como formantes distintos, no garantiza identidad física. La separación
es más conservadora que los 100 Hz de 4.1. El control Single order comparte los
180 Hz para aislar el efecto de permitir mezclar órdenes.

- **Independent.** Cada formante puede elegir cualquier orden. Se suma por polo
  b/450 − 0,4 C + 0,4 D + distancia(f,banda)/100. C es la razón de potencia
  media en ±100 Hz respecto a ±500 Hz alrededor del propio candidato, limitada
  a [0,3]. D = clip((MDL_p − mínimo MDL)/20, 0, 2). Las bandas blandas son
  [150,1050], [500,2800] y [1700,3500] Hz, no objetivos del sintetizador.
  Se minimiza la suma de los tres costes bajo las restricciones geométricas.
- **Consensus.** Resta 0,6 por unidad de apoyo. Cada orden diferente aporta a
  lo sumo un voto: máximo de max(0, 1 − |f − f vecino|/150) entre sus candidatos.
  No se promedian las frecuencias: se conserva el polo elegido y su procedencia.
- **Fusion.** Al coste de consenso suma por polo min(|f − predicción|/150, 3).
  La predicción es posición más velocidad por salto, a partir del estado filtrado
  anterior, nunca de tramas futuras. La primera trama tras un hueco no tiene
  penalización temporal. Se optimiza la tripleta completa sin imponer igualdad de p.

Las tres ramas filtran las mediciones después de elegirlas. Solo Fusion y su
control Single order realimentan la predicción. Se implementaron tres bloques de
Kalman de posición y velocidad con el Q y R adaptativo de 4.1, propagados por
recurrencias escalares. Q = 4e9 ggᵀ con g = [h²/2,h], h en segundos.
R = clip((b/5)² + 0,25 I, 100, 14400) Hz², donde I se actualiza tras cada
medición con 0,8 I + 0,2 innovación². Reinicio ante hueco, salto mayor de 350 Hz
o pérdida de separación filtrada. No se rellenan huecos. Las estimaciones de
órdenes distintos no constituyen un único polinomio de síntesis.

## Evaluación reproducible

[Script](../scripts/benchmark_multiorder.py) · [Desarrollo](multiorder_dev.csv) ·
[Panel nuevo](multiorder_fresh.csv)

El desarrollo reutiliza el panel de desarrollo de LPC selectors. Se verificaron
tramas, detecciones, aciertos conjuntos y F3 de Hybrid, Feasible MDL y 8 contra
los resultados anteriores. Fusion obtuvo 59,39 % conjunto con ruido en desarrollo,
Hybrid 55,68 % y Single order 56,78 %. Antes de evaluar el nuevo panel se fijaron
las reglas y se registraron las huellas del estimador y del script; no se ajustaron
con los resultados. El panel nuevo no es el panel fresh de la etapa anterior.

El panel nuevo usa (715,1390,2620), (312,2180,3075), (476,943,2425),
(454,1880,2790), (363,882,2320), (568,1600,2910) Hz como señales sostenidas y en
transición circular al objetivo anterior. Anchos 76/114/154 Hz, F0 113, 159 y
217 Hz. Por cada una de las 36 señales base se evalúan una versión limpia y cuatro
realizaciones gaussianas en cada SNR (30, 20 y 10 dB). Semillas en fresh; cada
ruido se reutiliza entre niveles. 468 versiones de 500 ms, 48 tramas por versión,
22 464 tramas de voz sintética. Se añaden 672 tramas de control compartidas entre
paneles (silencio, seno, ruido blanco y coloreado). Las tramas se solapan y el
modelo de síntesis es compartido; los conteos no son ensayos independientes.

Desde la raíz, sin sobrescribir los resultados:

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
.venv/bin/python -B scripts/benchmark_multiorder.py dev | cmp - docs/multiorder_dev.csv
.venv/bin/python -B scripts/benchmark_multiorder.py fresh | cmp - docs/multiorder_fresh.csv
.venv/bin/python -B -m unittest discover -s tests -p test_multiorder.py
```

## Panel nuevo

Porcentajes sobre las 20 736 tramas con ruido. Una omisión cuenta como fallo.
El acierto exige error absoluto ≤100 Hz en el centro de la trama para el
formante indicado o para los tres simultáneamente (conjunto). Mixtas se divide
por todas las tramas, no solo las detectadas.

| Método | Conjunto | F1 | F2 | F3 | Cobertura | Mixtas |
|---|---:|---:|---:|---:|---:|---:|
| Independent | 53,90 | 99,69 | 86,98 | 55,82 | 99,81 | 54,26 |
| Consensus | 53,05 | 99,34 | 87,03 | 54,80 | 99,81 | 59,82 |
| Fusion | 57,41 | 99,70 | 89,72 | 59,13 | 99,81 | 65,63 |
| Hybrid | 53,70 | 99,50 | 87,79 | 55,68 | 99,76 | 0 |
| Feasible MDL | 53,44 | 99,15 | 86,27 | 55,57 | 99,76 | 0 |
| Fijo 8 | 49,93 | 74,01 | 64,11 | 52,62 | 75,26 | 0 |
| Single order | 55,21 | 99,65 | 88,87 | 57,47 | 99,76 | 0 |

Todas las ramas acertaron las 1728 tramas limpias y omitieron las 672 de
control. Frente a Hybrid, Fusion ganó 1724 tramas y perdió 956. En las
detecciones comunes la diferencia fue de 767 aciertos frente a los 768 netos
totales. Por versión con ruido ganó en 175, perdió en 105 y empató en 152.
Los 455 aciertos netos sobre Single order son una comparación más específica
del permiso para combinar órdenes, incluyendo los cambios de historia posterior.

| Acierto conjunto, 3456 tramas por fila | Hybrid | Single order | Fusion |
|---|---:|---:|---:|
| Sostenida, 30 dB | 79,49 | 81,45 | 81,28 |
| Sostenida, 20 dB | 68,43 | 69,65 | 68,58 |
| Sostenida, 10 dB | 16,84 | 21,15 | 25,29 |
| Transición, 30 dB | 95,02 | 94,73 | 94,01 |
| Transición, 20 dB | 49,22 | 48,64 | 55,93 |
| Transición, 10 dB | 13,22 | 15,65 | 19,36 |

Fusion no domina todas las condiciones. En transiciones a 20 dB el orden 8
todavía estima mejor F3 (59,52 % frente a 56,19 %), aunque su acierto conjunto
es menor (55,21 % frente a 55,93 %). A 10 dB el acierto absoluto sigue siendo
bajo. Consensus aislado no superó a Independent. La mezcla de órdenes también
cambia con frecuencia: 12 360 cambios de tupla sobre 20 236 pares consecutivos
detectados en Fusion. Esto no equivale a saltos de frecuencia. Mantener la vista
experimental y contrastar con voz humana antes de adoptar el método.

Las columnas fN_pX cuentan el origen por formante solo en tripletas completas.
pairs y switches exigen detección en ambas tramas; switches cuenta si cambia
cualquier componente. mixed_joint es el número de aciertos en tramas mixtas y
raw_joint los aciertos antes del filtro. gain/loss se refieren a las mismas
tramas de Hybrid; win_clips/loss_clips comparan aciertos por versión. common,
common_joint, common_base_joint y los errores absolutos medios en Hz comparan
solo detecciones comunes al método y Hybrid. Campos sin referencia: vacíos.
