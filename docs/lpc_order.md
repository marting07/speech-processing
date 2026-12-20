# Estabilidad del orden LPC y errores de F3 bajo ruido

**Conclusión.** En transiciones sintéticas a 20 dB se repitió la ventaja de p=8
frente a MDL. La diferencia de F3 se concentró en tramas donde MDL eligió 10 y
persistió dentro de rachas largas. En vocales sostenidas a 20 dB se invirtió el
resultado en el panel nuevo. No se recomienda reemplazar globalmente MDL ni se
modificó el laboratorio.

## Diseño

[Script](../scripts/audit_lpc_order.py) y [pruebas](../tests/test_lpc_order.py).
Ambas ramas usan **Burg, Temporal y Adaptive** de [4.1](formants41.md), no el
Levinson con R fija de la etapa 4. Solo cambia la regla de orden: 8 fijo o mínimo
MDL entre 6, 8, 10 y 12. Misma señal, tramas de 30 ms a 8 kHz, salto de 10 ms,
preénfasis 0,97, Hamming y banco de raíces compartido. Las historias de asociación y
Kalman son independientes y se reinician por señal. La referencia no se entrega
a los estimadores. Si MDL vuelve a 8, las historias aún pueden diferir.

- [Reproducción](lpc_order_replay.csv): solo las señales con referencia del panel
  *fresh* ya observado. Se contrastan las tramas, detecciones y aciertos conjuntos
  de ambas ramas y el histograma MDL con [los datos anteriores](formants41_fresh.csv).
  No es un panel nuevo. En transiciones a 20 dB se recuperaron 614 frente a 536
  aciertos conjuntos sobre 1056 tramas y 675 frente a 542 aciertos de F3.
- [Panel nuevo](lpc_order_challenge.csv): seis objetivos (F1,F2,F3) en Hz, en orden:
  (702,1410,2650), (318,2160,3110), (473,918,2460), (467,1840,2770),
  (357,875,2290), (598,1610,2890). Cada uno se sostiene o se interpola al
  siguiente, incluido el retorno al primero. Anchos (74,108,152) Hz; F0 101, 157 y
  231 Hz; 500 ms por señal. Una versión limpia y cuatro realizaciones gaussianas
  para cada SNR global. La semilla depende del tipo de señal, objetivo, F0 y réplica;
  se reutiliza entre SNR. Total: 36 señales base, 468 versiones y 22 464 tramas.
- Pregunta principal antes de la corrida: ¿se reproduce la diferencia en
  transiciones a 20 dB? Los desgloses de desacuerdos y edad de racha son posteriores
  y exploratorios. No hay ajustes, entrenamiento, voces reales ni modificación
  de parámetros. El generador es compartido con 4.1, no es validación en hablantes.

## Resultados del panel nuevo

Cada celda muestra **8 fijo / MDL** en %. Acierto conjunto: las tres estimaciones
filtradas a ±100 Hz del objetivo respectivo; F3: solo la tercera a ±100 Hz.
Se incluyen las omisiones como fallos. 864 tramas por fila limpia y 3456 por
fila con ruido. MAE de F3 en Hz únicamente sobre detecciones de ambas ramas.

| Señal | SNR | Conjunto (%) | F3 (%) | Tramas comunes | MAE F3 (Hz) |
|---|---:|---:|---:|---:|---:|
| Sostenida | Limpia | 100 / 100 | 100 / 100 | 864 | 8,1 / 5,8 |
| Sostenida | 30 | 80,24 / 74,28 | 80,24 / 74,28 | 3229 | 111,6 / 134,9 |
| Sostenida | 20 | 43,95 / 55,27 | 45,05 / 55,58 | 2052 | 186,7 / 103,5 |
| Sostenida | 10 | 18,84 / 11,00 | 21,24 / 14,58 | 1769 | 303,6 / 372,4 |
| Transición | Limpia | 100 / 100 | 100 / 100 | 864 | 10,5 / 7,3 |
| Transición | 30 | 87,53 / 87,44 | 87,53 / 87,44 | 3170 | 43,9 / 43,4 |
| Transición | 20 | 54,57 / 41,35 | 57,99 / 42,36 | 2786 | 188,5 / 232,0 |
| Transición | 10 | 12,82 / 11,02 | 21,99 / 14,29 | 1910 | 347,9 / 338,3 |

En transiciones a 20 dB, 585 tramas solo acertaron conjuntamente con 8 y 128
solo con MDL. En 50 de las 72 señales ruidosas ganó 8, en 9 MDL y en 13 empataron.
La ventaja aparece en las tres F0, pero no es uniforme por trayectoria: el cambio
del objetivo 2 al 3 (índices desde cero) aporta 218 de los 457 aciertos netos.
En sostenidas a 20 dB gana MDL en 44 señales frente a 7, con 21 empates.
En el panel anterior ganaba 8 por tramas en sostenidas (633 frente a 603):
la composición de los objetivos importa. No hay una regla universal por SNR.

## Estabilidad

Cambio = dos órdenes válidos consecutivos distintos / pares consecutivos válidos.
El orden fijo nunca cambia entre pares válidos. Acuerdo MDL = misma elección en
la misma trama para dos realizaciones de ruido de igual objetivo, movimiento, F0
y SNR; se comparan los seis pares de cuatro réplicas, excluyendo órdenes ausentes.
Las rachas no cruzan huecos ni grabaciones. En limpio MDL eligió siempre 6, sin
cambios. No hay réplicas limpias para calcular acuerdo.

| Señal | dB | Cambios MDL | Acuerdo MDL | Rachas de una trama / total |
|---|---:|---:|---:|---:|
| Sostenida | 30 | 16,90 % | 79,80 % | 264 / 644 |
| Sostenida | 20 | 22,40 % | 73,28 % | 368 / 830 |
| Sostenida | 10 | 30,94 % | 63,66 % | 534 / 1119 |
| Transición | 30 | 8,92 % | 89,22 % | 138 / 374 |
| Transición | 20 | 19,92 % | 75,42 % | 313 / 746 |
| Transición | 10 | 39,48 % | 53,64 % | 672 / 1403 |

La mediana de longitud fue dos tramas con ruido en las seis condiciones.
En transiciones a 20 dB, con cambio de orden hubo 354 / 267 aciertos de F3
sobre 674; manteniendo orden, 1622 / 1173 sobre 2710. Las primeras tramas de
cada tramo válido cuentan aparte. El problema no se limita a los cambios.

## Diagnóstico de F3 a 20 dB

Se compara siempre sobre las **mismas tramas**. Agrupar por el orden que MDL
eligió no equivale a forzar ese orden al azar.

| Orden MDL en transición | Tramas | F3 correcta con 8 | Con MDL | Diferencia |
|---|---:|---:|---:|---:|
| 6 | 20 | 10 | 9 | +1 |
| 8 | 1854 | 1243 | 1217 | +26 |
| 10 | 1495 | 720 | 219 | +501 |
| 12 | 87 | 31 | 19 | +12 |

- Desde la quinta trama consecutiva con orden 10, 8 acertó 339 y MDL 32 de 711.
  En el panel anterior fueron 83 y 2 de 192. En las sostenidas nuevas sucede lo
  contrario: 43 y 175 de 262. Estabilizar el orden a ciegas podría prolongar errores.
- En transiciones, antes de Kalman la F3 medida ya daba 1831 frente a 1344
  aciertos; después, 2004 frente a 1464. De 684 tramas que solo 8 acertó en F3,
  MDL omitió 111 tripletas; en 479 dio una tripleta sin polo estable cercano;
  en 22 había polo cercano pero no pasó los filtros; en 27 existía candidato
  admisible pero no fue elegido como F3; en 45 Kalman desplazó una medición
  correcta fuera de tolerancia. También hubo 144 aciertos exclusivos de MDL.
- En sostenidas, de 401 aciertos de F3 exclusivos de MDL, en 260 el orden fijo
  no entregó tripleta. Hubo 37 aciertos exclusivos del orden fijo. La comparación
  sobre detecciones comunes también favorece a MDL en esa condición.
- Un polo cercano significa raíz estable con parte imaginaria positiva y ángulo
  a ±100 Hz de F3, antes de los filtros de frecuencia, ancho y respaldo espectral.
  Se consulta solo como diagnóstico. Ausencia de candidato no demuestra ausencia
  de resonancia física. Las cinco categorías se asignan en el orden anterior,
  con prioridad al fallo de Kalman cuando la medición era correcta.

**Próximo contraste sugerido:** medir, en señales distintas, la separación entre
las puntuaciones MDL de 8 y 10 y la posición de los polos de ambos órdenes cuando
desaparece F3. No usar el objetivo real para decidir el orden en producción.
Las tramas solapadas, réplicas y trayectorias compartidas no son observaciones
independientes. Los resultados son descriptivos.

## Reproducción y columnas

Ejecutar desde la raíz. La salida es CSV a stdout, sin reemplazar archivos.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
.venv/bin/python -B scripts/audit_lpc_order.py replay | cmp - docs/lpc_order_replay.csv
.venv/bin/python -B scripts/audit_lpc_order.py challenge | cmp - docs/lpc_order_challenge.csv
.venv/bin/python -B -m unittest discover -s tests -p test_lpc_order.py
```

Usar subset=all para los totales. Los demás subconjuntos se solapan: switch,
hold, start, unvoiced (sin orden), target, f0, order, switch_to, hold por orden,
age5plus (quinta trama en adelante) y aciertos exclusivos de F3. p6 a p12 son
conteos de MDL previos a la detección. pairs, switch, agree, repeat_pairs, runs,
singleton y median_run describen los órdenes, no las detecciones. Las estadísticas
de rachas y acuerdo solo se publican en all.

Los prefijos fixed y mdl identifican las ramas. joint, f3 y raw cuentan aciertos
conjuntos, de F3 filtrada y de F3 medida. near y supported indican presencia de
polo cercano antes y después de los filtros. missing, no_pole, rejected, not_chosen
y spoiled particionan los fallos de F3. rescued cuenta correcciones de Kalman;
low y high son errores filtrados por debajo o encima de la tolerancia. only_f3
indica fallo de F3 con F1 y F2 correctas. common_hit y common_mae usan detecciones
comunes. Las columnas que terminan en clips cuentan victorias o empates dentro
del subconjunto no vacío de cada señal. No sumar los subconjuntos.
