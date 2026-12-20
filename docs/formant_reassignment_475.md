# 4.7.5: pérdidas de F2 de /u/ al subir el ruido alto

**En 196 de las 241 pérdidas (81,3 %) seguía existiendo una terna con
F2 correcta.** La decisión local y la ruta temporal fallaron juntas en
181 casos. La ruta descartó 15 aciertos locales. El suavizado no convirtió
ningún acierto de la ruta en fallo en este grupo. No se modificó LPC 12,
la selección multiorden ni el seguimiento 4.5.

## Qué cambió

Se reprodujo [4.7.4](formant_highband_474.md) y se aisló el contraste
20/20 → 20/10: misma señal y mismo ruido por debajo de 2 kHz, +10 dB
de ruido entre 2 y 4 kHz. Son 48 configuraciones sintéticas de /u/ con
14 tramas estables cada una. Acierto = error absoluto ≤100 Hz respecto
del centro sintético en la trama, incluyendo omisiones como fallos.
Los estados de la tabla los define la **salida suavizada** de F2, no
la presencia de un candidato.

| Resultado F2 | Tramas | Configuraciones | Candidato LPC 12 después | Terna viable F2 después | Acierto local después | Acierto DP después |
|---|---:|---:|---:|---:|---:|---:|
| Acierto → fallo | 241 | 23 | 196 | 196 | 15 | 0 |
| Fallo → acierto | 1 | 1 | 1 | 1 | 1 | 1 |
| Acierto → acierto | 389 | 31 | 389 | 389 | 235 | 389 |
| Fallo → fallo | 41 | 9 | 22 | 22 | 1 | 0 |

Los grupos pueden compartir configuraciones. Los aciertos pasan de 630
a 390 (241 pérdidas, 1 recuperación). En las 241 pérdidas, LPC 12
mantuvo un candidato cercano en 194, lo ganó en 2, lo perdió en 43 y
no lo tuvo en ninguno de los extremos en 2. La cifra de 53 candidatos
netos perdidos en todo el panel no era una atribución por trama.

### Barrera en el extremo de mayor ruido

| Diagnóstico excluyente | Pérdidas | Control local |
|---|---:|---:|
| Sin polo estable cercano en ningún orden | 18 | 17 |
| Todos los cercanos en rango con ancho >600 Hz | 27 | 25 |
| Candidato admitido, pero sin terna o rol viable | 0 | 0 |
| Terna viable, fallan local y DP | 181 | 175 |
| Acierta local, falla DP | 15 | 14 |
| Acierta DP, falla el suavizado | 0 | 0 |
| Total | 241 | 231 |

El control conserva 642 de 672 tramas con cambio absoluto de SNR de F2
tras el preénfasis ≤0,1 dB. La recuperación también permanece. No hubo
pérdidas por máscara ni otros descartes. Las categorías describen el
extremo fallido, no el primer cambio entre mezclas. Por ejemplo, el
mínimo local ya fallaba antes en 132 de las 241 pérdidas. DP acertaba
antes en 237 y el suavizado rescataba las otras cuatro. Por eso no se
pueden atribuir los 181 fallos comunes al coste local exclusivamente.

### Qué pasó con F3

- En las 241 pérdidas, la F2 de DP subió al menos 1.156,9 Hz entre
  mezclas. En 97 acabó a ±100 Hz de la referencia de F3. En ninguna
  F3 ocupó la banda de F2. No hay evidencia de un intercambio recíproco.
  Estas son diferencias entre condiciones, no saltos entre tramas ni
  movimiento de un mismo polo físico.
- Hubo 117 ganancias de candidato F3 de LPC 12 entre las 241 pérdidas
  (48,5 %), frente a 48 de 389 aciertos mantenidos (12,3 %). La F3
  elegida por DP cambió más de 350 Hz en 128/241 y 138/389. Cambiar
  de orden de F3 fue común en ambos grupos (127/241 y 231/389).
- En 158 pérdidas era posible acertar simultáneamente F2 y F3 en una
  terna. En las 241 falló también la F3 final con más ruido, pero ya
  fallaba en 221 de ellas antes. Disponibilidad no equivale a acierto.
- De las 196 pérdidas con F2 viable, la ruta puso en F2 un polo de
  orden 6 en 15, de 8 en 35, de 10 en 80 y de 12 en 66. Elegir el orden
  12 tampoco garantiza que se asigne el polo correcto.

## Coste de exigir una F2 viable

Sólo después de la inferencia se exige una F2 a ±100 Hz en una trama
omitida y se vuelve a minimizar el coste de toda la secuencia válida
entre huecos, incluyendo contexto fuera de la región estable. La
diferencia se calcula contra la ruta sin restricción en la **misma**
mezcla. Las restricciones son diagnósticas, no predicciones alternativas
que puedan usarse sin referencia. Se repite cada caso por separado.

| Componente del sobrecoste | Media en 196 casos |
|---|---:|
| Consensus en la trama restringida (incluido en el siguiente) | +0,6384 |
| Consensus acumulado en la ruta | +2,9046 |
| Continuidad F1 | 0,0000 |
| Continuidad F2 | +1,5319 |
| Continuidad F3 | −1,0497 |
| Total | +3,3868 |

En 87 alternativas la continuidad mejoró pero no compensó el mayor
coste local acumulado; en 21 ocurrió lo contrario; en 88 no mejoró
ninguno. No hubo empates con la ruta original. Los valores son unidades
del coste de 4.5, no probabilidades ni Hz.

Al exigir también el **mismo índice de polo F3 que la ruta original**
en cada trama del tramo completo, ninguna de las 196 alternativas quedó
bloqueada. El coste aumentó adicionalmente en 121 (media +2,5258 entre
ellas) y se mantuvo en 75. En el control local fueron 118 y 71 de 189.
F3 condiciona el coste conjunto, pero no impide geométricamente elegir
F2 aquí. Esta comparación no aísla un efecto causal de F3: la condición
fija es la ruta de la propia mezcla, no la F3 de otra mezcla.

## La recuperación

Configuración sintética 6, trama 29 (índice desde cero). Para una F2
de 911,11 Hz había candidato LPC 12 y terna viable en ambas mezclas.
Antes, local y DP elegían 1.039,42 Hz (orden 10); el suavizado daba
1.013,14 Hz, a 102,03 Hz del centro. Después, ambos eligieron 950,18 Hz
(orden 12) y la salida fue 940,92 Hz, a 29,81 Hz. F3 pasó de acierto
a fallo. Exigir F2 correcta antes costaba +0,1281, sin penalización
adicional al fijar F3. Un caso no permite generalizar.

## Reproducción

[Protocolo previo](formant_reassignment_protocol_475.md) ·
[Manifiesto anterior](formant_highband_474.sha256) ·
[Diagnóstico](../signal_lab/formant_reassignment.py) ·
[Evaluador](../scripts/audit_formant_reassignment.py) ·
[Pruebas](../tests/test_formant_reassignment.py).

Desde la raíz, con salidas nuevas:

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -B -m unittest discover -s tests
.venv/bin/python -B scripts/audit_formant_reassignment.py trained_models/replay475
.venv/bin/python -B scripts/audit_formant_reassignment.py trained_models/repeat475
diff -qr trained_models/replay475 trained_models/repeat475
for f in events reasons costs frames margins; do
  cmp "trained_models/replay475/$f.csv" "docs/formant_reassignment_${f}_475.csv"
done
```

Se validan las huellas antes y después, los 52 registros de 4.7.4 y
la paridad de candidatos y aciertos por trama en ambos extremos. No se
usa audio humano. Las ventanas solapadas y los contrafactuales sobre el
mismo tramo no son réplicas independientes.

- [Eventos](formant_reassignment_events_475.csv): loss, gain, kept y
  miss; all y local se solapan. f3_jump compara extremos de la misma trama.
- [Barreras](formant_reassignment_reasons_475.csv): en la recuperación
  se analiza el extremo inicial; en las pérdidas, el final.
- [Costes](formant_reassignment_costs_475.csv): local y continuity
  indican qué componente impide preferir la alternativa, no qué mejora.
- [672 trazas](formant_reassignment_frames_475.csv): config sigue el
  orden de /u/ en 4.7 desde 1; frame sigue la onda completa desde 0.
  Frecuencias en Hz, celdas vacías si no hay observación.
- [197 márgenes](formant_reassignment_margins_475.csv): enlazar por
  config y frame. Incluye la recuperación en su extremo de fallo.

**Siguiente diagnóstico:** comparar la mejor terna local con F2 correcta
y la elegida en las 181 omisiones comunes, descomponiendo ancho, contraste,
MDL, penalización de rango y respaldo entre órdenes por rol. Contrastar
con las 154 tramas que conservan el acierto final pese a un fallo local
en la mezcla más ruidosa, antes de cambiar los costes.
