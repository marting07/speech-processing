# 4.10: cuatro estimadores LPC bajo ruido

**Decisión: conservar Burg.** Ninguno de los cuatro estimadores supera el
[criterio previo](formant_estimators_protocol_410.md) en el contraste interno.
LPC-E mejora mucho la salida con poco ruido, pero no mantiene ese resultado
con ruido completo. LPC-H mejora la terna en algunas condiciones a costa de
F3. No se modifican 4.5, D, los controles ni la aplicación.

[Algoritmos y reproducción](formant_estimators_method_410.md) ·
[Implementación](../signal_lab/lpc_estimators.py) ·
[Pruebas](../tests/test_lpc_estimators.py)

## Diseño y decisión

Se reutilizó el panel sintético de /i/ de desarrollo de 4.9.8. Para cada una
de 24 configuraciones se evaluaron dos entradas limpias y seis mezclas por
cada una de 20 realizaciones emparejadas de ruido. Son 2.928 señales, seis
tramas de transición por señal, siete bancos y dos selectores: 245.952 filas.
Las tramas contiguas, niveles y selectores no son muestras independientes.
El contraste usa las ocho configuraciones de longitud relativa 1,0. Las
otras 16 (0,9 y 1,1) son de exploración. Ninguna partición es inédita.

Se cuenta un acierto si el error absoluto no supera 100 Hz. Una terna
correcta exige acertar simultáneamente F1, F2 y F3. Los huecos son fallos.
Para sustituir Burg hay que cumplir las 16 condiciones (ocho mezclas o
controles limpios por dos selectores), sin compensar pérdidas entre ellas.
A ruido completo se exige mejorar estrictamente disponibilidad de F3, F3
final y terna final sin perder detección. Con ruido bajo no se admiten
descensos en esas cuatro métricas; en limpio se protegen también F1 y F2.

Condiciones **incumplidas** de 16 frente a cada control:

| Estimador | Exploración vs. Burg | Contraste vs. Burg | Contraste vs. B | Contraste vs. C |
|---|---:|---:|---:|---:|
| E: autocorrelación con fondo adaptativo | 8 | 12 | 10 | 7 |
| F: Burg iterativamente ponderado | 16 | 16 | 16 | 16 |
| G: covarianza modificada regularizada | 14 | 16 | 16 | 16 |
| H: ponderación espectral | 9 | 12 | 14 | 15 |

E y H cumplen las cuatro condiciones limpias frente a Burg en contraste.
Con entrada débil limpia, E pasa de 33 a 41 ternas con 4.5 y de 32 a 41
con D, sobre 48. F reduce los aciertos de F1 de 48 a 32 con ambos selectores
en la entrada limpia a 0 dB. G baja de 36 a 32 ternas en ese mismo control.

## Ruido completo

Contraste, 960 observaciones por fila y selector. Los dB indican nivel de
entrada, no SNR. Se calibró el ruido una vez a 10 dB de SNR sobre la vocal
a 0 dB y se usó la misma realización con la rampa a −12 dB. Detección y
disponibilidad de F3 en alguna terna son previas al selector. Cada pareja
de la derecha indica **aciertos finales de F3 / ternas finales correctas**.

| Entrada | Banco | Detección | F3 disponible | 4.5 | D |
|---|---|---:|---:|---:|---:|
| −12 dB | Burg | 934 | 383 | 239 / 65 | 249 / 65 |
| −12 dB | LPC-B | 959 | 447 | 202 / 57 | 191 / 56 |
| −12 dB | LPC-C | 958 | 422 | 191 / 62 | 193 / 57 |
| −12 dB | LPC-E | 956 | 426 | 196 / 58 | 196 / 63 |
| −12 dB | LPC-F | 946 | 413 | 190 / 46 | 189 / 50 |
| −12 dB | LPC-G | 933 | 380 | 236 / 65 | 246 / 67 |
| −12 dB | LPC-H | 954 | 413 | 203 / 60 | 216 / 65 |
| 0 dB | Burg | 955 | 476 | 282 / 124 | 271 / 114 |
| 0 dB | LPC-B | 959 | 473 | 235 / 110 | 229 / 99 |
| 0 dB | LPC-C | 959 | 445 | 224 / 108 | 228 / 117 |
| 0 dB | LPC-E | 958 | 462 | 245 / 123 | 253 / 121 |
| 0 dB | LPC-F | 955 | 494 | 265 / 111 | 270 / 114 |
| 0 dB | LPC-G | 955 | 476 | 283 / 125 | 277 / 117 |
| 0 dB | LPC-H | 958 | 449 | 255 / 137 | 248 / 133 |

- E ofrece 43 aciertos potenciales más de F3 con entrada débil. El saldo
  frente a Burg en selección local, DP y salida final es −9, −19, −43 con
  4.5 y −19, −7, −53 con D. Con 4.5 gana 57 y pierde 100 al final.
- G es cercano a Burg: con entrada a 0 dB gana 1 y 6 aciertos de F3, pero
  empata en disponibilidad y pierde tres aciertos con cada selector a −12 dB.
- H a 0 dB gana 74 y 72 aciertos de F2, y 13 y 19 ternas, pero pierde 27
  y 23 aciertos de F3. Con 4.5 el MAE de F3 entre detecciones baja de
  347,1 a 325,9 Hz. Menor error medio y más aciertos a ±100 Hz no son
  equivalentes; además, los denominadores de MAE son 955 y 958.

## Ruido bajo con entrada débil

Saldo frente a Burg en contraste, sobre 960 por condición. Los porcentajes
son de **amplitud** del ruido completo. La última pareja de columnas mantiene
el orden F3 final / terna final. No se promedian los niveles.

| Banco | Ruido | F3 disponible | 4.5 | D |
|---|---:|---:|---:|---:|
| E | 3,125 % | −2 | +155 / +149 | +151 / +148 |
| E | 6,25 % | −15 | +58 / +100 | +60 / +103 |
| E | 9,375 % | −15 | +19 / +64 | +4 / +49 |
| E | 12,5 % | −9 | −10 / +56 | −14 / +65 |
| H | 3,125 % | −5 | +53 / +79 | +70 / +89 |
| H | 6,25 % | −17 | +21 / +68 | +21 / +70 |
| H | 9,375 % | −37 | −2 / +62 | −2 / +51 |
| H | 12,5 % | −42 | −12 / +69 | −7 / +78 |

Al 3,125 % con 4.5, E pasa de 684 a 839 aciertos finales de F3 (177
ganancias y 22 pérdidas), y de 590 a 739 ternas. El MAE de F3 baja de
85,9 a 57,1 Hz con 959 detecciones en ambos bancos. Sin embargo, antes
del suavizado, la DP de E acierta 905 frente a 921 de Burg. No se puede
atribuir el resultado final sólo a mejores candidatos. Tampoco se cumple
la protección de disponibilidad: 942 frente a 944.

## Dónde cambia el signo

Desglose descriptivo posterior, no usado para elegir parámetros. Con ruido
completo, E frente a Burg gana en exploración 21 y 32 aciertos finales de
F3 a −12 dB y 71 y 77 a 0 dB (4.5 y D, sobre 1.920). En contraste pierde
43 y 53 a −12 dB y 37 y 18 a 0 dB (sobre 960).

Para la entrada débil, separar por inicio sintético y longitud relativa del
tracto. Cada fila agrupa cuatro configuraciones, 480 tramas por selector.
Se suman los saldos por configuración de la tabla pareada usando
`enumerate(conditions(), 1)` de [controlled_speech](../signal_lab/controlled_speech.py)
para identificar el inicio y la longitud. No se suman los agregados.

| Longitud | Inicio | F3 disponible | F3 final 4.5 | F3 final D |
|---|---|---:|---:|---:|
| 0,9 | fricación | +34 | −10 | −9 |
| 0,9 | explosión | +5 | +6 | +21 |
| 1,0 | fricación | +7 | −47 | −62 |
| 1,0 | explosión | +36 | +4 | +9 |
| 1,1 | fricación | +53 | +15 | +14 |
| 1,1 | explosión | +27 | +10 | +6 |

En el contraste con fricación, E pierde F3 en las cuatro configuraciones
con ambos selectores. El saldo de selección local ya es −13 y −20; tras
DP es −34 y −26. Las semillas cambian entre configuraciones: esto localiza
la regresión, no demuestra que la longitud o la fricación sean la causa.

**Siguiente prueba propuesta:** separar en las mismas tramas ganancias y
pérdidas de F3 en disponibilidad, elección local, DP y suavizado para E
frente a Burg. Contrastar fricación y explosión, con las dos entradas y
los niveles registrados, sin cambiar los parámetros. Usar H para comprobar
si aparece el mismo intercambio entre F2 y F3. Estos resultados no estiman
precisión de reconocimiento ni generalización a voz real.

## Evidencia

- [Tramas](formant_estimators_frames_410.csv) y
  [diagnósticos](formant_estimators_diagnostics_410.csv): ningún polinomio
  sin resolver en 20.496 evaluaciones de banco y señal.
- [Resumen y MAE](formant_estimators_summary_410.csv),
  [cambios pareados](formant_estimators_paired_410.csv) y
  [criterios](formant_estimators_acceptance_410.csv).
- El [benchmark](../scripts/benchmark_lpc_estimators.py) coteja las 34.560
  filas de los tres controles a ruido completo con 4.9. El
  [verificador](../scripts/check_lpc_estimators.py) recalcula los conteos
  de 3.024 resúmenes y saldos de 5.184 comparaciones y contrasta 46.080
  filas de B y C con la disponibilidad de candidatos de 4.9.8 a ruido bajo.
