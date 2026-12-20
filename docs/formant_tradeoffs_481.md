# 4.8.1: por qué D mejora el error medio pero apenas cambia el acierto

**Mantener 4.5 como referencia.** D reduce errores grandes de F3 que
siguen fuera de tolerancia. En /i/ pierde sobre todo a 10 dB y en /u/
las mejoras de F2 rara vez se traducen en aciertos simultáneos. No se
modificaron costes, umbrales, parámetros de seguimiento ni resultados
anteriores.

## Los 275 cambios conjuntos

En las mismas 720 ondas de [4.8](formant_consensus_48.md), ambos
métodos aciertan en 7.844 tramas, ambos fallan con detección en 6.173
y ambos omiten 108. De las restantes, 138 pasan de fallo a acierto y
137 de acierto a fallo. Se pasa de 7.981 a 7.982 sobre 14.400 tramas.
Un acierto requiere F1, F2 y F3 simultáneamente a ±100 Hz. Las ganancias
abarcan 46 configuraciones sintéticas y las pérdidas 68; los conjuntos
pueden solaparse.

| Vocal | Ganancias | Pérdidas | Saldo | Pérdidas sin cambio de terna DP |
|---|---:|---:|---:|---:|
| /a/ | 67 | 42 | +25 | 26 |
| /e/ | 20 | 26 | −6 | 13 |
| /i/ | 11 | 30 | −19 | 16 |
| /o/ | 29 | 23 | +6 | 7 |
| /u/ | 11 | 16 | −5 | 8 |
| Total | 138 | 137 | +1 | 70 |

Cada columna de la tabla siguiente clasifica **una vez cada cambio**,
según todos los roles que fallaban en el lado incorrecto. Para una
ganancia es el lado 4.5; para una pérdida, D.

| Roles fuera del margen | Ganancias | Pérdidas | Pérdidas /i/ | Pérdidas /u/ |
|---|---:|---:|---:|---:|
| Sólo F1 | 2 | 0 | 0 | 0 |
| Sólo F2 | 8 | 17 | 12 | 0 |
| Sólo F3 | 120 | 100 | 10 | 14 |
| F1 y F3 | 2 | 2 | 0 | 0 |
| F2 y F3 | 6 | 18 | 8 | 2 |

No hubo cambios por F1+F2 o por los tres juntos. F3 interviene en
128/138 ganancias y 120/137 pérdidas. El cambio neto no refleja la
magnitud de los errores: como descripción adicional, al tomar el mayor
error absoluto de cada terna fallida y restarle 100 Hz, la mediana
del exceso es 310,08 Hz en las ganancias y 37,10 Hz en las pérdidas.
No es una estimación del cambio de MAE.

## Asignación y suavizado

Se comparan las dos salidas de programación dinámica (DP) antes de
suavizar y las dos salidas finales. Las cuatro filas son excluyentes.

| Resultado previo al suavizado, 4.5 → D | Ganancia final | Pérdida final |
|---|---:|---:|
| Fallo → acierto | 54 | 1 |
| Acierto → fallo | 1 | 23 |
| Ambos aciertan | 24 | 42 |
| Ambos fallan | 59 | 71 |

En 93 ganancias y 92 pérdidas no cambió el mínimo local de la trama.
En 38 ganancias y 70 pérdidas tampoco cambió la terna de índices DP
respecto a 4.5, considerada por separado de la elección local. Esos
108 cambios finales no proceden de otra observación puntual: la misma
frecuencia y ancho entran en un suavizado que utiliza el contexto de
la trayectoria, incluidos sus cortes. En las restantes 100 ganancias y
67 pérdidas sí hubo reasignación en esa trama; no por ello es la única
causa. En ningún caso se sustituyó el suavizador ni se hizo una ablación.

## El error que no cruza el umbral

Cambio en MAE, en Hz, descompuesto por el estado de **cada formante**,
no por acierto conjunto. Negativo favorece a D. Cada columna parcial es
la suma de las diferencias de error absoluto del grupo dividida por las
14.292 detecciones comunes, no por el tamaño del grupo.

| Rol | Gana el rol | Pierde el rol | Ambos aciertan | Ambos fallan | Cambio total |
|---|---:|---:|---:|---:|---:|
| F1 | −0,760 | +0,050 | −1,377 | +0,029 | −2,058 |
| F2 | −5,310 | +1,716 | +0,213 | −2,391 | −5,772 |
| F3 | −5,031 | +3,045 | +0,023 | −6,454 | −8,417 |

De 5.621 fallos persistentes de F3, 1.387 mejoran, 1.189 empeoran y
3.045 no cambian. Su contribución neta es −6,45 Hz, aproximadamente
el 77 % de la reducción de MAE de F3. En los 2.601 fallos persistentes
de F2 mejoran 555 y empeoran 448. Una reducción continua no implica
un nuevo acierto ni demuestra por sí sola una mejor trayectoria.

## Dos regresiones distintas

**/i/.** A 10 dB se ganan 4 tramas y se pierden 24: 7 por F2, 9 por
F3 y 8 por ambos. A 20 dB el saldo es +1 y en limpio no hay cambios
conjuntos. De las 30 pérdidas totales, 20 incluyen F2 y 18 incluyen F3.
En 16 no cambia la terna DP. El MAE de F2 sube 5,19 Hz; las 39 pérdidas
individuales de F2 aportan +5,28 Hz antes de las compensaciones.
Los fallos persistentes de F2 y F3 también empeoran en saldo, a diferencia
del panel global.

**/u/.** Las 16 pérdidas son a 20 dB y todas incluyen F3. Se ganan 10
a 20 dB y una a 10 dB. En las 44 ganancias individuales de F2:

- En 42 F3 sigue fallando en ambos métodos.
- En una se pierde F3 al ganar F2.
- Sólo una se convierte en ganancia conjunta.

En total F2 gana 44 y pierde 6, mientras F3 gana 19 y pierde 34. El
MAE de F2 baja 26,00 Hz; 10,46 Hz de esa bajada se deben a los 1.009
fallos persistentes. El MAE de F3 baja 11,05 Hz pese a sus 15 aciertos
netos perdidos: los 1.601 fallos persistentes aportan −11,84 Hz.

**Conflictos directos.** En todo el panel hay sólo 11 tramas donde un
rol superior cruza el umbral a favor y el otro en contra: 5 ganancias de
F2 con pérdida de F3 y 6 en sentido contrario. En 2 y 3 respectivamente
existía una terna que acertaba ambos roles antes del suavizado. Los 11
son fallos conjuntos en ambos métodos, **no** forman parte de los 275
cambios. La viabilidad local no garantiza que DP seleccione esa terna
ni que se conserve después de suavizar.

## Reproducción

[Protocolo previo](formant_tradeoffs_protocol_481.md) ·
[Manifiesto 4.8](formant_consensus_48.sha256) ·
[Diagnóstico](../signal_lab/formant_tradeoffs.py) ·
[Evaluador](../scripts/audit_formant_tradeoffs.py) ·
[Pruebas](../tests/test_formant_tradeoffs.py).

1. Inferir con el módulo congelado de 4.8. En otra pasada sobre la misma
   onda, reconstruir 4.5 y D en el mismo banco de polos y comprobar
   igualdad exacta de rejilla y salidas suavizadas antes de puntuar.
2. Sólo después usar los centros sintéticos y las máscaras de 4.7:
   6 tramas de transición y 14 estables por onda. Los 108 huecos son
   fallos conjuntos sin error en Hz. Tolerancia 1e−8 Hz únicamente para
   decidir igualdad de errores, no para ampliar el margen de 100 Hz.
3. Cotejar las 1.444 filas de 4.8, los saldos por rol y el cambio de
   error acumulado. Desde la raíz, usar directorios de salida nuevos:

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -B -m unittest discover -s tests
.venv/bin/python -B scripts/audit_formant_tradeoffs.py trained_models/replay481
.venv/bin/python -B scripts/audit_formant_tradeoffs.py trained_models/repeat481
diff -qr trained_models/replay481 trained_models/repeat481
for f in events errors changes conflicts; do
  cmp "trained_models/replay481/$f.csv" "docs/formant_tradeoffs_${f}_481.csv"
done
```

- [Eventos](formant_tradeoffs_events_481.csv): 72 cortes por vocal,
  ruido y región. No sumar totales con sus componentes.
- [Errores](formant_tradeoffs_errors_481.csv): 864 filas. mean_delta
  usa el tamaño del grupo; mae_contribution usa todas las detecciones
  del corte. reduced_hz y added_hz son magnitudes acumuladas.
- [Cambios conjuntos](formant_tradeoffs_changes_481.csv) y
  [conflictos](formant_tradeoffs_conflicts_481.csv): claves config
  (1 a 240), snr y frame (desde cero). Los índices identifican polos
  dentro de una misma trama, no entre tramas.

Son señales sintéticas de desarrollo reutilizadas, con ventanas solapadas.
No se infiere generalización ni se promueve D. El siguiente contraste útil
es localizar las diferencias de contexto y los cortes de suavizado en las
70 pérdidas sin cambio de terna DP, frente a las 38 ganancias análogas.
