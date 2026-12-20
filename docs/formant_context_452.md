# 4.5.2: influencia del contexto sobre F2 y F3

**En las dos regresiones de 4.5.1 basta el contexto posterior para perder
ambas asignaciones.** El anterior por sí solo afecta a una. Las pérdidas
aparecen en pasos distintos y no tienen el mismo origen en la función de
coste. No se cambian los pesos de continuidad ni el estimador de 4.5.

## Diseño

[Protocolo previo](formant_context_protocol_452.md). Sólo el panel de 50 clips
MSWC de desarrollo y las lecturas de 4.3.1. Se verificaron los manifiestos
[4.5](formant_tracking_45.sha256) y [4.5.1](formant_assignment_451.sha256) y
se reprodujeron sus seis CSV de voz real antes de medir. No se reentrenó
ni se usaron reservas.

1. Reconstruir la ruta completa de 4.5 sin referencias. Conservar la rejilla
   30/10 ms, las ternas LPC, sus índices, costes y orden de desempate.
2. Usar como núcleo las tramas totalmente contenidas en el intervalo de
   consenso. Empezar por ese núcleo y extender por pasos hasta el primer
   hueco o extremo de cada lado. Reoptimizar con la misma DP, sin Kalman.
   Comprobar que con todo el contexto se recuperan exactamente los polos
   originales en el núcleo. No se recorta ni reprocesa la onda.
3. Evaluar sólo el núcleo. Por formante un acierto significa mediana a
   ±100 Hz de la referencia visual. En conjunto exigir ambas medianas;
   los aciertos por trama son otra métrica. Las frecuencias anotadas no
   entran en la optimización. Los límites anotados sí definen los recortes:
   no son una regla aplicable automáticamente a clips nuevos.

[Disponibilidad](formant_context_coverage_452.csv): de 18 referencias F2,
9 controles (aciertos local y DP), 2 pérdidas, 1 fallo común y 6 sin medida.
De 12 referencias F3, 6 controles, 2 pérdidas y 4 sin medida. Con ambas
referencias quedan 6 controles (22 tramas), 2 pérdidas (8 tramas) y 4 sin
medida. No hubo núcleos medibles interrumpidos. Los tres análisis se
solapan: no sumar casos de F2, F3 y conjunto.

## Cuándo cambia la ruta

[Primeras pérdidas emparejadas](formant_context_paired_452.csv) de ambas
medianas. Un paso extiende 10 ms la posición de los centros en el lado que
crece. Las ventanas se solapan: 3 pasos no son tres ventanas independientes
ni localizan una frontera fonética.

| Patrón | Sólo izquierda | Sólo derecha | Ambos lados | Núcleos |
|---|---:|---:|---:|---:|
| Sensible a ambos lados | 3 | 3 | 2 por lado | 1 |
| Sensible al posterior | Sin pérdida | 5 | 5 por lado | 1 |
| Controles conjuntos | Sin pérdida | Sin pérdida | Sin pérdida | 6 |

Con un paso por la derecha ya cambia algún índice de polo en uno de los
dos núcleos sin perder precisión. Las pérdidas a los pasos 3 y 5 persisten
hasta agotar el contexto. Por ambos lados, los aciertos conjuntos por trama
pasan de 8/8 al inicio a 4/8 en el paso 2 y 0/8 en el 5. Con toda la derecha
ya presente, añadir izquierda no rescata ninguno. Con toda la izquierda,
el restante se pierde al quinto paso derecho. En los controles hubo cambios
de polo sin pérdida de mediana. Sus 19/22 aciertos conjuntos por trama al
inicio y final no equivalen a 22/22.

## Qué explica la primera pérdida

Para cada primera pérdida se fija la terna completa del núcleo al recorrido
del paso anterior y se permite reoptimizar el exterior en la nueva ventana.
La tabla muestra coste restringido menos libre, en unidades de la función
objetivo, **no Hz**. El interior suma coste local y continuidad interna.
Los dos componentes exteriores se separaron como contraste exploratorio
después del análisis inicial. Las columnas pueden diferir del total por redondeo.

| Sólo derecha | Interior | Cruce | Local exterior | Continuidad exterior | Total |
|---|---:|---:|---:|---:|---:|
| Paso 3 | −3,118 | +0,264 | +3,390 | −0,121 | +0,415 |
| Paso 5 | −2,403 | −0,027 | −1,544 | +5,562 | +1,589 |

En el paso 3, mantener la ruta previa cuesta más sobre todo por la
puntuación local exterior. En el 5, el coste local exterior favorece
conservarla, pero la continuidad **entre tramas exteriores** invierte
el resultado. La penalización del cruce no domina ninguno de los dos
contrastes. La restricción fija una ruta concreta, no todas las rutas
compatibles con las referencias; el margen no mide confianza.

No se deriva un límite óptimo de contexto ni una reducción global de la
penalización. Son dos casos seleccionados por la regresión previa, y los
controles también se seleccionaron por sus decisiones finales. Siguiente
control: descomponer el coste local exterior en ancho de banda, contraste,
MDL, rango y apoyo entre órdenes, y localizar por formante las transiciones
exteriores que dominan el segundo patrón, sin ajustar pesos.

## Reproducción

En la raíz, con los recursos privados de desarrollo y destinos nuevos:

```sh
.venv/bin/python -B scripts/audit_formant_assignment.py trained_models/check451
for f in coverage frames margins joint; do
  cmp "trained_models/check451/$f.csv" "docs/formant_assignment_${f}_451.csv" || exit 1
done
.venv/bin/python -B scripts/audit_formant_context.py trained_models/check452
QT_QPA_PLATFORM=offscreen .venv/bin/python -B -m unittest discover -s tests
```

[Implementación](../signal_lab/formant_context.py), [CLI](../scripts/audit_formant_context.py)
y [pruebas](../tests/test_formant_context.py). Dos ejecuciones finales idénticas.
Sólo se guardan agregados:

- [Resumen](formant_context_summary_452.csv): `extendable` cuenta recorridos
  con al menos un paso adicional; `initial` y `final` cuentan aciertos de
  mediana en los extremos propios de cada núcleo.
- [Curvas](formant_context_curves_452.csv): `nuclei` es el soporte real de
  cada paso, no se repite el final tras agotar el recorrido. En `both` se
  sigue por el lado restante. `left_given_right` comienza con toda la derecha
  y viceversa. `changed` cuenta cambios de polo frente al paso anterior;
  `change` sólo el primero. `loss` exige acierto inicial, `recovery` es el
  primer retorno y `persistent` el inicio del fallo que llega al final.
  En la tabla emparejada, 0 indica que no se observó una pérdida.
- [Márgenes](formant_context_margins_452.csv): medias por dirección y paso
  de primera pérdida conjunta. No sumar barridos del mismo núcleo.
