# 4.5.1: por qué se desplazaron F2 y F3

**En los dos núcleos que empeoraron al pasar de selección local a DP, el
problema no fue la falta de polos.** Al mantener las mismas ternas y quitar
el contexto exterior, la misma programación dinámica seleccionó frecuencias
compatibles con F2 y F3 en 8/8 tramas en lugar de 0/8. Es un diagnóstico
retrospectivo, no un estimador nuevo: ese recorte requiere conocer el núcleo.

## Protocolo y muestra

[Protocolo inicial](formant_assignment_protocol_451.md) y
[manifiesto de 4.5](formant_tracking_45.sha256). Sólo desarrollo MSWC
español, 50 clips de 4.3.1 y sus dos lecturas visuales ya fijadas.
Se reprodujeron byte a byte los CSV de desarrollo y núcleos de 4.5.
Se reconstruyeron las elecciones de la ruta y se comprobaron frecuencia,
orden y ancho de banda contra la salida original antes de aplicar restricciones.

En cada núcleo se conserva la rejilla del clip completo, tramas de 30 ms
cada 10 ms totalmente contenidas, al menos tres ternas y mayoría estricta.
Se compara la mediana con el consenso visual a ±100 Hz. Las marcas no son
verdad instantánea y las tramas se solapan. El análisis de disponibilidad
sólo describe núcleos medibles, no explica las abstenciones.

| Formante | Referencias | Sin medida | Ambos aciertan | Sólo local | Sólo DP | Ambos fallan |
|---|---:|---:|---:|---:|---:|---:|
| F2 | 18 | 6 | 9 | 2 | 0 | 1 |
| F3 | 12 | 4 | 6 | 2 | 0 | 0 |

[Detalle de cobertura](formant_assignment_coverage_451.csv). Kalman no
cambió las decisiones de ninguna mediana al umbral elegido; esto no implica
que no cambiara el error en Hz. Las pérdidas de F2 y F3 ocurren en los
**mismos dos núcleos**, no en cuatro ejemplos independientes.

## Asignación por trama

En los núcleos medibles, DP quedó fuera del margen en 14/44 tramas de F2
y 8/30 de F3. En todas ellas había un polo admitido cercano que podía
ocupar su posición en al menos una terna válida. No hubo casos de ausencia
ni de bloqueo por la separación de 180 Hz en esta muestra.
Las otras seis discrepancias de F2 incluyen tres tramas de núcleos donde
ambas medianas aciertan y tres de un núcleo donde ambas fallan.
No se atribuyen al mismo mecanismo que las regresiones.

[Desglose](formant_assignment_frames_451.csv): `gap` es falta de terna,
`absent` falta de polo cercano, `blocked` polo sin posición válida y
`omitted` alternativa viable omitida. `in_fN` cuenta si otra posición toma
la referencia; `matches_other` pregunta lo inverso. Los indicadores no son
categorías disjuntas. Un polo sin coincidencia conocida no demuestra una
resonancia espuria, especialmente con referencias parciales.

## Contraste principal: una restricción por vez

Se vuelve a minimizar la ruta completa entre huecos con una sola condición:
la posición auditada debe quedar cerca de la referencia en la trama indicada.
El coste local L es la suma de Consensus (incluye penalizaciones y apoyo
multiorden, no sólo energía); la continuidad T suma por formante
`min(|salto en Hz|/150, 3)`. Se calcula alternativa menos original.
Una diferencia positiva favorece la ruta original.

En cada formante perdido, 6/8 alternativas reducen L en la trama restringida.
Al considerar toda la ruta, 4/8 reducen L pero pierden por continuidad y
4/8 no mejoran ninguno de los dos componentes. En promedio, ΔL = −0,771,
ΔT de F1 = 0, de F2 = +3,485 y de F3 = +0,982; margen total +3,696.
Son contrastes superpuestos, no 16 observaciones independientes.
[Costes por grupo](formant_assignment_margins_451.csv): `point` mide sólo
la trama restringida y ya está incluido en `local`. Las medias no se suman
entre grupos. Los empates usan tolerancia 1e-8.

## Exploración posterior: ambas posiciones juntas

Al observar los mismos márgenes para ambas posiciones se comprobó la
coincidencia de los casos. En cuatro tramas ambas estimaciones quedaron por
encima de sus referencias y F2 ocupó la zona de F3. En cuatro ambas quedaron
por debajo y F3 ocupó la zona de F2. Es un desplazamiento de la terna, no
una inversión literal: el orden F1 < F2 < F3 se conserva.

[Contraste conjunto](formant_assignment_joint_451.csv). Se exigió que
ambas posiciones fueran simultáneamente compatibles en todas las tramas
del núcleo y se reoptimizó el tramo completo. Fue posible en los dos casos.
Diferencia media de coste por núcleo:

| Componente | Alternativa menos original |
|---|---:|
| Local dentro | −2,405 |
| Continuidad interna | −0,347 |
| Transiciones que cruzan el límite | +2,961 |
| Local fuera | +2,034 |
| Continuidad exterior | +1,840 |
| Total | +4,083 |

En ambos núcleos disminuyó el coste interior y aumentó el total. Sólo en
uno aumentó el coste de los cruces: no basta con atribuirlo todo al salto
de borde. Como control se retiró el contexto exterior **sin imponer ninguna
frecuencia**, sin recalcular LPC ni cambiar las tramas. Aciertos conjuntos
sobre las mismas ocho tramas: local 6, DP completo 0, DP aislado 8.
La selección de casos y el uso de límites anotados impiden interpretar este
resultado como precisión esperada en clips nuevos.

## Reproducción

Desde la raíz, con los recursos privados de 4.3.1 presentes y un destino nuevo:

```sh
shasum -a 256 -c docs/formant_tracking_45.sha256
.venv/bin/python -B -m unittest discover -s tests -p test_formant_assignment.py
.venv/bin/python -B scripts/audit_formant_assignment.py trained_models/replay_451
```

El [script](../scripts/audit_formant_assignment.py) valida las huellas y el
panel, rechaza un destino existente y sólo produce agregados. La [lógica
de diagnóstico](../signal_lab/formant_assignment.py) no se importa desde
la aplicación ni desde 4.5. Las [pruebas](../tests/test_formant_assignment.py)
incluyen enumeración exhaustiva, empates, huecos y un desplazamiento conocido.

Próximo control sugerido: reintroducir contexto izquierdo y derecho por
separado, manteniendo los polos fijos, tanto en las pérdidas como en los
aciertos comunes. Medir en qué paso cambia la ruta antes de proponer
penalizaciones adaptativas.
