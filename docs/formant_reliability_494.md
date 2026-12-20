# 4.9.4: ¿qué señales identifican una medición errónea de F3?

**Ninguno de los tres indicadores justifica modificar Kalman por sí solo.**
En las actualizaciones del contraste interno la discrepancia temporal
obtiene la mayor AUROC de los tres en cada ruta por un margen pequeño:
0,499 a 0,535, cerca del azar. Una trayectoria localmente coherente puede
seguir un polo equivocado. No se modificaron LPC-B, LPC-C, 4.5 ni D.

## Panel y definición del error

[Protocolo previo](formant_reliability_protocol_494.md) · [Resultados de 4.9.3](formant_context_493.md).
Se repitieron las 480 mezclas sintéticas de /i/ con rampa desde −12 dB y
ruido calibrado a 10 dB sobre la fuente de 0 dB. Cada configuración aporta
20 realizaciones × 6 centros de transición (tramas 8 a 13). Se separaron
16 configuraciones para exploración (longitud relativa 0,9 y 1,1) y 8 para
contraste (1,0), sin compartir configuraciones ni semillas. Cada partición
incluye los dos inicios, dos tonos y dos escalas de ancho. No son datos
inéditos: ya se habían observado en estudios previos. El contraste mide
transferencia entre estas condiciones de desarrollo, no a hablantes reales.

Error significa que la F3 elegida por programación dinámica (DP) **antes
del suavizado** se desvía más de 100 Hz de la referencia. Se incluye toda
detección del receptor, exista o no detección de Burg. No es error de
reconocimiento de palabras. Las cuatro rutas usan las mismas señales.

| Contraste | Actualizaciones | Reinicios con vecino | Aisladas | Sin detección | Total |
|---|---:|---:|---:|---:|---:|
| 4.5/B | 700 | 193 | 66 | 1 | 960 |
| 4.5/C | 698 | 193 | 67 | 2 | 960 |
| D/B | 720 | 184 | 55 | 1 | 960 |
| D/C | 726 | 182 | 50 | 2 | 960 |

## Indicadores

Los tres puntúan **riesgo**: un valor mayor debe señalar más errores.
Ninguno recibe la frecuencia verdadera, las marcas de acierto ni la
trayectoria suavizada para formar la puntuación.

1. **Innovación normalizada**: |y − predicción| / √S, con S = varianza
   predicha de posición + R. Se reconstruye la pasada hacia delante desde
   el inicio real del intervalo. No existe predicción en la primera trama.
2. **Discrepancia temporal**: |y − media de vecinos inmediatos| en Hz. No
   cruza huecos ni saltos mayores de 350 Hz en ningún formante. Usa ambos
   vecinos cuando existen y sólo uno en un extremo. Es un análisis offline.
3. **Falta de respaldo**: 3 menos la suma de votos de los otros órdenes
   entre 6, 8, 10 y 12 del mismo banco. Cada orden aporta el máximo de
   max(0, 1 − distancia en Hz / 150) entre sus polos. El soporte ya
   interviene en Consensus; no es un verificador externo de la selección.

## Discriminación de los errores

AUROC = fracción de pares error/acierto donde el error recibe mayor
riesgo, dando medio punto por empate. 0,5 equivale al azar. AP es la
precisión media ponderada por incrementos de sensibilidad en cada bloque
de empates; su referencia es la proporción de errores. El signo se mantuvo
incluso por debajo de 0,5. Se comparan las mismas actualizaciones por fila.

| Ruta | Errores | AUROC innovación | AUROC temporal | AUROC falta de respaldo | AP temporal / prevalencia |
|---|---:|---:|---:|---:|---:|
| 4.5/B | 569/700 | 0,501 | 0,501 | 0,467 | 0,817 / 0,813 |
| 4.5/C | 568/698 | 0,456 | 0,499 | 0,490 | 0,817 / 0,814 |
| D/B | 582/720 | 0,493 | 0,503 | 0,497 | 0,811 / 0,808 |
| D/C | 581/726 | 0,487 | 0,535 | 0,490 | 0,818 / 0,800 |

La AUROC temporal en exploración fue 0,547, 0,523, 0,532 y 0,530,
respectivamente. En contraste superó 0,5 en sólo 4, 4, 4 y 6 de las 8
configuraciones. Incluso en D/C osciló entre 0,416 y 0,636. En reinicios
con vecino, los intervalos entre rutas fueron 0,453–0,553 para discrepancia
y 0,397–0,416 para falta de respaldo. Esta última no mostró esa dirección
consistentemente en exploración (0,473–0,531). En tramas aisladas sólo se
puede medir falta de respaldo (0,400–0,570). No se imputaron puntuaciones.

**Comprobación descriptiva posterior, no criterio de selección:** con dos
vecinos y discrepancia ≤100 Hz todavía fallan 307/387, 293/368, 335/420
y 325/415 mediciones en contraste. En 150, 161, 170 y 181 de esos centros,
respectivamente, el error supera incluso 350 Hz. Se reproduce filtrando
`frames` por `split=contrast`, `neighbors=2`, `discrepancy<=100` y
comparando `abs(dp-target_hz)`. Esto demuestra que la coherencia inmediata
no garantiza exactitud, pero no identifica por sí sola el origen del error.

## Alertas y consecuencias

El corte por indicador, ruta y estrato es el percentil 75 de exploración
(rango techo de 0,75 n, desde 1). Se incluyen empates y no se recalibra en
contraste. Para discrepancia temporal, las falsas alarmas son aciertos DP
señalados, no necesariamente pérdidas tras suavizar.

| Ruta | Corte Hz | Errores señalados | Falsas alarmas | Precisión de alerta | G/P de 4.9.3 señaladas | G/P disponibles |
|---|---:|---:|---:|---:|---:|---:|
| 4.5/B | 108,97 | 144/569 | 24/131 | 85,7 % | 5/2 | 8/7 |
| 4.5/C | 105,31 | 149/568 | 29/130 | 83,7 % | 7/3 | 12/3 |
| D/B | 101,51 | 149/582 | 26/138 | 85,1 % | 5/2 | 11/7 |
| D/C | 97,79 | 158/581 | 29/145 | 84,5 % | 5/4 | 11/7 |

Las dos últimas columnas sólo usan detecciones comunes con Burg. G/P son
ganancias/pérdidas **ya observadas** al intercambiar el ancho central en
4.9.3, no cambios realizados aquí. En D/C se señalan 5 ganancias y 4
pérdidas, pero se dejan fuera 6 ganancias y 3 pérdidas. En exploración,
los balances señalados de discrepancia fueron 0, 0, −2 y +4. No se puede
interpretar el saldo favorable de contraste como un filtro ya validado.
Las intervenciones eran locales al centro, no una trayectoria única.

## Archivos y controles

- [Por centro](formant_reliability_frames_494.csv): 11.496 detecciones de
  las 11.520 comparaciones. `center_delta` sólo existe con Burg; +1, −1 y 0
  significan recuperación, pérdida y mismo acierto/fallo. `stop` es exclusivo.
- [Cobertura](formant_reliability_coverage_494.csv): huecos y estratos por ruta.
- [Resultados](formant_reliability_summary_494.csv): 48 filas. `tp` son errores
  señalados; `fp` son falsas alarmas; `fpr` se divide entre los aciertos DP.
- [Por configuración](formant_reliability_configs_494.csv): 576 filas. Sin
  ambas clases se omiten AUROC y AP. No sumar estratos, rutas o indicadores
  como si fueran muestras independientes.

Se cotejaron las tablas de 4.9.1 y las 11.256 detecciones comunes de 4.9.3,
y se contrastaron las 48 AUROC agregadas con el conteo directo de pares.
Dos ejecuciones produjeron tablas idénticas byte a byte. Desde la raíz con
el entorno existente y directorios nuevos:

```sh
set -eu
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -q
for n in 6 5; do
  dir="trained_models/replay494_$n"
  .venv/bin/python -B scripts/audit_f3_reliability.py "$dir" --workers "$n"
  for f in frames coverage summary configs; do
    cmp "$dir/$f.csv" "docs/formant_reliability_${f}_494.csv"
  done
done
```

**Siguiente control propuesto:** en errores grandes con continuidad aparente,
separar falta de candidato correcto de selección de un candidato incorrecto.
Medir persistencia y dirección del desvío, disponibilidad de alternativas
y coste de DP respecto de la alternativa correcta cuando exista. Usar la
referencia sólo en la auditoría. Así se decide si investigar el banco LPC o
la selección de trayectorias antes de diseñar otro ajuste de Kalman.
