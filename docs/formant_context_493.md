# 4.9.3: cuándo perjudica reducir el peso de la medición de F3

**No sustituir indiscriminadamente los anchos de LPC-B/C por los de Burg.**
En el grupo de 4.9.2 sin candidato correcto, cambiar sólo la medición
central después de un reinicio recupera entre 11 y 16 aciertos netos. Pero
en los centros donde DP ya acierta se pierden entre 13 y 21 netos. En el
panel completo, la misma intervención da entre −5 y +8 sobre 2.880 centros.
El resultado depende de la calidad de la medición que se está debilitando.

## Diseño

[Protocolo previo](formant_context_protocol_493.md) · [Etapa anterior](formant_width_492.md).
Las mismas 24 configuraciones de /i/ sintética × 20 realizaciones de ruido
× 6 centros de transición (8 a 13). Entrada de −12 dB; se conserva el ruido
calibrado a 10 dB en la fuente de 0 dB. Burg dona anchos de F3 a LPC-B o
LPC-C, siempre dentro del mismo selector. Se mantienen las frecuencias
elegidas por programación dinámica (DP), los cortes originales, F1/F2
antes de la protección, las matrices y la regla R = limitar((ancho/5)²,
100, 14.400) en Hz². No se ajustó ni entrenó nada.

Para cada centro se recalcula el intervalo completo del receptor.
Sólo pueden cambiar anchos dentro del solapamiento de los dos intervalos
que contienen el centro. Los cuatro ensayos aislados son:

- **P0** (`initial`): primer ancho del receptor, sólo si está en el
  solapamiento. Inicializa la varianza de posición, no la frecuencia.
- **Pasado** (`past`): actualizaciones anteriores, excluye P0 y el centro.
- **Actual** (`current`): medición central, sólo si no inicializa el filtro.
- **Futuro** (`future`): actualizaciones posteriores al centro.

El inicio del solapamiento no reinicia el filtro. Las regiones vacías
cuentan como identidad. Los controles de 4.9.2 son centro incluyendo inicios
(`center`), vecinos sin centro (`neighbors`) e intervalo común (`shared`).
No sumar efectos de ensayos distintos. En cambio, sí se pueden sumar los
saldos de cohortes disjuntas dentro del mismo ensayo. Las referencias se
usan para clasificar y evaluar, nunca para elegir valores de R.

## Panel completo

Saldo de aciertos finales de F3 a ±100 Hz inclusive, respecto del mismo
receptor sin intervención. Cada fila tiene 2.880 centros. Los 65 sin
detección común con B y 67 con C se mantienen sin intervenir. Los huecos
del receptor cuentan como fallo, no como un error en Hz.

| Ruta | Original | P0 | Pasado | Actual | Futuro | Centro incl. inicios | Vecinos | Intervalo común |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4.5/B | 530 | −3 | +6 | −5 | 0 | −7 | 0 | +9 |
| 4.5/C | 519 | +10 | −4 | +8 | 0 | +20 | −7 | +3 |
| D/B | 506 | −5 | +5 | +4 | −5 | +1 | +6 | +13 |
| D/C | 510 | 0 | −11 | +5 | −12 | +8 | −19 | −1 |

Ninguna de las cuatro intervenciones aisladas mejora las cuatro rutas.
En 4.5/C, el +20 del centro incluye +8 de actualizaciones y +12 en
reinicios centrales. No equivale a sumar el ensayo P0 completo, que
también altera reinicios previos al centro. En las cuatro rutas el futuro
deja el filtro hacia delante exactamente igual. Sus cambios ocurren en la
corrección posterior: 32/32, 27/27, 35/40 y 22/34 ganancias/pérdidas,
respectivamente. Saldo nulo no significa que no haya cambios.

## Qué ocurre cuando DP acierta

Separamos las detecciones comunes en 00 (ningún banco ofrece F3 correcta),
otros fallos de DP del receptor y aciertos de DP del receptor. Sólo en esta
sección se estudia la actualización actual sin reinicios. Las tres primeras
columnas son saldos de aciertos finales; su suma da la columna Actual del
panel. El MAE es el cambio de error absoluto medio en el grupo DP correcto.

| Ruta | 00 | Otros fallos | DP correcto | Aciertos finales antes → después / DP correctos | G/P en DP correcto | ΔMAE Hz en DP correcto |
|---|---:|---:|---:|---:|---:|---:|
| 4.5/B | +14 | +2 | −21 | 328 → 307 / 475 | 0/21 | +7,98 |
| 4.5/C | +11 | +10 | −13 | 332 → 319 / 465 | 2/15 | +6,77 |
| D/B | +16 | +4 | −16 | 334 → 318 / 488 | 1/17 | +6,43 |
| D/C | +11 | +7 | −13 | 335 → 322 / 472 | 2/15 | +5,40 |

En DP correcto, R cambia en 343, 344, 364 y 361 centros, respectivamente.
El denominador incluye los reinicios sin cambio. El control sin intervención
ya pierde parte de los aciertos de DP durante el suavizado; las pérdidas
de la tabla son **adicionales respecto de ese control**, no respecto de DP.

| Ruta | Saldo en DP correcto tras filtrar | Tras corregir hacia atrás | Tras proteger la terna | Configuraciones +/=/−, panel | Réplicas +/=/−, panel |
|---|---:|---:|---:|---:|---:|
| 4.5/B | −33 | −21 | −21 | 10/5/9 | 5/6/9 |
| 4.5/C | −23 | −13 | −13 | 10/8/6 | 9/7/4 |
| D/B | −21 | −17 | −16 | 11/5/8 | 8/4/8 |
| D/C | −25 | −13 | −13 | 9/8/7 | 7/8/5 |

Son saldos acumulados frente al control en la misma etapa. En D/B,
configuración 131, réplica 20, trama 13, la protección devuelve la terna
de DP y rescata un acierto. En la trama 12 se activa al cambiar P0,
pero no rescata F3. Las columnas de dispersión se refieren al saldo final
global de la actualización actual, agrupado de dos maneras, no a ensayos
independientes.

Inspección posterior de las filas: **todas las pérdidas en DP correcto y
todas las ganancias en 00 al modificar la actualización actual coinciden
con aumentos de R**. Con la predicción previa fija, aumentar R reduce el
peso de la medición. Esto explica por qué el signo por sí solo no distingue
cuándo intervenir. Incluso cambiar sólo los vecinos produce un efecto
opuesto al del centro: en DP correcto gana +15, +14, +10 y +9, pero en 00
pierde −15, −17, −7 y −24. No se puede usar la referencia para escoger
entre ambos al procesar voz desconocida.

## Trazabilidad y reproducción

- [Centros](formant_context_frames_493.csv): 11.256 filas de detección
  común. `own_r` y `trial_r` son R central original y de Burg, no R aplicada
  en todos los modos. `*_changes` cuenta varianzas alteradas efectivamente.
  `*_guard` señala reversión conjunta. Los extremos derechos son exclusivos.
- [Resumen](formant_context_summary_493.csv): 1.568 filas. `all` mide
  detecciones comunes; `active` cuenta centros donde cambia alguna R.
  `forward`, `backward` y `final` son filtro, suavizado previo a protección
  y salida protegida. `mean_delta` es MAE intervenido menos original en Hz.
- [Panel](formant_context_panel_493.csv): 28 filas con los no intervenidos.
  Cada ensayo es local al centro; unir sus predicciones no equivale a una
  trayectoria desplegable. No sumar los cuatro contrastes como independientes.

Se cotejaron las cuatro tablas de 4.9.1 y las 17.406 filas de 4.9.2 en
que Burg dona los anchos. Se verificaron las huellas de los archivos
congelados antes y después. Dos ejecuciones produjeron archivos idénticos.
Desde la raíz con el entorno existente y directorios de salida nuevos:

```sh
set -eu
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -q
for n in 6 5; do
  dir="trained_models/replay493_$n"
  .venv/bin/python -B scripts/audit_f3_context.py "$dir" --workers "$n"
  for f in frames summary panel; do
    cmp "$dir/$f.csv" "docs/formant_context_${f}_493.csv"
  done
done
```

**Próximo control:** evaluar si la innovación normalizada previa a la
actualización, la discrepancia con vecinos y el respaldo entre órdenes LPC
distinguen mediciones correctas de erróneas sin consultar la referencia en
inferencia. Separar reinicios y actualizaciones, reservar configuraciones
completas para contrastar el diagnóstico y no tocar el seguidor todavía.
Este panel no demuestra mejoras en voz real ni en reconocimiento de palabras.
