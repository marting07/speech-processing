# 4.9.2: cuánto cambia F3 al intercambiar sólo los anchos de banda

**El ancho de F3 explica parte de la diferencia, no toda.** Con las mismas
frecuencias y cortes, recibir los anchos de Burg en el intervalo común da
entre 3 y 21 aciertos netos a LPC-B/C. En sentido inverso Burg pierde entre
28 y 37. El efecto depende de la posición: cambiar sólo la trama evaluada
ayuda en los cuatro contrastes; cambiar sólo sus vecinas perjudica el saldo
de aciertos en los cuatro. No se propone cambiar el seguidor.

## Diseño y denominadores

[Protocolo previo](formant_width_protocol_492.md) y [diagnóstico anterior](formant_regressions_491.md).
Se reconstruyeron las cuatro tablas de 4.9.1 y se exigió coincidencia
registro a registro. Sólo /i/ sintética con entrada de −12 dB: 24
configuraciones × 20 realizaciones de ruido × 6 centros en transición
(tramas 8 a 13). El ruido se calibró a 10 dB sobre la fuente de 0 dB;
no se reajustó al debilitar la entrada. No se usaron grabaciones reales.

De 2.880 centros por contraste se tomó el grupo 00: ni Burg ni la variante
ofrecen una terna admisible con F3 a ±100 Hz inclusive de la referencia.
Se requieren ambas detecciones: quedan 1.456 de 1.499 con B y 1.445 de
1.489 con C, sin rellenar 43 y 44 huecos respectivamente. En este grupo
DP siempre falla en F3: cada acierto posterior es una recuperación.
No se filtró por acierto final. La referencia sólo define el grupo y
puntúa resultados. Los contrastes comparten señales y ventanas solapadas;
no son muestras independientes ni estimaciones de precisión global.

Para cada centro se repite **todo** el intervalo original del receptor
(incluido el contexto fuera de la transición). Un hueco o un salto mayor
de 350 Hz en cualquier formante delimita los intervalos. Se conservan las
frecuencias elegidas por programación dinámica (DP), los cortes, los anchos
de F1/F2 y los parámetros del filtro. Sólo se reemplaza el ancho de F3
en la intersección de los dos intervalos que contienen el centro. Fuera
de ella se conserva el ancho original. Los extremos derechos son exclusivos.

Kalman mantiene R = limitar((ancho/5)², 100, 14.400) en Hz². En la primera
trama R inicializa la varianza de posición; en las siguientes, si la
predicción no cambia, aumentar R reduce el peso de la medición. Se repiten
el filtrado hacia delante, la corrección hacia atrás y la protección de la
terna. Cada intervención se compara con **el mismo receptor sin cambio**,
no con la trayectoria del donante. Los centros se recalculan por separado:
los resultados no forman una trayectoria única desplegable.

## Intercambio del intervalo común

Aciertos antes → después. G/P son ganancias y pérdidas pareadas frente al
control en la misma etapa. ΔMAE = error absoluto medio después menos antes,
en Hz; un valor negativo mejora. B y C representan LPC-B y LPC-C.

| Selector | Receptor ← donante | Filtro | G/P filtro | Final | G/P final | Neto final | ΔMAE final |
|---|---|---:|---:|---:|---:|---:|---:|
| 4.5 | B ← Burg | 74 → 82 | 17/9 | 98 → 112 | 27/13 | +14 | −5,32 |
| 4.5 | C ← Burg | 57 → 56 | 9/10 | 88 → 96 | 23/15 | +8 | −2,55 |
| D | B ← Burg | 71 → 79 | 17/9 | 80 → 101 | 31/10 | +21 | −5,68 |
| D | C ← Burg | 52 → 54 | 11/9 | 86 → 89 | 21/18 | +3 | −3,71 |
| 4.5 | Burg ← B | 71 → 48 | 2/25 | 126 → 89 | 10/47 | −37 | +3,58 |
| 4.5 | Burg ← C | 69 → 47 | 4/26 | 117 → 88 | 7/36 | −29 | +4,38 |
| D | Burg ← B | 74 → 50 | 2/26 | 131 → 99 | 11/43 | −32 | +3,82 |
| D | Burg ← C | 73 → 51 | 3/25 | 120 → 92 | 9/37 | −28 | +4,38 |

La tabla siguiente cuenta **cambios dentro de cada trayectoria** al pasar
del filtro a la corrección hacia atrás. Las dos últimas columnas comparan
el resultado intervenido con los desacuerdos originales de 4.9.1 en esta
cohorte: recuperar una pérdida equivale a volver a acertar donde sólo
acertaba Burg; perder una ventaja equivale a fallar donde sólo acertaba
la variante.

| Receptor | G/P atrás propio → con Burg | Pérdidas recuperadas | Ventajas perdidas |
|---|---:|---:|---:|
| 4.5/B | 45/21 → 49/19 | 12/87 | 11/59 |
| 4.5/C | 45/14 → 58/18 | 8/77 | 10/48 |
| D/B | 37/28 → 47/25 | 14/92 | 8/41 |
| D/C | 46/12 → 53/18 | 5/79 | 13/45 |

En D/B, de los 21 aciertos netos adicionales, 8 se explican por el cambio
de saldo hacia delante y 13 por la corrección hacia atrás. De las 31
ganancias brutas, 14 reparan pérdidas anteriores y 17 son aciertos donde
ambos fallaban. De las 10 pérdidas, 8 eran ventajas y 2 eran aciertos
comunes. El MAE baja de 428,14 a 422,46 Hz, pero la mediana del cambio
pareado es sólo −0,54 Hz. Burg sin intervención sigue por encima en los
cuatro contrastes. No es válido restar estos saldos del déficit global
de 4.9.1: aquí se condiciona a la falta de candidato correcto.

## Centro y contexto

Intervenciones distintas, no sumables. Se conserva el contexto original
en el ensayo de centro y el ancho central original en el de vecinos.
Si no hay vecinos comunes, el segundo ensayo es un control de identidad.

| Receptor | Centro G/P (neto) | ΔMAE Hz | Vecinos G/P (neto) | ΔMAE Hz |
|---|---:|---:|---:|---:|
| 4.5/B | 19/5 (+14) | −3,38 | 9/24 (−15) | −0,10 |
| 4.5/C | 23/2 (+21) | −2,90 | 3/20 (−17) | +1,34 |
| D/B | 22/4 (+18) | −2,97 | 10/17 (−7) | −0,94 |
| D/C | 19/2 (+17) | −3,05 | 2/26 (−24) | +0,78 |

Inspección posterior: todas las ganancias del ensayo de centro ocurren con
R mayor. También aumenta R en 1.231, 1.245, 1.209 y 1.187 centros en total,
respectivamente: la mayoría no cambia de acierto. De las ganancias, 3/19,
11/23, 3/22 y 8/19 coinciden con el inicio del intervalo, donde la pasada
hacia delante aún no puede cambiar la frecuencia. Es evidencia para
separar inicialización y actualización, no para elevar R en todas las
tramas. El grupo 00 sólo contiene mediciones centrales incorrectas.

### Dispersión del saldo final del intervalo común

Número de configuraciones (24) y de índices de réplica (20) con saldo
positivo / nulo / negativo. Son agrupaciones descriptivas del mismo panel.

| Selector y par | Variante recibe Burg: config. | Réplicas | Burg recibe variante: config. | Réplicas |
|---|---:|---:|---:|---:|
| 4.5/B | 13/7/4 | 11/4/5 | 1/8/15 | 1/5/14 |
| 4.5/C | 11/8/5 | 10/5/5 | 2/8/14 | 4/1/15 |
| D/B | 14/8/2 | 13/5/2 | 2/10/12 | 2/3/15 |
| D/C | 11/5/8 | 8/6/6 | 3/8/13 | 2/5/13 |

### Controles y reproducción

La repetición sin intercambio reproduce el filtro, el suavizado y la
salida original. F1/F2 permanecen idénticos antes de la protección.
Un solo centro (D/B, configuración 131, réplica 20, trama 12) activa la
reversión conjunta a DP en los ensayos de centro e intervalo común, que
ahí coinciden. Cambia la salida protegida de F1/F2, no el fallo de F3.
El error de F3 pasa de 247,85 Hz antes de proteger a 138,18 Hz después.
Ninguna protección cambia los conteos de aciertos.

- [Por centro](formant_width_frames_492.csv): 34.812 filas; modos
  `shared`, `center`, `neighbors`. `event` siempre compara la variante
  original contra Burg original, incluso cuando Burg es receptor.
- [Resumen](formant_width_summary_492.csv): 1.560 filas. Usar
  `factor=all` para totales, sin sumar desgloses. `backward` es la salida
  antes de la protección y `final` la protegida.
- [Flujos](formant_width_flows_492.csv): 48 filas. `own` y `trial`
  separan las pasadas. Las columnas de cambios de R, inicialización y
  F1/F2 describen la pareja y se repiten en ambos lados.

Desde la raíz, con el entorno existente y directorios de salida nuevos:

```sh
set -eu
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -q
for n in 6 5; do
  dir="trained_models/replay492_$n"
  .venv/bin/python -B scripts/audit_f3_width.py "$dir" --workers "$n"
  for f in frames summary flows; do
    cmp "$dir/$f.csv" "docs/formant_width_${f}_492.csv"
  done
done
```

Las dos ejecuciones generaron tablas idénticas byte a byte. El programa
verifica las huellas de 4.9.1 antes y después y rechaza destinos existentes.

**Siguiente control propuesto:** mantener congeladas las rutas y aislar
por separado el primer ancho del intervalo, las actualizaciones anteriores
y las posteriores al centro. Contrastar después con centros donde DP sí
acierta antes de considerar una regla adaptativa.
