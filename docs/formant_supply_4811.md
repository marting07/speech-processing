# 4.8.11: dónde se pierde F3 en la transición de /i/ a 10 dB

**En 2.043 de las 3.335 ausencias (61,26 %) no existe una raíz estable a
±100 Hz de F3 en ninguno de los cuatro órdenes. En 1.279 (38,35 %) sí hay
raíces cercanas, pero todas superan los 600 Hz de ancho.** Sólo 13 (0,39 %)
se explican por la posición de F3 dentro de la terna. En este panel no
conviene empezar modificando el soporte espectral ni la separación.

## Qué se midió

[Protocolo previo](formant_supply_protocol_4811.md) y [panel de origen](formant_noise_4810.md).
Se reconstruyeron las 960 mezclas sintéticas de 48 señales de /i/ con 20
realizaciones de ruido a 10 dB, sin recortar picos. La señal pasa por el
banco congelado de Burg (8 kHz, preénfasis 0,97, Hamming 30 ms, paso
10 ms). Se comprueba la reproducción de las cinco tablas de 4.8.10 y se
reconstruye por separado el banco sin referencias. Sólo después se evalúa
la cercanía a la F3 sintética en el centro de cada trama.

El banco es común a 4.5 y D. Se cuentan **5.760 observaciones**, no
11.520: una por configuración, réplica y posición. F3 disponible significa
que el tercer polo de alguna terna admitida está a ≤100 Hz de la referencia.
No exige que F1 ni F2 sean correctas, ni que el seguidor elija la terna.

- **2.393 con F3 disponible** (41,55 %).
- **3.335 con ternas pero sin F3 disponible**, objeto del diagnóstico.
- **32 sin terna**. Todas pasan la periodicidad. En 14 no hay raíz cercana,
  en otras 14 las cercanas son demasiado anchas y en cuatro hay un candidato
  cercano admitido pero no se forma ninguna terna. No se incluyen arriba.

## Primera barrera en las 3.335 ausencias

Por cada orden se toman las raíces con parte imaginaria > 10⁻⁷ y módulo
menor que uno. Para z se calcula f = Fs·arg(z)/(2π) y B = −Fs·ln(|z|)/π.
Se identifica la primera etapa donde ya no queda ningún candidato cercano,
no el primer rechazo de un polo individual. Para la unión se hace lo mismo
con todos los órdenes juntos.

| Barrera en la unión | Observaciones | Aciertos finales 4.5 | Aciertos finales D |
|---|---:|---:|---:|
| Sin raíz estable cercana | 2.043 | 172 | 166 |
| Fuera de 100 a 3.750 Hz | 0 | 0 | 0 |
| Ancho >600 Hz | 1.279 | 180 | 182 |
| Ancho <10 Hz o rechazos mixtos de ancho | 0 | 0 | 0 |
| Pico en ±180 Hz inferior a −45 dB respecto del máximo | 0 | 0 | 0 |
| Admitido pero no elegible para F3 | 13 | 0 | 0 |
| **Total** | **3.335** | **352** | **348** |

No hubo polinomios sin resolver. En los 2.043 casos sin raíz cercana, la
mediana de la distancia al polo estable más próximo fue **164,35 Hz**.
Esto no demuestra que el mismo polo se haya desplazado esa distancia desde
la señal limpia. En los 1.279 casos de ancho excesivo, la mediana del menor
ancho cercano fue **790,29 Hz**. Son distancias y anchos observados, no
nuevos umbrales.

En los 13 bloqueos hay un polo cercano admitido, pero no dos polos menores
que permitan colocarlo en tercera posición respetando ≥180 Hz entre vecinos.
Las penalizaciones blandas de Consensus no intervienen aquí. Los aciertos
finales son posibles por el suavizado, aunque no hubiera F3 correcta en las
ternas locales. Ambas rutas aciertan en 305 observaciones, sólo 4.5 en 47
y sólo D en 43. No se estimó el efecto de retirar filtros.

## Comparación por orden

Las tres primeras columnas numéricas se restringen a las **3.335 ausencias
de la unión**. Las dos últimas se calculan sobre **las 5.760 observaciones**.
El orden identifica al tercer polo; los dos inferiores pueden proceder de
otros órdenes. No es un ensayo de cuatro seguidores de orden fijo.

| Orden | Sin raíz cercana | Ancho excesivo | Bloqueo | F3 disponible | Sólo ese orden |
|---|---:|---:|---:|---:|---:|
| 6 | 2.847 | 487 | 1 | 168 (2,92 %) | 31 |
| 8 | 2.944 | 389 | 2 | 662 (11,49 %) | 230 |
| 10 | 2.981 | 348 | 6 | 1.229 (21,34 %) | 507 |
| 12 | 3.065 | 259 | 11 | 1.521 (26,41 %) | 750 |
| Unión | 2.043 | 1.279 | 13 | 2.393 (41,55 %) | 1.518 con un único orden |

Los órdenes se solapan: 1.518 observaciones tienen cobertura de un orden,
614 de dos, 210 de tres y 51 de cuatro. **En 872 observaciones F3 está
disponible gracias a un orden distinto de 12 y no al 12**. No es una
ganancia de 872 aciertos. Tampoco se debe clasificar la calidad de un orden
sólo con las 3.335 ausencias: esa selección excluye por construcción todas
las observaciones en que ese orden aportó F3.

## Tiempo y repetibilidad

Cada posición incluye 960 mezclas. Se indica el inicio de ventana en ms
desde el comienzo vocálico, no el centro de la ventana.

| Trama | Inicio (ms) | Sin raíz | Ancho | Bloqueo | Huecos | Disponible |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 0 | 368 | 221 | 2 | 7 | 362 |
| 9 | 10 | 343 | 207 | 5 | 11 | 394 |
| 10 | 20 | 350 | 232 | 3 | 3 | 372 |
| 11 | 30 | 336 | 213 | 1 | 4 | 406 |
| 12 | 40 | 329 | 210 | 0 | 1 | 420 |
| 13 | 50 | 317 | 196 | 2 | 6 | 439 |

La disponibilidad pasa de 362/960 a 439/960 entre extremos, sin aumentar
de forma monótona. En cada réplica hubo entre 153 y 176 ausencias con
terna sobre 288 posiciones. En las 20 predominó la falta de raíz cercana
(86 a 114) sobre el ancho excesivo (52 a 77).

En 219/288 posiciones hubo ausencia con terna en al menos 10/20 réplicas.
En 59/288 se repitió tanto la falta de raíz cercana; en ninguna se repitió
tanto el exceso de ancho ni el bloqueo. Sin embargo, **284/288 posiciones
presentaron al menos una vez cada una de las dos barreras principales** en
réplicas distintas. No son dos poblaciones fijas. Las ventanas se solapan y
se reutilizan las mismas fuentes. Estos datos no miden voz real ni precisión
de reconocimiento de palabras.

## Reproducción

Ejecutar desde la raíz con rutas de salida nuevas:

```sh
set -eu
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -q
for n in 6 5; do
  dir="trained_models/replay4811_$n"
  .venv/bin/python -B scripts/audit_f3_supply.py "$dir" --workers "$n"
  for f in observations summary barriers recurrence draws; do
    cmp "$dir/$f.csv" "docs/formant_supply_${f}_4811.csv"
  done
done
```

- [Observaciones](formant_supply_observations_4811.csv): una por clave.
  `gap` describe el hueco global; `stage_*` describe la primera barrera
  para F3. Distancias y anchos en Hz, vacíos cuando no corresponde.
- [Resumen](formant_supply_summary_4811.csv): por grupo, posición y orden.
  `exclusive` en la unión cuenta tramas donde sólo un orden ofrece F3.
- [Barreras](formant_supply_barriers_4811.csv): medianas y aciertos finales
  en subconjuntos no vacíos.
- [Recurrencia](formant_supply_recurrence_4811.csv) y [réplicas](formant_supply_draws_4811.csv):
  `n` cuenta sólo ausencias con terna. En recurrencia, n + gaps + covered = 20.

**Siguiente prueba propuesta:** comparar las raíces de cada mezcla con las
de su señal limpia en las 2.043 ausencias. Separar cambios de frecuencia
de desaparición de pares complejos y correspondencias ambiguas, y comprobar
si las 59 posiciones recurrentes comparten un patrón. No ampliar la
tolerancia de evaluación ni cambiar los costes para resolver este diagnóstico.
