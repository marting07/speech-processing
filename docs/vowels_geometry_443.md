# 4.4.3: geometría temporal de la puntuación de E

**No conviene sustituir el ganador de E por el pico anterior.** En el
panel inicial se recuperaría un «uno» sin pérdidas, pero en el de cinco
vocales se perderían cuatro aciertos sin recuperar ninguno. No se modificó
E ni se añadió una regla de selección.

[Protocolo](vowels_protocol_443.md) · [Tabla principal](vowels_geometry_443.csv) ·
[Controles exploratorios](vowels_sensitivity_443.csv)

## Comparación principal

Se reprodujeron los centros de 4.4, la cobertura de 4.4.1 y, por separado,
las tablas de [4.4.2](vowels_disjoint_442.md). Se verificaron 292 y 457
puntuaciones admisibles, respectivamente. El primer panel tiene 30 clips,
5 sin consenso. El segundo tiene 60, 8 sin consenso y 2 omisiones con
referencia. Esas omisiones siguen siendo fallos de E (46/52), pero no
tienen trayectoria para comparar. Los resultados de E no se recalibraron.

La [geometría](../signal_lab/vowel_geometry.py) solo recibe pares de
centro y puntuación. Se separan los huecos de la rejilla. En el tramo
contiguo del ganador, **inicio** significa que no hay un paso previo
observable; **subida**, que se llega al ganador sin descensos; **valle**,
que antes del ganador hay otro máximo separado por una caída. Se cuentan
mesetas una sola vez. La clasificación no necesita la vocal ni sus límites.
El [auditor](../scripts/audit_vowel_geometry.py) cruza después los resultados
con las marcas visuales. Se conserva el criterio de centro en [inicio, fin).

| Panel y resultado con ventana | Clips | Inicio | Subida | Valle previo | Ganador de borde |
|---|---:|---:|---:|---:|---:|
| «uno», acierto | 16 | 3 | 13 | 0 | 3 |
| «uno», fallo | 9 | 1 | 7 | 1 | 2 |
| Cinco vocales, acierto | 46 | 8 | 34 | 4 | 11 |
| Cinco vocales, fallo | 4 | 1 | 3 | 0 | 1 |

Los tres tipos suman los clips; el borde es un atributo adicional. Un
máximo de borde no permite inferir qué ocurriría más allá de los candidatos
admisibles. En los dos paneles las subidas son frecuentes tanto en aciertos
como en fallos. De los ocho fallos tardíos de «uno», siete son subidas.
En cinco vocales hay tres tardíos (dos subidas y un inicio). En cada
panel se observa también una anticipación.

De los tres casos sin solapamiento, el salto hacia /o/ en «uno» es el
único con pico previo: separación 90 ms, caída 2,176 dB y margen del
ganador de 0,224 dB. Los otros dos, «uno» hacia /n/ y «canción», son
subidas. En los cuatro aciertos con pico previo del segundo panel, las
medianas son 60 ms, 0,157 dB y 0,868 dB. Una sola caída en los fallos
no permite establecer un umbral de profundidad.

## Pendientes

Medianas de 10 log10(S siguiente/S actual), en dB por paso de 10 ms;
entre paréntesis, clips con ese vecino. Se mide el paso hacia el ganador
y el que sale de él. Un vecino no observado no aporta un cero.

| Panel | Entrada, aciertos | Entrada, fallos | Salida, aciertos | Salida, fallos |
|---|---:|---:|---:|---:|
| «uno» | +0,165 (13) | +0,107 (8) | −0,117 (16) | −0,107 (8) |
| Cinco vocales | +0,171 (38) | +0,032 (3) | −0,150 (43) | −0,131 (3) |

## Controles y límites

Ambas lecturas individuales reproducen el mismo balance de una recuperación
en el primer panel y cuatro pérdidas en el segundo al considerar el pico
previo. No son observaciones independientes adicionales. Dos comprobaciones
se añadieron después de la comparación principal:

- Si solo se consideran picos previos internos, queda una recuperación y
  dos pérdidas. Si también se exige un ganador interno, queda una pérdida
  y ninguna recuperación. El ganador del salto hacia /o/ está en un borde.
- En «uno», 6/8 pendientes de entrada y 8/8 de salida de los fallos están
  dentro del intervalo mínimo-máximo de los aciertos. En cinco vocales
  son 3/3 y 3/3. Una mediana menor no implica separación.

En la tabla principal, miss incluye early y late; disjoint es un
subconjunto, no otro conjunto de voces. Los campos peaks, edge_peaks y
valleys suman eventos de **todos** los tramos, incluso posteriores al
ganador; valley cuenta clips con valle **antes** del ganador en su tramo.
Los campos con sufijo _n indican el denominador de cada mediana.

Estas grabaciones de desarrollo y las referencias visuales de agentes
ya motivaron el análisis. No miden reconocimiento de palabras ni validan
un método en voces nuevas. El siguiente control útil sería descomponer
las subidas en energía transformada, periodicidad y prioridad temporal,
comparando aciertos y fallos tardíos con igual número de pasos observados.

## Reproducción

Requiere el corpus local y los cierres privados previos. Usar destinos nuevos
e ignorados. No publicar records.csv (una fila por clip y hoja) ni paths.csv
(una fila por candidato, sin duplicar por lector).

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
PY=.venv/bin/python
N=trained_models/private_vowels_443
mkdir -p "$N"
export MPLCONFIGDIR="$PWD/$N/mpl"
shasum -a 256 -c docs/vowels_e_441.sha256
"$PY" -B scripts/audit_vowel_disjoint.py "$N/verify442"
diff -qr trained_models/private_vowels_442/final "$N/verify442"
"$PY" -B scripts/audit_vowel_geometry.py "$N/verify443"
cmp "$N/verify443/summary.csv" docs/vowels_geometry_443.csv
cmp "$N/verify443/sensitivity.csv" docs/vowels_sensitivity_443.csv
"$PY" -B -m unittest discover -s tests -p test_vowel_geometry.py
```
