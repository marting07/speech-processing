# 4.4.5: ¿la pendiente de E identifica el final de /u/?

**La pendiente disminuyó al salir del núcleo anotado en los 16 pares del
primer panel, pero también disminuía antes de salir en 9 de 10 casos con
historia suficiente.** No hay base para usar esa disminución por sí sola
como detector de la frontera. No se modificó E ni se ajustaron umbrales.

[Protocolo](vowels_protocol_445.md) · [Cobertura](uno_boundary_coverage_445.csv) ·
[Pendientes](uno_boundary_slopes_445.csv) · [Control exploratorio](uno_boundary_control_445.csv)

## Cobertura antes de comparar

Se reprodujeron los archivos de [4.4.4](vowels_slopes_444.md) sin cambios.
De los 663 pasos originales se usaron los 356 de «uno», sin seleccionar
por acierto ni por posición respecto al ganador. Se mantienen separados
los 30 «uno» iniciales y los 12 del panel de cinco vocales.

| Panel | Clips | Con consenso | Pasos interiores (clips) | Cruces de la intersección | Cruces compartidos con paso previo |
|---|---:|---:|---:|---:|---:|
| Inicial | 30 | 25 | 52 (24) | 23 | 16 |
| Cinco vocales, solo /u/ | 12 | 8 | 20 (8) | 8 | 3 |

El [clasificador de pasos](../signal_lab/uno_boundary.py) exige intervalos
con IoU ≥ 0,5 y la misma clase para ambos lectores. Para [a,b), los centros
t y t+10 ms están dentro si a ≤ t y t+10 < b. Cruzan si a ≤ t < b ≤ t+10.
El final de la intersección corresponde al final más temprano: usarlo solo
habría añadido 7 y 5 cruces no compartidos. No se interpolan saltos.

Los centros no representan segmentos de audio disjuntos. Cada ventana
dura 70 ms y comparte 60 ms con la siguiente. Ninguno de los 72 pasos
interiores compartidos tiene las dos ventanas completas dentro del núcleo.
De los 16 cruces iniciales, 15 tienen también marca de consenso de /n/;
ningún centro final de esos 15 cae en ella. El otro panel no anota /n/.
Esto mide la salida del núcleo visual de /u/, no una transición /u/→/n/
confirmada ni el fin articulatorio exacto de la vocal.

## Comparación por grabación

En cada clip se compara el paso de cruce con el inmediatamente anterior.
Pendiente = 10 log10(S siguiente / S anterior), en dB por 10 ms.
La diferencia es cruce menos interior; una diferencia negativa significa
que la pendiente bajó, no necesariamente que la puntuación cayó.

| Panel y componente | Interior | Cruce | Diferencia media | Mediana de diferencias | Disminuye |
|---|---:|---:|---:|---:|---:|
| Inicial, energía transformada | +0,086 | −0,051 | −0,137 | −0,087 | 15/16 |
| Inicial, periodicidad ponderada | +0,087 | +0,014 | −0,073 | −0,050 | 15/16 |
| Inicial, prioridad temporal | −0,301 | −0,301 | 0 | 0 | 0/16 |
| Inicial, total | −0,128 | −0,338 | −0,210 | −0,191 | 16/16 |
| Cinco vocales, energía transformada | +0,076 | +0,035 | −0,040 | −0,091 | 2/3 |
| Cinco vocales, periodicidad ponderada | +0,089 | +0,007 | −0,082 | −0,057 | 3/3 |
| Cinco vocales, prioridad temporal | −0,301 | −0,301 | 0 | 0 | 0/3 |
| Cinco vocales, total | −0,136 | −0,259 | −0,123 | −0,170 | 2/3 |

En el primer panel la puntuación total cayó durante el cruce en **12/16**,
no en 16/16. La prioridad resta lo mismo en cada paso. Energía y periodicidad
comparten pesos, no son causas independientes. Al comparar el cruce con la
media de todos los pasos interiores de cada clip, la pendiente total fue
menor en 16/16 y 2/3, respectivamente. Con cada hoja individual y el control
adyacente fue menor en 24/25 y 22/25 del primer panel, y en 6/8 para cada
lector del segundo. No se suman hojas como si fueran más grabaciones.

## Control exploratorio

Tras observar los 16/16 se añadió un control no previsto en el protocolo.
En clips con cuatro centros contiguos se comparan tres pendientes: dos
interiores (I1, I2) y la de cruce (C). Se pregunta si la pendiente baja
más en el cruce (C − I2) que un paso antes (I2 − I1).

| Panel | Pares | Baja ya dentro | Cambio interior medio | Cambio al cruzar | Baja más al cruzar |
|---|---:|---:|---:|---:|---:|
| Inicial | 10 | 9/10 | −0,212 | −0,153 | 3/10 |
| Cinco vocales | 2 | 2/2 | −0,277 | −0,201 | 0/2 |

En el CSV de control, interior y crossing son los **cambios** de pendiente
y mean_delta es su diferencia. Las columnas negative_inside y
negative_crossing cuentan valores negativos de cada lado; lower cuenta
diferencias negativas. Las magnitudes menores de 1e-12 se tratan como
cero al contar signos. Sin pares, las estimaciones se dejan vacías.

Los controles tienen menos clips y favorecen núcleos con más pasos
observables. Estos resultados son descriptivos, con anotaciones visuales
de agentes y datos de desarrollo ya examinados. Antes de cambiar E conviene
comprobar si hay tramas acústicas más cortas enteramente interiores y
posteriores al núcleo, sin forzar una etiqueta de nasal.

## Reproducción

El [auditor](../scripts/audit_uno_boundary.py) verifica el cierre de E,
las cohortes, las marcas y la huella de los pasos de 4.4.4. Requiere el
corpus de desarrollo y los artefactos privados existentes. Usar destinos
nuevos; counts.csv contiene recuentos por grabación y queda en privado.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
PY=.venv/bin/python
Y=trained_models/private_vowels_445
mkdir -p "$Y"
export MPLCONFIGDIR="$PWD/$Y/mpl"
shasum -a 256 -c docs/vowels_e_441.sha256
"$PY" -B scripts/audit_vowel_slopes.py "$Y/replay444"
diff -qr trained_models/private_vowels_444/run "$Y/replay444"
"$PY" -B scripts/audit_uno_boundary.py "$Y/coverage_check" --coverage-only
cat "$Y/coverage_check/coverage.csv"
"$PY" -B scripts/audit_uno_boundary.py "$Y/check"
for name in coverage slopes control; do
  cmp "$Y/check/$name.csv" "docs/uno_boundary_${name}_445.csv"
done
"$PY" -B -m unittest discover -s tests -p test_uno_boundary.py
```
