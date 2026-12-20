# 4.4.6: ventanas cortas al final del núcleo de /u/

**Las ventanas de 10 ms ofrecen más observaciones con control interior,
pero ninguna duración distingue de forma consistente el límite en ambos
paneles.** No se cambió E, su ventana de 70 ms ni la aplicación.

[Protocolo](vowels_protocol_446.md) · [Cobertura](uno_short_coverage_446.csv) ·
[Métricas](uno_short_metrics_446.csv) · [Cálculo](../signal_lab/uno_short.py)

## Qué se comparó

Se reprodujeron las tablas de [4.4.5](uno_boundary_445.md). Se conservaron
los dos paneles de desarrollo de «uno», sin seleccionar por acierto de E.
Hay consenso visual de /u/ en 25 de 30 y 8 de 12 grabaciones. No se exige
que ambos lectores sitúen la salida en el mismo paso de 10 ms: ahora se
excluye el intervalo entre sus dos finales, sin incorporar ese audio a
ninguna ventana.

La ventana I termina en el primer final anotado y P empieza en el último.
Si cabe, una ventana anterior A permite medir la variación normal dentro
del núcleo. A e I quedan totalmente dentro del intervalo común. Los dos
saltos A→I e I→P tienen la misma separación entre centros y no hay
solapamiento de muestras. P no equivale a /n/. Estos cálculos requieren
marcas y no son por sí mismos un detector automático.

## Resultado principal

El cambio espectral D es la mitad de la suma de diferencias absolutas
entre 16 proporciones de potencia, de 0 a 1. El exceso es D(I,P) − D(A,I)
por clip. Positivo significa más cambio en la frontera que en el interior.
Las medianas se calculan **después** de restar por clip.

| Panel | ms | Pares I,P | Ternas A,I,P | Exceso mediano | Positivo | Exceso en ternas comunes |
|---|---:|---:|---:|---:|---:|---:|
| Inicial | 10 | 25 | 18 | +0,0335 | 12/18 | −0,0453 |
| Inicial | 15 | 24 | 6 | −0,0076 | 3/6 | −0,1026 |
| Inicial | 20 | 23 | 3 | −0,0967 | 1/3 | −0,0967 |
| Cinco vocales, /u/ | 10 | 8 | 7 | −0,0021 | 3/7 | +0,0025 |
| Cinco vocales, /u/ | 15 | 8 | 7 | +0,0224 | 6/7 | +0,0397 |
| Cinco vocales, /u/ | 20 | 8 | 5 | +0,0246 | 4/5 | +0,0246 |

Solo 3 y 5 clips, respectivamente, admiten ternas en las tres duraciones.
En el primer panel incluso cambia el signo de la mediana de 10 ms al
limitarse a esos tres clips. Los núcleos más largos tienen más posibilidades
de entrar en esa comparación. Tampoco se debe interpretar 6/7 a 15 ms como
una tasa de detección. En el primer panel esa duración da 3/6. Con las
hojas individuales del segundo panel da 4/7 y 5/8; no son voces adicionales.

## Energía y periodicidad

Medianas de P respecto a I sobre los **mismos pares** en las tres duraciones:
23 grabaciones iniciales y 8 del otro panel. Se elimina la media de cada
ventana. La energía es 10 log10(potencia P / potencia I). La periodicidad
es la diferencia de máximos de autocorrelación normalizada, no una
frecuencia. Son cambios entre ventanas, no pendientes por 10 ms.

| Panel | ms | Energía (dB) | Periodicidad |
|---|---:|---:|---:|
| Inicial | 10 | −0,336 | −0,0069 |
| Inicial | 15 | −0,252 | −0,0027 |
| Inicial | 20 | −0,343 | −0,0031 |
| Cinco vocales, /u/ | 10 | −2,063 | −0,0199 |
| Cinco vocales, /u/ | 15 | −1,582 | −0,0146 |
| Cinco vocales, /u/ | 20 | −1,160 | −0,0222 |

Las medianas bajan en ambos paneles, pero una caída no es específica del
límite. Por ejemplo, en las cinco ternas de 20 ms del segundo panel, la
mediana del contraste de energía respecto al cambio interior es +1,077 dB.
La comparación de periodicidad usa retardos 16 a 40 a 8 kHz en las tres
duraciones. Con 80 muestras solo caben dos periodos de 40. El índice puede
reflejar armónicos y no cubre directamente fundamentales menores de 200 Hz.
La FFT propia con relleno a 256 puntos iguala las bandas de análisis, no
la resolución física de las ventanas.

En el CSV, pair informa el cambio I→P y triple el contraste con A→I.
available usa todos los clips válidos de esa duración; common conserva
la intersección de clips por panel, hoja, métrica y tipo de comparación.
Las columnas de signos cuentan el contraste (tolerancia 1e−12). No se
imputan silencios ni periodos no medibles.

## Reproducción

Usar los cierres privados previos y el corpus local. El [auditor](../scripts/audit_uno_short.py)
rechaza carpetas existentes. Los CSV publicados contienen solo agregados.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
PY=.venv/bin/python
X=trained_models/private_vowels_446
mkdir -p "$X"
export MPLCONFIGDIR="$PWD/$X/mpl"
shasum -a 256 -c docs/vowels_e_441.sha256
"$PY" -B scripts/audit_uno_boundary.py "$X/replay445"
diff -qr trained_models/private_vowels_445/final "$X/replay445"
"$PY" -B scripts/audit_uno_short.py "$X/counts" --coverage-only
cat "$X/counts/coverage.csv"
"$PY" -B scripts/audit_uno_short.py "$X/check"
cmp "$X/check/coverage.csv" docs/uno_short_coverage_446.csv
cmp "$X/check/metrics.csv" docs/uno_short_metrics_446.csv
"$PY" -B -m unittest discover -s tests -p test_uno_short.py
```
