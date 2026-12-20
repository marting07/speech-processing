# 4.4.4: qué impulsa las subidas de E

**En «uno», la energía transformada creció menos en los errores tardíos
que en los aciertos de igual duración.** La diferencia media fue de
−0,099 dB por paso. La periodicidad ponderada no mostró una dirección
estable entre lectores. La prioridad temporal resta lo mismo en cada
paso, por construcción. No se cambió E ni se definió un nuevo umbral.

[Protocolo](vowels_protocol_444.md) · [Medias y diferencias](vowels_slopes_444.csv) ·
[Desglose por duración](vowels_slope_lengths_444.csv)

## Método

El [cálculo](../signal_lab/vowel_slopes.py) usa los factores congelados de
[4.4.1](vowels_e_441.md) sin conocer la palabra ni las marcas. Para las
cinco tramas de una ventana, con energía e, periodicidad p y exponente α
de E, se tiene:

    A = media(e^α)                       energía transformada
    P = suma(e^α · p) / suma(e^α)        periodicidad ponderada
    T = 2^(−d/100)                       prioridad, d en ms
    S = A · P · T
    ΔX = 10 log10(X nuevo / X anterior)
    ΔS = ΔA + ΔP + ΔT

La prioridad aporta −0,30103 dB cada 10 ms, no cero. Su **diferencia**
entre grupos es cero. No es una medida de presión sonora. A y P comparten
pesos de energía; la suma es una identidad, no una prueba de causalidad.

El [auditor](../scripts/audit_vowel_slopes.py) reprodujo los centros de
los seis métodos y las trayectorias y etiquetas de [4.4.3](vowels_geometry_443.md).
De 749 ventanas admisibles en 90 clips se obtuvieron 663 pasos contiguos.
Se verificó cada suma y la media de cada subida contra la razón entre
sus extremos. No hay pasos entre tramos ni relleno de ventanas ausentes.

Se compara solo la categoría de subida continua hasta el máximo ganador.
En «uno» entran 13 de 16 aciertos y 7 de 8 tardíos; el salto hacia /o/
tiene un valle y queda fuera. En cinco vocales entran 34 de 46 aciertos y
2 de 3 tardíos; el otro tardío no tiene paso previo. No se mezclan errores
tempranos, omisiones ni casos sin consenso.

## Duración exacta

Cada clip aporta su media en dB por paso de 10 ms. Se comparan únicamente
duraciones con ambos resultados dentro del mismo panel. Para resumir se
pondera la media de cada grupo por el número de tardíos de esa duración.
No son parejas uno a uno ni se equiparan hablante y palabra.

| Panel | Pasos | Aciertos | Tardíos | Energía: acierto / tardío | Periodicidad: acierto / tardío | Total: acierto / tardío |
|---|---:|---:|---:|---:|---:|---:|
| «uno» | 1 | 7 | 1 | 0,304 / 0,174 | 0,175 / 0,163 | 0,178 / 0,035 |
| «uno» | 2 | 3 | 3 | 0,549 / 0,466 | 0,138 / 0,119 | 0,386 / 0,284 |
| «uno» | 4 | 1 | 1 | 0,426 / 0,312 | 0,161 / 0,326 | 0,287 / 0,337 |
| «uno» | Ponderado | 11 | 5 | 0,476 / 0,377 | 0,150 / 0,169 | 0,325 / 0,245 |
| Cinco vocales | 1 | 12 | 1 | 0,420 / −0,035 | 0,161 / 0,367 | 0,281 / 0,032 |

En «uno» se excluyen dos tardíos de 5 y 7 pasos y dos aciertos de 3.
En cinco vocales faltan aciertos de 6 pasos para comparar el otro tardío
y faltan tardíos de 2 a 5 pasos para 22 aciertos. Las filas sin contraparte
se conservan en el CSV por duración. El único tardío comparable de este
panel sube pese a perder energía porque gana periodicidad. No se puede
generalizar ese comportamiento a las cinco vocales.

En «uno» el signo de la diferencia energética se conserva en ambas hojas
individuales (−0,059 y −0,088 dB/paso). El de la periodicidad cambia
(−0,012 y +0,004; consenso +0,019). El contraste de cuatro pasos tiene un
solo clip por grupo y explica por qué la pendiente total no siempre es
menor en los tardíos. Las hojas no son nuevas observaciones independientes.

## Último paso

El control usa solo los últimos 10 ms de cada subida, sin exigir que las
historias completas duren igual. Diferencias = tardíos menos aciertos.

| Panel | Aciertos / tardíos | Energía | Periodicidad | Total | Tardíos dentro del rango de energía de los aciertos |
|---|---:|---:|---:|---:|---:|
| «uno» | 13 / 7 | −0,066 | +0,018 | −0,048 | 7/7 |
| Cinco vocales | 34 / 2 | −0,200 | +0,029 | −0,171 | 1/2 |

El solapamiento impide usar la diferencia media como regla de separación.
En los CSV, exact es la comparación por duración y last el control.
Los campos within cuentan tardíos dentro del mínimo y máximo de los
aciertos del mismo grupo, sin redondear. Un solo acierto da un rango puntual.

No se ha demostrado que una pendiente identifique una transición fonética.
Para comprobarlo, el siguiente control sería distinguir, con las marcas ya
disponibles, los pasos que cruzan el final de /u/ de los que permanecen
dentro de /u/. Primero habría que contar cuántos pasos de cada clase tienen
acuerdo de ambos lectores. No ajustar E con estos datos de desarrollo.

## Reproducción

Requiere MSWC de desarrollo y los cierres locales hasta 4.4.3. Usar un
destino nuevo. El archivo steps.csv es privado; contiene una fila por
paso, no por lector.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
PY=.venv/bin/python
O=trained_models/private_vowels_444
mkdir -p "$O"
export MPLCONFIGDIR="$PWD/$O/mpl"
shasum -a 256 -c docs/vowels_e_441.sha256
"$PY" -B scripts/audit_vowel_slopes.py "$O/check"
cmp "$O/check/summary.csv" docs/vowels_slopes_444.csv
cmp "$O/check/strata.csv" docs/vowels_slope_lengths_444.csv
"$PY" -B -m unittest discover -s tests -p test_vowel_slopes.py
```
