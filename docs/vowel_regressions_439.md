# 4.3.9: anticipaciones de «tres» y «vida»

**En las cuatro pérdidas, la compresión de energía permitió que la prioridad
temporal inclinara la decisión hacia una ventana anterior al núcleo.**
La ventana anticipada seguía teniendo menor puntuación acústica que la de B
y que la mejor ventana interior de cada variante. Había candidatas admisibles:
no fue un problema de cobertura. No se modifican B, B2, B3 ni la aplicación.

## Alcance

Se verificaron el [panel y los localizadores](vowels_437.sha256), los dos
lectores cerrados y los 60 tríos de centros de [4.3.8](vowels_blind_438.md).
Se analizaron los 20 clips con consenso de los 24 de «tres» y «vida».
Para ambas variantes, las mismas cuatro grabaciones pasaron de acierto a
fallo, 15 conservaron el acierto y una de «vida» pasó de fallo a acierto.
La recuperación se conserva en el detalle pero no se mezcla con los controles.
No se suman las dos variantes como ocho regresiones independientes.

Las marcas son intersecciones de lecturas visuales de IA. No hay límites
de /t/, /ɾ/ ni de la consonante inicial de «vida». «Previo» significa antes
del núcleo de consenso, no necesariamente consonante o ausencia de vocal.

## Localización

Medianas en ms. El adelanto se mide contra B; la anticipación se mide
contra el inicio de la referencia. La ventana mide 70 ms.

| Palabra | Pérdidas | Duración del núcleo | Adelanto B2 / B3 | Anticipación B2 / B3 | Solapamiento con núcleo B2 / B3 |
|---|---:|---:|---:|---:|---:|
| tres | 2 | 68,5 | 45 / 45 | 26 / 26 | 11,5 / 11,5 |
| vida | 2 | 44 | 35 / 30 | 9,5 / 4,5 | 25,5 / 30,5 |
| Ambas | 4 | 56 | 40 / 40 | 12,5 / 9 | 22,5 / 26 |

El centro de B2 quedó fuera de ambas marcas individuales en 4/4 y el de
B3 en 3/4. La discrepancia está en «vida». La duración mediana también fue
56 ms en los 15 aciertos conservados. En ellos ambas variantes adelantaron
el centro una mediana de 10 ms, con 48 ms de solapamiento con el núcleo.

## Por qué cambió la decisión

Para cada pérdida se mantiene fijo el par de ventanas: G es la anticipada
elegida por la variante y R la de B. Cada regla se calcula para ambas.
Con energía transformada w = f(E), periodicidad p y distancia d al primer
centro admisible, la factorización exacta es:

    S = media(w) × [suma(w·p) / suma(w)] × 2^(-d/100)
    margen = 10 log10(S_G / S_R)

Un margen positivo favorece la ventana anticipada. Cada margen individual
es la suma de los tres términos en dB de puntuación. Las medianas de la
tabla no se suman. La periodicidad por trama no cambia, pero su peso sí.

| Regla aplicada al par | Energía | Periodicidad ponderada | Prioridad | Margen mediano |
|---|---:|---:|---:|---:|
| B, energía lineal | −2,004 | −0,366 | +1,204 | −1,400 |
| B2, raíz cuarta | −0,514 | −0,359 | +1,204 | +0,254 |
| B3, logaritmo | −0,497 | −0,358 | +1,204 | +0,195 |

Los pares de B2 y B3 difieren en un clip, aunque las medianas con B coinciden.
En cada par, si se mantiene la ventaja temporal y la periodicidad ponderada
de la variante pero se sustituye solo la componente de energía por la lineal,
el margen vuelve a ser negativo. Esto explica el cambio entre esas dos
ventanas; no es una evaluación de otro algoritmo sobre toda la rejilla.

Como segundo contraste, se busca la mejor candidata con centro dentro del
núcleo para cada regla comprimida. Coincide con la de B en 3/4 para B2
y 2/4 para B3. La ventaja mediana de la anticipada frente a esa rival es
solo +0,176 y +0,147 dB respectivamente. Al descontar el término temporal
del par, los ocho márgenes son negativos. No se emplearon las marcas para
elegir las predicciones originales.

## Periodicidad y transición

Se comparan los 30 ms inmediatamente anteriores al inicio anotado con
los primeros 30 ms completos del núcleo. Periodicidad: máximo de la
autocorrelación normalizada en retardos 16–100 a 8 kHz. Cambio espectral:
variación total entre distribuciones de potencia Hamming, FFT propia de
256 puntos, 16 bandas de 250 Hz. Un valor alto significa mayor cambio.
La estabilidad interna usa solo tramas de 30 ms enteramente contenidas,
con salto de 10 ms. Se requieren dos para medir el cambio.

| Mediana | Cuatro pérdidas | 15 aciertos conservados |
|---|---:|---:|
| Periodicidad previa | 0,802 | 0,714 |
| Periodicidad inicial del núcleo | 0,880 | 0,934 |
| Cambio espectral al inicio | 0,224 | 0,290 |
| Cambio espectral interno | 0,036 (3 casos) | 0,069 (15 casos) |

Las señales previas no son uniformemente aperiódicas. En las pérdidas, la
periodicidad previa mediana fue 0,682 en «tres» y 0,805 en «vida». No se puede
atribuir la diferencia al fonema inicial sin marcas adicionales.

Dentro de cada ventana seleccionada se promediaron los cuatro cambios entre
tramas adyacentes y las cinco periodicidades sin ponderar. El cambio espectral
aumentó respecto a B en 4/4 pérdidas pero también en 7/9 aciertos conservados
que se adelantaron. La periodicidad media bajó en 3/4 y 8/9 respectivamente.
Ninguna de esas señales por sí sola separa los grupos. Una penalización
automática por inestabilidad podría descartar aciertos.

**Próximo control sugerido:** contrastar la interacción entre compresión y
prioridad en palabras con diferentes contextos iniciales, usando también los
aciertos recuperados de /u/. Mantener las referencias fuera de la búsqueda.
No elegir umbrales con estas cuatro pérdidas.

## Reproducción

[CSV agregado](vowel_regressions_439.csv) · [Traza](../signal_lab/vowel_regression.py) ·
[Auditoría](../scripts/audit_vowel_regressions.py) · [Pruebas](../tests/test_vowel_regression.py).
Los detalles individuales quedan en una carpeta privada ignorada. No
sobrescribir salidas ni recrear cierres. En el CSV, before/after comparan
el par fijo, interior usa la mejor rival interior; los campos numéricos de
mediciones son medianas, los contadores son casos. Vacío significa no aplicable.

```sh
set -e
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
G=trained_models/private_vowels_437
H=trained_models/private_vowels_438
J=trained_models/private_vowels_439
PY=.venv/bin/python
shasum -a 256 -c "$G/pre_read.sha256"
shasum -a 256 -c "$H/seal.sha256"
"$PY" -B scripts/audit_vowel_regressions.py "$G/panel" "$G/readers" "$J/new_run"
cmp "$J/new_run/summary.csv" docs/vowel_regressions_439.csv
cmp "$J/new_run/details.csv" "$J/final/details.csv"
"$PY" -B -m unittest discover -s tests -p test_vowel_regression.py
```
