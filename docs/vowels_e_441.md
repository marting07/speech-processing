# 4.4.1: por qué E pierde dos recuperaciones de «uno» y un acierto de «vida»

**La rejilla sí ofrece alternativas interiores en los tres casos.** En un
«uno» la ventana salta hacia /o/; en los otros dos fallos el centro queda
3 ms fuera del intervalo común. No se cambió la definición de acierto, ni
se entrenó, ajustó o promovió ningún método.

## Congelación y diseño

El [manifiesto](vowels_e_441.sha256) fija la implementación, sus dependencias
acústicas, el comparador, el [protocolo](vowels_protocol_44.md) y las tablas
de [4.4](adaptive_vowels_44.md). El [auditor](../scripts/audit_vowel_e.py)
verifica su huella y la de los centros privados, las dos cohortes de
desarrollo y los cierres de anotación. Reprodujo los seis métodos en 90 clips,
incluidas las abstenciones. Las ventanas de 70 ms siguen avanzando de 10 en
10 ms. Las marcas no intervienen en las decisiones.

Se conservan los diez contrastes de 4.4, definidos sin consultar E:

| Panel | Condición | Aciertos de E |
|---|---|---:|
| «uno» inicial | B falla, B2 y B3 aciertan | 2/4 |
| Cinco vocales, «uno» | B falla, B2 y B3 aciertan | 2/2 |
| Cinco vocales, «tres» | B acierta, B2 y B3 fallan | 2/2 |
| Cinco vocales, «vida» | B acierta, B2 y B3 fallan | 1/2 |

Los dos fallos de «uno» **no** son pérdidas respecto a B. En «vida» sí se
pierde un acierto de B, aunque otro clip recuperado deja el mismo total de
9/10 en /i/. Estos tres casos no son todos los errores de E.

## Qué ganó y por qué

El [diagnóstico](../signal_lab/vowel_e_trace.py) reconstruye cada puntuación
como producto de energía transformada media, periodicidad ponderada por
esa energía y prioridad temporal. Verifica el producto con tolerancia
relativa de 1e-12. Con e y p por trama, usa:

    S = media(e^α) · [suma(e^α · p) / suma(e^α)] · 2^(-d/100)
    α = 1 − 0,75 q
    1 − q = media(1 − p̄) + media(p̄ · D)

La última media de cada término es sobre todas las ventanas admisibles del
clip. p̄ es la periodicidad media de sus cinco tramas y D la variación
espectral media entre tramas contiguas. α es único por clip. d es el
retraso en ms respecto al primer centro admisible.

Una vez predicho el centro, se ordenan las ventanas por puntuación de E
(empate: centro más temprano). Se comparan la mejor exterior y la mejor
interior al consenso, **manteniendo ese par fijo** incluso al calcular
B/B2/B3. Margen = 10 log10(exterior/interior); positivo favorece la
exterior. No son dB de presión sonora ni probabilidades.

| Caso | Interiores/admisibles | Puesto interior | α | Energía (dB) | Periodicidad (dB) | Tiempo (dB) | Total E (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| «uno», salto | 2/11 | 2 | 0,476 | +2,280 | +0,653 | −2,709 | +0,224 |
| «uno», borde | 2/10 | 2 | 0,368 | +0,382 | +0,018 | −0,301 | +0,099 |
| «vida» | 3/7 | 3 | 0,428 | −0,226 | +0,056 | +0,301 | +0,131 |

| Mismo par | B (dB) | B2 (dB) | B3 (dB) | Desplazamiento exterior respecto al interior |
|---|---:|---:|---:|---:|
| «uno», salto | +2,976 | −0,928 | −0,831 | +90 ms |
| «uno», borde | +0,528 | −0,009 | −0,009 | +10 ms |
| «vida» | −0,163 | +0,227 | +0,142 | −10 ms |

- **«Uno», salto.** La ventaja acústica de la ventana tardía (+2,934 dB)
  supera la penalización temporal. E elige el mismo centro que B, 72 ms
  después del fin de /u/ según ambos lectores y 1 ms antes del comienzo
  común de /o/. La ventana abarca 0 de 18 ms de /u/, 12 ms de /n/ y 34 ms
  de /o/. No se afirma que el centro esté dentro de /o/. B2 y B3 eligen
  el mejor centro interior de E.
- **«Uno», borde.** E adelanta 10 ms la decisión de B, pero el centro
  queda aún 3 y 2 ms después del fin según los lectores. La ventana cubre
  los 21 ms del consenso. B2 y B3 adelantan otro paso y ganan por menos
  de 0,01 dB en este par. Es un fallo de centro sin pérdida de cobertura.
- **«Vida».** La parte acústica favorece al interior por 0,170 dB, pero
  la prioridad de 0,301 dB invierte el orden. Con B la ventaja acústica
  del interior era suficiente. E coincide con el inicio del lector A y
  se adelanta 3 ms al del lector B. Cubre 32 de 35 ms. El centro de B,
  aceptado por ambos, es la mejor alternativa interior de E.

En el primer «uno», el déficit de periodicidad y el cambio espectral
ponderado aportan 0,167 y 0,134 a 1−q. En el segundo, 0,049 y 0,109;
en «vida», 0,116 y 0,122. No hay una separación simple por α: en el
primer panel los dos aciertos de control tienen α de 0,325 y 0,375,
que enmarcan el fallo de borde. En el otro «vida» E acierta con α de
0,437. Hay aciertos con márgenes pequeños también: 0,076 dB en «uno»
del primer panel y 0,070 dB en «tres». No se deduce un umbral de confianza.

## Cobertura de los paneles completos

El criterio primario sigue siendo centro en [inicio, fin). Las tres últimas
columnas desglosan solo fallos con ventana, según cuántos ms del intervalo
anotado cubre. Cubrir toda la referencia no significa que toda la ventana
sea vocal. Las omisiones con referencia cuentan como fallos aparte.

| Panel | Puntuaciones verificadas | Sin consenso | Aciertos | Omisiones | Toda | Parte | Nada |
|---|---:|---:|---:|---:|---:|---:|---:|
| «uno» | 292 | 5/30 | 16/25 | 0 | 6 | 1 | 2 |
| Cinco vocales | 457 | 8/60 | 46/52 | 2 | 1 | 2 | 1 |

Las referencias son intersecciones de dos lecturas visuales de agentes
de IA con IoU de al menos 0,5, no verdad fonética humana. Se reutiliza
desarrollo; no se mide generalización ni precisión de reconocimiento.
El próximo control sugerido es examinar los tres fallos sin solapamiento
de los dos paneles, separando ausencia de candidatos interiores de derrota
por puntuación. No relajar el criterio para rescatar los casos de borde.

## Reproducción local

Requiere los artefactos privados previos y MSWC en su ubicación original.
Usar rutas nuevas; el programa rechaza destinos existentes. El CSV de
contrastes contiene posiciones por caso y debe permanecer en privado.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
PY=.venv/bin/python
L=trained_models/private_vowels_441
mkdir -p "$L"
export MPLCONFIGDIR="$PWD/$L/mpl"
shasum -a 256 -c docs/vowels_e_441.sha256
"$PY" -B scripts/benchmark_adaptive_vowels.py "$L/check44"
diff -qr trained_models/private_vowels_44/run "$L/check44"
"$PY" -B scripts/audit_vowel_e.py "$L/check441"
cat "$L/check441/coverage.csv"
"$PY" -B -m unittest discover -s tests -p test_vowel_e_trace.py
```
