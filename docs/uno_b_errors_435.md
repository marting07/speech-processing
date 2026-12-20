# 4.3.5: por qué B pierde el núcleo de «uno»

**En 10 de los 11 fallos, B podía elegir un centro dentro de /u/ y eligió otro.**
En el restante, la primera trama de cada ventana interior falló el requisito
de periodicidad. Los once errores corresponden a intervalos de consenso
menores de 50 ms; también hubo once aciertos en intervalos de ese tamaño.

## Alcance y cierre

Se reprodujo [4.3.4](uno_b_434.md) sin cambiar las marcas, las ponderaciones,
la semivida de 100 ms ni la ventana de 70 ms. Se verifican el manifiesto
de B, las dos cohortes de anotación, el cierre secundario específico y la
huella de los centros. Se reconstruye la búsqueda sin referencias y se
comprueban la abstención, el centro y la puntuación ganadora contra B en
los 30 clips. Solo después se cruzan las ventanas con las referencias.
No se calculan formantes ni se ajusta el reconocimiento.

Se mantienen 25 referencias visuales de consenso de dos agentes de IA:
14 aciertos, diez fallos tardíos y uno anticipado. Los cinco clips sin
referencia, incluido el único sin ventana, no son errores. En diez de los
once fallos el centro quedó fuera de ambas marcas individuales; en uno
quedó en una sola. La distancia mediana a la frontera de /u/ más próxima
fue de 20 ms en los fallos (3–72 ms). No confundirla con la distancia al
punto medio.

## Núcleos breves y nasal

Se comparan los 11 fallos con los 11 aciertos del mismo estrato (<50 ms).
No son pares de hablantes ni muestras equiparadas por duración. Las cifras
temporales son medianas. Las regiones son intersecciones observadas, no
la duración fonética completa de cada vocal.

| Indicador | Fallos | Aciertos breves |
|---|---:|---:|
| Duración de /u/ (ms) | 22 | 29 |
| Centros admisibles dentro de /u/ | 2 | 3 |
| Distancia absoluta al punto medio de /u/ (ms) | 27 | 3 |
| Ventana solapada con /u/ (ms) | 14 | 29 |
| Ventana sin ninguna muestra de /u/ | 5/11 | 0/11 |
| Ventana con alguna parte de /n/ | 8/10 | 4/11 |
| Centro en /n/ | 4/10 | 0/11 |
| Ventana solapada con /n/ (ms, incluidos ceros) | 26 | 0 |

En los diez fallos con /n/ anotada, cuatro centros cayeron en la nasal,
tres entre el final de /u/ y su inicio, dos después de la nasal y uno antes
de /u/. En los diez con /o/ marcada no hubo centros en /o/. No se asignó
una etiqueta a los huecos. El solapamiento con /n/ por sí solo no implica un
fallo: la ventana es más larga que el núcleo breve. Tampoco demuestra que
la nasal causara el desplazamiento.

## Admisibilidad frente a puntuación

Se enumeran las ventanas completas sobre la rejilla de 10 ms. Para cada
centro en [inicio, fin) se verifica la primera mitad activa y se exige que
las cinco tramas cumplan simultáneamente energía ≥1 % del máximo y
periodicidad ≥0,5. No hubo fallos atribuibles a la rejilla o al límite de
primera mitad. En el único caso sin candidato admisible, el máximo de la
periodicidad mínima de las cinco tramas fue 0,0195. Incluso la mejor opción
quedó muy por debajo de 0,5. No se relajó el filtro.

En los otros diez fallos se compara la ganadora G con la mejor candidata R
centrada dentro de la referencia. R solo existe para el diagnóstico posterior;
el localizador no conoce la anotación. Con E y p por trama y d en ms desde
la primera ventana admisible:

    S = media(E) × [suma(E·p) / suma(E)] × 2^(-d/100)
    ventaja de cada factor = 10 log10(factor G / factor R)

La suma de las ventajas reproduce el margen de puntuación de cada par.
La periodicidad se pondera por energía: no se suponen factores estadísticamente
independientes. Un valor positivo favorece a G. Las medianas no se suman.

| Ventajas medianas (dB de puntuación) | 10 fallos con rival | 9 tardíos |
|---|---:|---:|
| Energía media | +2,393 | +3,572 |
| Periodicidad ponderada | +0,185 | +0,253 |
| Prioridad temporal | −1,054 | −1,505 |
| Margen total | +1,554 | +2,043 |

G tuvo mayor energía en 10/10 y mayor periodicidad ponderada en 8/10.
En los nueve tardíos, la prioridad temporal favoreció a R. Al restar solo
la contribución de la energía media, el margen de esos nueve pares cambia
de signo. En el anticipado, la prioridad y la energía favorecen a G.
Esto **no** implica recuperar nueve aciertos: no se vuelven a ordenar las
demás ventanas y la energía sigue presente en la periodicidad ponderada.
La mejor R obtuvo una mediana del 70,36 % de la puntuación ganadora, con
puestos entre el segundo y el noveno.

## Próximo control propuesto

Contrastar en una rama experimental del análisis la prioridad temporal de
B con y sin compresión de energía, manteniendo las mismas candidatas. La
compresión aislada de [4.3.3](uno_adaptive_433.md) no mejoró los cuatro
casos anteriores. Medir pérdidas en los 14 aciertos, no solo recuperaciones
en los 11 fallos. Separar esta hipótesis del único problema de admisibilidad.
La cohorte se ha reutilizado; no sirve para demostrar generalización.

## Reproducción local

Usar los cierres previos y un directorio de salida nuevo dentro del árbol
privado. El resumen y el CSV de 25 casos se conservan allí porque contienen
grupos unitarios o códigos de lámina. No se guardan audios.

```sh
set -e
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
P=trained_models/private_vowels_431
W=trained_models/private_uno_434
Z=trained_models/private_uno_435
PY=.venv/bin/python
shasum -a 256 -c "$W/seal.sha256"
shasum -a 256 -c "$W/b_freeze.sha256"
"$PY" -B scripts/audit_uno_b_errors.py "$P" "$W/secondary" "$Z/new_run"
cmp "$Z/final/summary.json" "$Z/new_run/summary.json"
cmp "$Z/final/cases.csv" "$Z/new_run/cases.csv"
"$PY" -B -m unittest discover -s tests -p test_uno_b_trace.py
```

En el JSON, las listas numéricas indican mínimo, mediana y máximo.
En el CSV, un campo vacío significa que la medida no aplica o falta la
referencia. [Traza](../signal_lab/uno_b_trace.py) ·
[Evaluación](../scripts/audit_uno_b_errors.py) · [Pruebas](../tests/test_uno_b_trace.py).
