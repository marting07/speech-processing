# 4.3.8: validación ciega de B2 y B3 en cinco vocales

**No se cumple el objetivo global de ganar sin perder.** Con las marcas
de consenso, B2 y B3 recuperan cuatro aciertos de B pero pierden otros
cuatro. Los tres métodos localizan el centro dentro del núcleo en 43/52
referencias (82,69 %). La mejora de /u/ no se extiende al conjunto de
las demás vocales. No se cambia el método predeterminado.

## Muestra y acuerdo

Se mantuvieron el [protocolo previo](vowels_protocol_437.md) y el
[lote sellado](vowels_validation_437.md). Se reprodujeron las predicciones
desde el audio: 60 clips de desarrollo español, 12 por palabra, 60 IDs
distintos y sin coincidencias con los 150 IDs del piloto de localización.
No hubo reentrenamiento, ajustes, sustitución de clips ni uso de prueba.

Dos agentes de IA en sesiones separadas sin historial revisaron las mismas
15 láminas anónimas, cuatro casos por imagen, con la [guía](vowels_reader_437.md)
y la plantilla. Conocían la palabra y la vocal objetivo, no las predicciones
ni la otra lectura. No hubo escucha ni adjudicación. Se cerraron las hojas
antes de puntuar. Son referencias visuales, no anotaciones humanas ni una
prueba de independencia estadística entre lectores.

El primer lector marcó 54 núcleos y el segundo 52. Los 52 intervalos con
doble marca cumplieron IoU ≥ 0,5, aunque solo seis coincidieron exactamente
en ambos límites. Se usó su intersección, sin duración mínima. Dos casos
con una sola marca y seis sin ninguna quedan fuera del consenso. En /u/
cuatro de los doce clips no tuvieron marca de ninguno de los dos lectores.

## Comparación principal

Un acierto exige centro en [inicio, fin). Las dos omisiones con referencia
(ambas /o/) cuentan como fallos. La cobertura de los tres métodos fue 55/60:
no es la tasa de acierto. Los cambios se refieren al mismo clip frente a B.
El error es la mediana de la distancia absoluta al punto medio en ventanas
detectadas por ambos métodos. B2 y B3 tienen los mismos conteos y medianas
por vocal en el consenso, no necesariamente los mismos centros.

| Vocal y palabra | B | B2 | B3 | Ganados / perdidos por variante | Error mediano B → B2 y B3 (ms) |
|---|---:|---:|---:|---:|---:|
| /a/ canción | 9/12 | 10/12 | 10/12 | 1 / 0 | 5,25 → 5,75 |
| /e/ tres | 10/10 | 8/10 | 8/10 | 0 / 2 | 16 → 24,25 |
| /i/ vida | 9/10 | 8/10 | 8/10 | 1 / 2 | 13,5 → 8,5 |
| /o/ dos | 9/12 | 9/12 | 9/12 | 0 / 0 | 5,75 → 11,75 |
| /u/ uno | 6/8 | 8/8 | 8/8 | 2 / 0 | 6 → 5 |
| Sin /u/ | 37/44 | 35/44 | 35/44 | 2 / 4 | 10 → 10,5 |
| Todas | 43/52 | 43/52 | 43/52 | 4 / 4 | 8,5 → 7,75 |

Los centros tardíos pasan de siete a tres y los anticipados de cero a
cuatro. La mediana de IoU entre la ventana y el núcleo es 0,5857 en los
tres métodos sobre 50 detecciones con referencia. El promedio con igual
peso por vocal pasa de 83,00 % a 83,67 %: /u/ tiene menos referencias,
de modo que sus dos ganancias pesan más en ese promedio. No se cumple
la condición de cero pérdidas por obtener una macro superior.

## Sensibilidad por lector

| Hoja | B | B2 (ganados / perdidos) | B3 (ganados / perdidos) |
|---|---:|---:|---:|
| Lector 1 | 44/54 | 44/54 (4 / 4) | 45/54 (4 / 3) |
| Lector 2 | 44/52 | 44/52 (4 / 4) | 44/52 (4 / 4) |

La única diferencia entre los centros de B2 y B3 está en /i/. El lector 1
acepta el centro de B3 pero no el de B2. En la segunda hoja y la intersección
ambos quedan fuera. Las hojas no se suman como si fueran voces adicionales.

La muestra contiene una palabra por vocal. No permite separar vocal,
posición, consonantes adyacentes o características del hablante. El resultado
8/8 describe únicamente los casos de «uno» con consenso. No demuestra 100 %
en /u/ en general ni mide reconocimiento de palabras o exactitud de formantes.
Siguiente diagnóstico: examinar las cuatro anticipaciones en «tres» y «vida»
con los parámetros actuales, distinguiendo el contexto consonántico de la
duración del núcleo antes de proponer un ajuste.

## Reproducción

[Acuerdo](vowels_agreement_438.csv) · [Aciertos y errores](vowels_accuracy_438.csv) ·
[Macro](vowels_macro_438.csv) · [Verificación independiente](../scripts/audit_vowels_438.py)

Se conservan el panel y las dos hojas privadas bajo el directorio ignorado
de 4.3.7. No recrear el cierre. Los resultados se escriben solo en destinos
nuevos. La auditoría verifica los 63 renglones del comparador congelado
mediante conjuntos de ms enteros, sin reutilizar su cálculo de intersección.

```sh
set -e
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
G=trained_models/private_vowels_437
H=trained_models/private_vowels_438
PY=.venv/bin/python
shasum -a 256 -c "$G/pre_read.sha256"
shasum -a 256 -c "$H/seal.sha256"
"$PY" -B scripts/score_vowels_437.py coverage "$G/panel" "$H/new_coverage.csv"
cmp "$H/new_coverage.csv" docs/vowels_coverage_437.csv
"$PY" -B scripts/score_vowels_437.py score "$G/panel" "$H/new_run" --readers "$G/readers"
"$PY" -B scripts/audit_vowels_438.py "$G/panel" "$G/readers" "$H/new_run/accuracy.csv" "$H/new_agreement.csv"
cmp "$H/new_run/accuracy.csv" docs/vowels_accuracy_438.csv
cmp "$H/new_run/macro.csv" docs/vowels_macro_438.csv
cmp "$H/new_agreement.csv" docs/vowels_agreement_438.csv
"$PY" -B -m unittest discover -s tests -p test_vowels_438.py
```
