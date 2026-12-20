# 4.3.4: control ciego de la prioridad temporal B

**B recuperó seis centros de /u/ sin perder ninguno en el consenso ampliado.
Quedan 11 fallos de 25.** La comparación es exploratoria, sobre las mismas
30 grabaciones de desarrollo de «uno» de MSWC español. No son nuevas voces,
anotaciones humanas, una prueba de reconocimiento de palabras ni una medida
de exactitud de formantes. No se cambió el localizador de la app.

## Cierre y cegamiento

Se verificaron las huellas de [4.3.3](uno_protocol_433.md). Antes de delegar
se fijaron un manifiesto local con las láminas y la guía y las huellas del
DSP y la evaluación. B conserva ventana de 70 ms y puntuación media(E·p)
por 2^(-d/100), con d en ms desde el primer candidato admisible. Durante
las lecturas se registraron los 30 pares de centros antes de abrir las hojas.
El [validador](../scripts/validate_uno_b.py) exige el [manifiesto](uno_b_434.sha256)
y la misma huella de predicciones. No cambia umbrales ni llama a LPC.

Dos agentes de IA sin historial recibieron por separado la misma
[guía](uno_reader_432.md), plantilla y 30 imágenes ampliadas sin predicciones
ni marcas anteriores. Lectura visual, sin escucha. Pueden compartir sesgos.
El cierre de ambas hojas es distinto al de 4.3.1. El protocolo secundario
conserva la intersección si su duración es al menos la mitad de la unión
(IoU ≥ 0,5), por región, sin mínimo de duración. No se imputaron ausencias.

| Región | Lector 1 | Lector 2 | Ambos marcaron | Consenso |
|---|---:|---:|---:|---:|
| /u/ | 27 | 28 | 27 | 25 |
| /n/ | 28 | 29 | 28 | 27 |
| /o/ | 27 | 28 | 27 | 27 |

En /u/ quedaron fuera dos pares discordantes, una marca unilateral y dos
casos sin marca. El paso de cuatro referencias previas a 25 no se puede
atribuir solo al zoom: cambiaron los lectores y el requisito de duración.
La longitud de la intersección no es la duración fonética de la vocal completa.

## Original frente a B

Se cuenta el centro en [inicio, fin). Las omisiones con referencia cuentan
como fallos. El error es la mediana de la distancia absoluta al punto medio
en los casos con ventana de ambos métodos. En la columna cambios se muestran
ganancias y pérdidas de B respecto al original.

| Referencia | Original | B | Cambios | Error original → B (ms) |
|---|---:|---:|---:|---:|
| Consenso ampliado | 8/25 | 14/25 | +6 / 0 | 37 → 17 |
| Intersección menor de 50 ms | 8/22 | 11/22 | +3 / 0 | 35,25 → 10,75 |
| Lector 1 | 10/27 | 15/27 | +5 / 0 | 35 → 13 |
| Lector 2 | 10/28 | 15/28 | +7 / −2 | 37 → 19 |
| Cuatro clips del consenso previo | 1/4 | 4/4 | +3 / 0 | 41,75 → 19,25 |
| Otros 26 clips, 21 con consenso | 7/21 | 10/21 | +3 / 0 | 37 → 14 |

Las filas se solapan. Las dos últimas son un diagnóstico adicional: la
pertenencia usa las cuatro referencias anteriores, pero **se puntúa solo
contra la nueva lectura**. La mitad de las ganancias totales proviene de
esos cuatro clips. Fuera de ellos, B aún falla en 11/21. Ambos localizadores
devuelven ventana en los mismos 29/30; la omisión solo entra en la hoja 2,
cuya mediana se basa en 27 pares.

En consenso, la mediana de IoU ventana/núcleo pasa de 0,1519 a 0,3429.
El desplazamiento firmado mediano pasa de +37 a +7,5 ms. Los centros tardíos
bajan de 16 a 10; queda uno anticipado en ambos métodos. Entre los 24 clips
con consenso tanto de /u/ como de /n/, los centros fallidos dentro de /n/
bajan de siete a cuatro. En los 23 con /u/ y /o/ no hubo centros fallidos
en /o/. No adjudicar los demás fallos a una región sin anotación.

**Decisión:** mantener B experimental y congelada. Antes de considerar un
cambio de predeterminado, contrastar el resultado en voces distintas con
marcas humanas, incluyendo núcleos breves. El 56 % de aciertos de centro
no equivale a un 56 % de reconocimiento.

## Reproducción

[Comparación agregada](uno_b_434.csv) · [Acuerdo](uno_agreement_434.csv) ·
[Pruebas](../tests/test_uno_b_validation.py)

Los CSV privados, el cierre y la huella de predicciones quedan en
`trained_models/private_uno_434/`, excluido de Git. No recrear el cierre.
Con el corpus autorizado, las hojas cerradas y el entorno original, usar una
carpeta de salida que no exista:

```sh
set -e
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
P=trained_models/private_vowels_431
W=trained_models/private_uno_434
shasum -a 256 -c "$W/seal.sha256"
shasum -a 256 -c "$W/b_freeze.sha256"
.venv/bin/python -B scripts/validate_uno_b.py "$P" "$W/secondary" "$W/new_run"
cmp "$W/new_run/paired.csv" docs/uno_b_434.csv
cmp "$W/new_run/agreement.csv" docs/uno_agreement_434.csv
.venv/bin/python -B -m unittest discover -s tests
```

En el CSV, early como método significa B; la columna early cuenta centros
anticipados. El validador coteja código, predicciones y ambos cierres;
el manifiesto es un control local de integridad, no una firma externa.
