# 4.3.7: transferencia de B2 y B3 a cinco vocales

## Cohorte y congelación

Verificados los cierres de B y [4.3.6](uno_compression_436.md) antes de
seleccionar. El [manifiesto](vowels_437.sha256) fija los localizadores,
el DSP y la preparación de audio. B2 usa raíz cuarta y B3 logaritmo.
No se cambian las ventanas, el criterio de primera mitad, la periodicidad ni
la semivida. No se ejecutan los estimadores de formantes ni el reconocedor.

El [protocolo](vowels_protocol_437.md) seleccionó 60 casos válidos de
MSWC es_dev.csv y 60 IDs SPEAKER diferentes. Sin coincidencias de ID, ruta
o huella de la señal mono remuestreada a 8 kHz (float32) con el piloto de
150. No se afirma que los hablantes sean inéditos frente a todos los
experimentos del proyecto. El control de duplicados no detecta grabaciones
parecidas pero distintas. Solo se leyeron clips de desarrollo.

## Medidas sin referencias

Se reprodujeron los centros sellados en los 60 clips. Las tres configuraciones
emplean exactamente el mismo conjunto de ventanas admisibles, así que su
cobertura es común. Las columnas de cambios cuentan ventanas antes o después
del centro de B; coinciden los conteos de B2 y B3, no todos los centros.

| Vocal | Palabra | Ventana | Antes | Después | Cambio mediano B2 / B3 (ms) |
|---|---|---:|---:|---:|---:|
| /a/ | canción | 12/12 | 2 | 2 | 0 / 0 |
| /e/ | tres | 10/12 | 6 | 0 | −10 / −10 |
| /i/ | vida | 12/12 | 9 | 0 | −20 / −15 |
| /o/ | dos | 10/12 | 4 | 0 | 0 / 0 |
| /u/ | uno | 11/12 | 4 | 0 | 0 / 0 |
| Total | | 55/60 | 25 | 2 | 0 / 0 |

B2 y B3 coinciden en 54/55 centros y las cinco abstenciones. Difieren en
un caso de /i/. Las variantes cambian 27/55 centros de B. El diagnóstico
de [admisibilidad](../signal_lab/uno_timing.py) en las cinco omisiones
encontró dos clips sin cinco tramas válidas consecutivas (uno de «tres» y
otro de «dos») y tres con ventanas válidas solo después del punto medio
activo (uno de «tres», uno de «dos» y uno de «uno»).

**55/60 es cobertura, no tasa de aciertos.** Ni la etiqueta de palabra ni la
posición de B identifican el intervalo real de la vocal. Sin dos hojas ciegas
cerradas no se puede determinar si los desplazamientos corrigen la localización
o la empeoran. No comparar la cobertura con el 72 % de aciertos de 4.3.6.

## Reproducción

[Cobertura por vocal](vowels_coverage_437.csv) · [Preparación](../scripts/prepare_vowels_437.py) ·
[Evaluación](../scripts/score_vowels_437.py) · [Pruebas](../tests/test_vowels_437.py)

El lote privado está en `trained_models/private_vowels_437/panel`. Se conserva
el sello original, incluidas las huellas de los PNG; no regenerar el sello
para sustituir archivos que no coincidan. Las láminas no contienen marcas
o predicciones. La carpeta de lectores debe estar separada del lote.

```sh
set -e
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
G=trained_models/private_vowels_437
PY=.venv/bin/python
shasum -a 256 -c "$G/pre_read.sha256"
"$PY" -B scripts/score_vowels_437.py coverage "$G/panel" "$G/check.csv"
cmp "$G/check.csv" docs/vowels_coverage_437.csv
"$PY" -B -m unittest discover -s tests -p test_vowels_437.py
```

La acción coverage comprueba todas las huellas y vuelve a calcular los centros
desde el audio. El comando de construcción original fue
`scripts/prepare_vowels_437.py trained_models/private_vowels_437/panel`;
solo acepta una ruta nueva. El evaluador está ligado al lote sellado y no
acepta láminas de otro lote o renderizado.

## Cierre de lecturas

Dar a cada lector por separado únicamente la [guía](vowels_reader_437.md)
y el contenido de `panel/blind/`. El coordinador recibe las dos hojas en
`readers/a.csv` y `readers/b.csv`. No sustituir marcas después del cierre.
No usar lectores con acceso a los resultados ni a la otra hoja.

```sh
"$PY" -B scripts/score_vowels_437.py lock "$G/panel" "$G/readers/lock.json" --readers "$G/readers"
"$PY" -B scripts/score_vowels_437.py score "$G/panel" "$G/evaluation" --readers "$G/readers"
```

La segunda acción comprueba los hashes de las dos hojas, no certifica que
sean independientes. Los archivos se crean sin sobrescritura. En accuracy.csv
el grupo all agrega clips, non_u excluye «uno», y paired cuenta los pares
usados en medianas. El porcentaje macro solo se calcula con referencias en
las cinco vocales. Los lectores no son réplicas adicionales de los clips.
