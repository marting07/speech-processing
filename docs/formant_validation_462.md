# 4.6.2: validación ampliada en desarrollo

[Protocolo previo](formant_validation_protocol_462.md) · [Guía para lectores](formant_reader_462.md) ·
[Selección y sellado](../scripts/prepare_formant_validation.py) ·
[Evaluador](../scripts/validate_formants_462.py) · [Pruebas](../tests/test_formant_validation_462.py)

## Resultado

**No hay evidencia suficiente para sustituir 4.5.** A obtuvo un acierto
conjunto adicional en /e/ y el menor error medio de F3, pero registró
182 saltos grandes más que 4.5. La ventaja en aciertos no se observó
al evaluar las dos lecturas por separado. E y F no cambiaron los aciertos
conjuntos frente a 4.5. No se ajustaron parámetros ni se promovió una variante.

Dos agentes de IA sin historial de la conversación leyeron por separado
las 25 láminas anónimas. No se les proporcionaron predicciones ni marcas
ajenas. Se sellaron ambas hojas antes de ejecutar los estimadores, sin
adjudicación. No son anotaciones humanas ni mediciones físicas de referencia.

Los lectores marcaron 63 y 65 intervalos, ambos en 58 clips. De ellos,
57 cumplieron la intersección temporal mínima de 50 ms y la IoU mínima
de 0,5. El [consenso](formant_validation_coverage_462.csv) aportó 49
referencias de F1, 44 de F2 y 29 de F3; coincidieron F2 y F3 en 27 clips.
Los otros 73 no entran en el denominador conjunto. En 6 de esos 27 clips
ningún método reunió tres ternas válidas y mayoría estricta dentro del
intervalo; cuentan como fallos, no como exclusiones.

| Método | F2 y F3 a ±100 Hz | Macro por vocal | MAE F1 | MAE F2 | MAE F3 | Saltos >350 Hz |
|---|---:|---:|---:|---:|---:|---:|
| 4.5 | 14/27 (51,85 %) | 49,52 % | 31,63 | 134,16 | 242,91 | 359 |
| A | 15/27 (55,56 %) | 50,95 % | 31,64 | 133,16 | 169,06 | 541 |
| E | 14/27 (51,85 %) | 49,52 % | 31,52 | 134,11 | 242,95 | 454 |
| F | 14/27 (51,85 %) | 49,52 % | 31,66 | 134,65 | 216,01 | 488 |

Los [errores medios absolutos](formant_validation_metrics_462.csv) en Hz
usan sólo núcleos medibles: 38/49 para F1, 32/44 para F2 y 23/29 para F3.
En F3 las medianas de error absoluto fueron 39,68, 36,23, 39,68 y 31,96 Hz,
respectivamente. La diferencia entre media y mediana indica que los errores
grandes pesan mucho en el MAE. No confundir estas métricas con reconocimiento
de palabras. Las [trayectorias](formant_validation_trajectories_462.csv) se
evaluaron en los 100 clips completos: 3.651 ternas en 9.800 tramas y 3.272
pares adyacentes medibles para cada método. Cada par cuenta como máximo
un salto. No todo salto implica error de asignación.

### Resultados por vocal

| Vocal | Referencias conjuntas | Medibles | Aciertos 4.5 | A | E | F |
|---|---:|---:|---:|---:|---:|---:|
| /a/ | 7 | 5 | 4 | 4 | 4 | 4 |
| /e/ | 14 | 11 | 8 | 9 | 8 | 8 |
| /i/ | 3 | 2 | 1 | 1 | 1 | 1 |
| /o/ | 1 | 1 | 1 | 1 | 1 | 1 |
| /u/ | 2 | 2 | 0 | 0 | 0 | 0 |

En los [pares frente a 4.5](formant_validation_joint_462.csv), A ganó un
caso y no perdió ninguno; E y F no ganaron ni perdieron casos. Más de la
mitad de las referencias conjuntas corresponden a /e/. El [promedio macro](formant_validation_macro_462.csv)
da igual peso a las cinco vocales, pero /o/ y /u/ dependen de uno y dos
ejemplos. No se puede concluir que el sistema resuelva /o/ o falle en
general en /u/.

### Sensibilidad a los lectores

| Referencia | Medibles | Aciertos 4.5 | A | E | F |
|---|---:|---:|---:|---:|---:|
| Lector 1 | 29/36 | 20/36 | 20/36 | 18/36 | 19/36 |
| Lector 2 | 25/31 | 18/31 | 18/31 | 18/31 | 18/31 |

Las hojas reutilizan las mismas grabaciones con límites y frecuencias
distintos. No se suman ni son réplicas independientes. Antes de modificar
el seguimiento conviene ampliar la cobertura de referencias fiables de
F3, especialmente en /o/, /u/ e /i/, sin relajar los límites de consenso.

## Panel

Se seleccionaron 100 grabaciones de un segundo de MSWC español, sólo
`es_dev.csv`. Se comprobaron 100 IDs distintos en el panel, sin repetir
IDs, rutas ni audio PCM respecto a los 150 ejemplos del piloto de 4.3
y los 60 de 4.3.7. Esto no garantiza identidades físicas diferentes ni
novedad respecto a otros experimentos de reconocimiento. No es un test final.

| Vocal | Palabras | Casos |
|---|---|---:|
| /a/ | ciudad (final), canción (primera) | 10 + 10 |
| /e/ | tres, cero | 10 + 10 |
| /i/ | vida, cinco | 10 + 10 |
| /o/ | dos, ocho | 10 + 10 |
| /u/ | uno, número | 10 + 10 |

El objetivo es la primera vocal, salvo en ciudad. La etiqueta léxica no
garantiza que el núcleo se conserve. La selección no usa predicciones.
La preparación genera 25 láminas de cuatro casos con onda y espectrograma
sin superponer estimaciones. El registro del panel, las imágenes y las
lecturas se mantienen bajo `trained_models/`, fuera de Git.

## Procedimiento

El panel ya preparado se encuentra en
`trained_models/private_formants_462/panel`. La preparación siguiente es
sólo para reproducir en un directorio nuevo. Se requiere el entorno
existente con el corpus local, el sello de 4.3.7 y FFmpeg para decodificar
Opus. El remuestreo, la transformada y los métodos son los del proyecto.

```sh
P=trained_models/replay462
.venv/bin/python -B scripts/prepare_formant_validation.py prepare "$P"
```

Entregar a cada lector por separado sólo la guía, las imágenes de
`blind/` y `blind/blank.csv`. No entregar audio, IDs de origen, marcas
anteriores ni salidas de los estimadores. Cada lector completa una hoja
de 100 filas. Depositar las hojas como `a.csv` y `b.csv` en el directorio
del panel sin modificar la plantilla. No adjudicar tras ver predicciones.

Para el panel existente, ya sellado, verificar las huellas y reproducir en
dos destinos nuevos. En un panel nuevo, después de recibir ambas hojas,
ejecutar una sola vez `scripts/prepare_formant_validation.py close` como
se indica en el comentario. No volver a cerrar el panel existente.

```sh
R=trained_models/private_formants_462
P="$R/panel"
shasum -a 256 -c "$R/rules.sha256" "$R/annotations.sha256"
# Sólo para un panel nuevo: .venv/bin/python -B scripts/prepare_formant_validation.py close "$P"
.venv/bin/python -B scripts/validate_formants_462.py "$P" "$R/replay1"
.venv/bin/python -B scripts/validate_formants_462.py "$P" "$R/replay2"
diff -qr "$R/replay1" "$R/replay2"
```

El cierre crea `readings.json` una sola vez. El evaluador rechaza hojas
incompletas o idénticas, materiales alterados, modelos no verificados o
destinos existentes. Calcula las salidas suavizadas de 4.5, A, E y F en
cada clip completo antes de aplicar los límites de las lecturas.

## Interpretación de las tablas

- `coverage.csv`: clips, intervalos y frecuencias de referencia disponibles
  por vocal y fuente. El consenso se forma por intersección temporal y
  concordancia por banda. El análisis por lector no suma casos nuevos.
- `trajectories.csv`: cobertura y saltos >350 Hz de cualquier componente
  entre ternas adyacentes. No es una medida de exactitud en Hz.
- `metrics.csv`: soporte y errores absolutos por formante, en Hz. Los errores
  medio y mediano sólo incluyen núcleos medibles. Una referencia sin
  medida permanece en el denominador de los aciertos.
- `joint.csv`: aciertos simultáneos de F2 y F3 a ±100 Hz, ganancias y pérdidas
  respecto a 4.5 en los mismos núcleos. No tener referencia no es un fallo.
- `macro.csv`: promedio sin ponderar de los porcentajes por vocal; queda
  vacío si alguna vocal no tiene referencias conjuntas.

La métrica primaria es la fila de consenso conjunto agrupado. Las lecturas
son estimaciones visuales, no frecuencias verdaderas. La incertidumbre de
las marcas y el tamaño de cada denominador limitan la comparación.
