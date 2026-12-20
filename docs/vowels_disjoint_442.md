# 4.4.2: ventanas de E sin solapamiento con la vocal

**En los tres casos había centros admisibles dentro de la vocal. Los tres
perdieron por puntuación frente a ventanas posteriores.** La prioridad
temporal favorecía al candidato interior, pero no compensó la ventaja
acústica del ganador. No se modificaron los umbrales, la puntuación de E
ni la aplicación.

## Selección y controles

El [auditor](../scripts/audit_vowel_disjoint.py) reproduce [4.4.1](vowels_e_441.md)
con el [cierre de E](vowels_e_441.sha256), los centros de los seis métodos y
las lecturas previas. Comprueba ambas tablas de 4.4.1 por SHA-256. Solo
entran decisiones con referencia de consenso, ventana detectada y cero ms
compartidos. No se cuentan omisiones, referencias ausentes ni casos con
solapamiento parcial. En los 30 «uno» hay 2 entre 25 pares evaluables;
en el panel de cinco vocales, 1 entre 50 pares (52 referencias, 2 omisiones).
En los tres casos tampoco hay solapamiento con cada lector por separado.

El [diagnóstico](../signal_lab/vowel_disjoint.py) reconstruye la rejilla de
70 ms con paso de 10 ms y exige que los centros admisibles coincidan con
los de E. Comprueba primera mitad activa, energía y periodicidad en las
cinco tramas. No asigna puntuación a ventanas excluidas. Las marcas se
usan después de localizar la vocal y solo para describir dos subconjuntos:

- **Centro interior:** inicio ≤ centro < fin. Es el criterio de 4.4.
- **Algún solapamiento:** centro + 35 > inicio y centro − 35 < fin.
  Tocar el límite sin compartir tiempo no basta.

En cada subconjunto se toma la puntuación máxima de E, no la mayor
cobertura. Los puestos son globales entre ventanas admisibles del clip;
en empate se prefiere el centro anterior. Ambos análisis usan los mismos
tres clips, no seis observaciones.

## Resultados

La separación es el tiempo desde el fin de la vocal hasta el inicio de
la ventana ganadora. El retraso compara su centro con el del mejor rival
interior. Los cocientes de admisibilidad indican ventanas que superan
los filtros sobre todas las posiciones de la rejilla en cada subconjunto.

| Caso | Duración anotada | Separación | Centros admisibles | Ventanas admisibles con solapamiento | Puesto interior | Retraso |
|---|---:|---:|---:|---:|---:|---:|
| «uno», hacia /n/ | 27 ms | 8 ms | 3/3 | 7/10 | 9 | 50 ms |
| «uno», hacia /o/ | 18 ms | 37 ms | 2/2 | 7/9 | 2 | 90 ms |
| «canción», /a/ | 42 ms | 2 ms | 3/4 | 6/11 | 9 | 40 ms |

Solo un centro interior quedó excluido, en «canción», por energía.
Para los demás centros interiores, la descomposición del margen sigue
la [fórmula de 4.4.1](vowels_e_441.md): 10 log10(ganador/rival).
Valores positivos favorecen al ganador. Son relaciones de puntuaciones,
no medidas de presión sonora ni probabilidades.

| Ganador frente al mejor centro interior | Energía (dB) | Periodicidad (dB) | Tiempo (dB) | Total (dB) | Vocal cubierta por el rival |
|---|---:|---:|---:|---:|---:|
| «uno», hacia /n/ | +1,735 | +1,488 | −1,505 | +1,717 | 27/27 ms |
| «uno», hacia /o/ | +2,280 | +0,653 | −2,709 | +0,224 | 18/18 ms |
| «canción» | +1,781 | +0,159 | −1,204 | +0,735 | 38/42 ms |

**En los tres clips la mejor ventana con algún solapamiento ocupa el
segundo puesto, pero solo en uno tiene el centro dentro de la vocal.**

- En el primer «uno», el centro ganador cae 4 ms después del inicio
  común de /n/ y la ventana cubre 39 ms de esa región. La puntuación
  crece en los cinco pasos desde el mejor centro interior. El segundo
  puesto queda a 0,068 dB y recupera solo 2 ms de /u/. Ninguno de los
  seis métodos solapa la vocal.
- En el segundo «uno», el centro queda 1 ms antes del inicio común de
  /o/ y la ventana cubre 12 ms de /n/ y 34 ms de /o/. El mejor centro
  interior es también el segundo global. Desde allí hay cinco pasos
  descendentes y una caída de 2,176 dB antes de remontar hasta el
  ganador. B2 y B3 sí aciertan. Es el salto ya descrito en 4.4.1.
- En «canción» la puntuación aumenta en los cuatro pasos desde el mejor
  centro interior. El segundo puesto queda a 0,011 dB y cubre solo
  8 ms de /a/. B2 y B3 recuperan parte de la vocal, no su centro.
  Este panel no tiene marcas para identificar el sonido posterior.

En los tres recorridos todos los pasos son admisibles. Si hubiera huecos,
el diagnóstico no interpolaría la trayectoria ni mediría su caída.

## Interpretación

No hay evidencia aquí para relajar las condiciones de entrada. Tampoco
bastaría elegir siempre el segundo puesto. Conviene medir en los paneles
completos si la subida continua hacia una región posterior y los máximos
separados por una caída también aparecen en aciertos, antes de proponer
otra regla. Los tres casos se eligieron por el fallo observado; son datos
de desarrollo con referencias visuales de agentes, no una estimación de
generalización ni una evaluación de reconocimiento de palabras.

## Reproducción local

Requiere el corpus de desarrollo local y los cierres privados hasta
4.4.1. Usar destinos nuevos bajo el directorio ignorado. El resumen
cuenta los motivos por panel; los detalles y trayectorias son privados.
En paths.csv el margen es candidato/ganador (no positivo), mientras que
en details.csv es ganador/rival (no negativo).

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
PY=.venv/bin/python
M=trained_models/private_vowels_442
mkdir -p "$M"
export MPLCONFIGDIR="$PWD/$M/mpl"
shasum -a 256 -c docs/vowels_e_441.sha256
"$PY" -B scripts/audit_vowel_disjoint.py "$M/check1"
"$PY" -B scripts/audit_vowel_disjoint.py "$M/check2"
diff -qr "$M/check1" "$M/check2"
cat "$M/check1/summary.csv"
"$PY" -B -m unittest discover -s tests -p test_vowel_disjoint.py
```
