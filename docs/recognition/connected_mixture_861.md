# 8.6.1 | Un estado de silencio con dos componentes

[Protocolo previo](connected_mixture_protocol_861.md) ·
[Huellas](connected_mixture_controls_861.sha256) ·
[Resultados completos](connected_mixture_861.csv) ·
[Emisiones y búsqueda](../../experiments/connected_mixture_861.py) ·
[Evaluación](../../scripts/benchmark_connected_mixture.py) ·
[Pruebas](../../tests/test_connected_mixture.py)

## Resultado y decisión

**Mantener C digital como referencia para 8.7.** La mezcla redujo el WER
frente a digital en las 24 condiciones con voz y no produjo palabras en los
ceros puros de 80 ni de 240 ms. Solo el control discreto superó todos los
criterios respecto a su propio punto de partida. Esto no lo hace el más
preciso: en una voz sin pausa añadida su WER mixto fue 182,98 %, frente a
71,63 % para C gaussiana. No hubo fallos de camino.

### Fondo grabado

Bloques con alguna palabra sobre **450** candidatos a fondo (260 tomas).
Las alarmas bajan respecto a digital pero suben frente a fondo solo.

| HMM | Búsqueda | Digital | Fondo | Mixto | Tramas espurias mixtas / 3600 |
|---|---|---:|---:|---:|---:|
| Discreto | Control | 450 | 63 | 199 | 1581 |
| Discreto | C | 450 | 1 | 3 | 24 |
| Gaussiano | Control | 449 | 43 | 53 | 422 |
| Gaussiano | C | 449 | 22 | 23 | 184 |

### WER con C

Porcentajes de error sobre 141 palabras en 65 secuencias de una voz o
300 palabras en 150 pares de voces distintas. La última columna cuenta
secuencias completas correctas, no palabras.

| Panel | HMM | Pausa | Digital | Fondo | Mixto | Exactas digital → mixto |
|---|---|---:|---:|---:|---:|---:|
| Una voz | Discreto | 0 ms | 97,16 | 89,36 | 94,33 | 9 → 9 |
| Una voz | Discreto | 80 ms | 106,38 | 96,45 | 100,71 | 8 → 8 |
| Una voz | Discreto | 240 ms | 112,77 | 109,93 | 102,13 | 8 → 9 |
| Una voz | Gaussiano | 0 ms | 77,30 | 72,34 | 71,63 | 16 → 17 |
| Una voz | Gaussiano | 80 ms | 73,76 | 79,43 | 68,79 | 18 → 18 |
| Una voz | Gaussiano | 240 ms | 73,76 | 104,26 | 68,79 | 18 → 18 |
| Repetición | Discreto | 0 ms | 111,00 | 98,67 | 103,33 | 19 → 23 |
| Repetición | Discreto | 80 ms | 114,00 | 101,67 | 105,00 | 18 → 25 |
| Repetición | Discreto | 240 ms | 116,33 | 125,00 | 107,33 | 16 → 27 |
| Repetición | Gaussiano | 0 ms | 77,00 | 74,00 | 75,00 | 41 → 42 |
| Repetición | Gaussiano | 80 ms | 79,00 | 88,33 | 75,00 | 40 → 41 |
| Repetición | Gaussiano | 240 ms | 79,00 | 109,67 | 75,00 | 40 → 41 |

En una voz a 240 ms, C gaussiana asignó voz a 86/1824 tramas de pausa,
frente a 184 con digital y 1820 con fondo. Respecto a digital, pasó de
33 sustituciones, una omisión y 70 inserciones a 37, una y 59. Recuperó
dos secuencias exactas pero perdió otras dos. Un menor WER no implica
que aumenten las secuencias exactas.

### Límites de aceptación

La única causa de rechazo fue superar en más de un punto porcentual
la fracción de silencio en al menos uno de los bordes vigilados. Ejemplos
en pares repetidos con 240 ms añadidos (290 tramas por extremo, cero
asignadas a silencio por el modelo digital):

- C discreta: 8 finales con la mezcla.
- Control gaussiano: 12 iniciales.
- C gaussiana: 11 iniciales y 6 finales.

No se ajustaron pesos con estos resultados. Estas cifras no demuestran
que se hayan borrado fonemas; miden una señal de riesgo de recorte. El
contraste se cierra sin sustituir los controles ni cambiar la aplicación.

## Cómo se calcula

1. Reproducir la [selección de 8.6](connected_background_86.md) en CV7
   Single Word español. Entrenamiento: 480 tomas y 741 bloques de fondo
   extraídos fuera de los recortes. Validación: 300 tomas y 450 bloques
   filtrados por las mismas reglas. No usar filas de prueba ni cambiar
   ajustes después de observar validación.
2. Ajustar una sola vez los HMM de palabra y de fondo, el codebook, las
   estadísticas MFCC y las duraciones con entrenamiento. Usar una matriz
   de observaciones por señal. Conservar el símbolo 64 para el cero digital.
3. En cada trama t, para el símbolo observado k, calcular la probabilidad
   mixta (p₀(k) + p₁(k))/2. Para el vector x, evaluar por separado las dos
   gaussianas diagonales multivariantes y usar (f₀(x) + f₁(x))/2. No se
   promedian los parámetros gaussianos ni se mezclan ejes individuales.
4. Si a y b son los logaritmos de ambas emisiones, usar m = max(a,b)
   y calcular m + ln(1 + exp(min(a,b) − m)) − ln(2). Si ambas son
   imposibles, conservar −∞. La mezcla es por trama, no por segmento:
   no se elige un componente ganador ni se consulta el tipo de pausa.
5. Cambiar únicamente la columna de silencio en la matriz de puntuaciones
   de la red de [8.1](connected_hmm_81.md). No se duplican estados ni
   arcos. Los dos extremos se ejecutan con el código original de 8.6.
   Para la mezcla se evalúan las recurrencias sobre la matriz ya calculada.
   El control conserva el orden de arcos en empates. La búsqueda C conserva
   todos los inicios hasta el cierre y reutiliza los costes y retroceso de
   [8.5](connected_duration_85.md), incluida la penalización ln(1000).
6. Comprobar el máximo y la trayectoria frente a una enumeración de
   segmentos y divisiones entre estados en 124 ejemplos pequeños. Para
   ambos decodificadores comprobar también que dos componentes idénticos
   recuperan segmentos y puntuaciones de cada extremo. Ninguna búsqueda
   recibe fronteras, transcripciones, etiquetas de pausa o longitud objetivo.

## Cómo leer los resultados

El CSV separa las emisiones `digital`, `learned` y `mixed` para cada HMM
y búsqueda. Las tasas son fracciones; los errores de tiempo son tramas
de salto 10 ms solo para aciertos alineados. `recovered/regressed`
compara secuencias exactas con el silencio digital de la misma búsqueda;
`gained/lost` compara C con el control bajo la misma emisión. Las regiones
energéticas se puntúan después de decodificar. Las primeras cinco tramas
de seis/siete y las últimas cinco de seis/tres son aproximaciones a los
bordes, no anotaciones de consonantes.

Los bloques de 100 ms son candidatos a fondo, no muestras certificadas
sin voz. Los ceros puros de 80 y 240 ms se informan aparte. Las tomas
aisladas unidas no representan habla continua natural y se reutilizan
entre paneles y pausas. No sumar réplicas como hablantes independientes.

## Reproducción

Las dos ejecuciones locales produjeron las mismas 108 filas byte a byte.
Se exigió paridad de las dos filas de selección y los 72 agregados de
8.6, las 32 filas de 8.5 y las 16 de 8.3 antes de escribir resultados.

Usar entorno, FFmpeg e [insumos privados de 8.3](connected_digits_83.md#reproducción).
Solo las pruebas unitarias se pueden ejecutar sin el corpus. Usar destinos
nuevos; el evaluador no guarda modelos, audio o identificadores.

```bash
python3 -B -m unittest discover -s tests -p 'test_connected_mixture.py' -q
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
tmp=$(mktemp -d)
for run in a b; do
  python3 -B -m scripts.benchmark_connected_mixture \
    --models "$MODELS" --selection "$SELECTION" --archive "$ARCHIVE" \
    --output "$tmp/$run" || exit 1
done
diff -r "$tmp/a" "$tmp/b"
cmp "$tmp/a/connected_mixture_861.csv" docs/recognition/connected_mixture_861.csv
```
