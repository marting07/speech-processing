# 8.3 | Dígitos españoles unidos a partir de grabaciones reales

**El error dominante son las palabras de más.** En 65 secuencias de una voz,
sin pausa añadida, el HMM gaussiano produjo 234 palabras frente a 141
esperadas: 94 inserciones y una omisión. El discreto produjo 353.
No se ajustaron parámetros después de ver los resultados.

[Protocolo previo](connected_digits_protocol_83.md) ·
[Controles](connected_digits_controls_83.sha256) ·
[Resultados completos](connected_digits_83.csv) ·
[Modelos y montaje](../../experiments/connected_digits_83.py) ·
[Evaluación](../../scripts/benchmark_connected_digits.py) ·
[Pruebas](../../tests/test_connected_digits.py)

## Qué se midió

Los controles sintéticos de [8.1](connected_hmm_81.md) y
[8.2](connected_metrics_82.md) permiten verificar trayectorias y errores
exactos. Aquí se cambia a **voces reales de desarrollo**, no a habla
continua natural. Los hablantes pronunciaron palabras aisladas. No existe
en este panel la coarticulación de una frase ni una anotación fonética
de cada frontera. Los silencios añadidos son ceros digitales.

- Mozilla Common Voice 7.0 Single Word, español. Se verifica la selección de
  [6.7](../recognition_67.md) sin leer filas de prueba. Se excluyen cruces
  de hablante, archivo y contenido PCM entre entrenamiento y validación.
  Solo se decodifican las 480 tomas de entrenamiento (48 por dígito, 421
  hablantes) y 300 de validación (30 por dígito, 224 hablantes). No son
  hablantes inéditos respecto a experimentos pasados.
- Recorte histórico de energía con márgenes de hasta 80 ms por lado.
  Para no perder palabras, en 25/480 y 13/300 fallos respectivamente
  se usa la toma completa. A diferencia de 6.7 no se rechazan esos clips.
  Cero ms **añadidos** no implica ausencia de silencio.
- **Una voz:** 55 secuencias de dos dígitos, nueve de tres y una de cuatro.
  De cero a nueve: 15, 12, 15, 16, 16, 12, 18, 14, 9 y 14 palabras.
- **Repeticiones:** 150 pares, 15 por dígito, con dos tomas y voces
  distintas. No hay dos tomas del mismo dígito por una voz en validación.
  Este panel reutiliza los clips del anterior y cambia también el hablante:
  no aísla el efecto de repetir. No sumar paneles ni réplicas de pausa.

## Cómo se reconoció

1. Verificar el manifiesto, los prefijos y el PCM con el lector de 6.7.
   Generar MFCC v2 de cada toma de entrenamiento, incluidos C0 y otros
   14 coeficientes, Hamming de 240 muestras y salto 80, preénfasis 0,97.
   Aplicar solo estadísticas de entrenamiento. No cargar modelos históricos.
2. Entrenar en memoria dos bancos de diez HMM izquierda-derecha de cinco
   estados. El discreto cuantiza con un codebook nuevo de 64 centroides
   más un símbolo reservado al vector del cero digital. El gaussiano usa
   covarianza diagonal. Añadir en cada caso el silencio de un estado del
   protocolo. Este control de ceros no representa ruido de habitación.
3. Unir las ondas y extraer una sola matriz MFCC por montaje. No reiniciar
   el preénfasis ni las ventanas en las uniones. Viterbi recibe solo los
   modelos, la observación completa y la etiqueta de silencio. No conoce
   la longitud en palabras, los límites ni el texto.
4. Evaluar con 8.2. El control con cortes usa las mismas tramas, una
   decisión Forward por intervalo, sin volver a estimar los MFCC. Cambian
   tanto las restricciones como el criterio de puntuación: la diferencia
   no mide exclusivamente segmentación. El alineamiento de mínimo coste
   puede incluir una inserción y una omisión aun con igual longitud.

## Resultados de desarrollo

WER = 100 × (sustituciones + omisiones + inserciones) / palabras de referencia.
Puede superar el 100 %. «Exactas» cuenta secuencias completas de Viterbi.
El CSV incluye CER sin espacios, tiempos en tramas de 10 ms para palabras
alineadas correctas y conteos de falsas alarmas. No hubo fallos de camino.

| Una voz (141 palabras) | Pausa añadida | S / D / I | Exactas | WER Viterbi | WER con cortes |
|---|---:|---:|---:|---:|---:|
| Discreto | 0 ms | 50 / 2 / 214 | 1/65 | 188,65 % | 39,72 % |
| Discreto | 80 ms | 54 / 1 / 231 | 1/65 | 202,84 % | 40,43 % |
| Discreto | 240 ms | 53 / 1 / 243 | 1/65 | 210,64 % | 40,43 % |
| Gaussiano | 0 ms | 40 / 1 / 94 | 11/65 | 95,74 % | 31,21 % |
| Gaussiano | 80 ms | 36 / 1 / 106 | 10/65 | 101,42 % | 31,21 % |
| Gaussiano | 240 ms | 36 / 1 / 106 | 10/65 | 101,42 % | 31,21 % |

| Repeticiones (300 palabras) | Pausa añadida | S / D / I | Exactas | WER Viterbi | WER con cortes |
|---|---:|---:|---:|---:|---:|
| Discreto | 0 ms | 124 / 0 / 465 | 2/150 | 196,33 % | 35,67 % |
| Discreto | 80 ms | 124 / 0 / 506 | 1/150 | 210,00 % | 36,67 % |
| Discreto | 240 ms | 119 / 0 / 514 | 2/150 | 211,00 % | 36,67 % |
| Gaussiano | 0 ms | 94 / 0 / 210 | 26/150 | 101,33 % | 32,33 % |
| Gaussiano | 80 ms | 89 / 0 / 235 | 22/150 | 108,00 % | 32,33 % |
| Gaussiano | 240 ms | 89 / 0 / 235 | 22/150 | 108,00 % | 32,33 % |

Ningún modelo emitió palabras ante los controles de silencio puro de 80
y 240 ms. Sin embargo, en las uniones de una voz el gaussiano asignó
voz a 184/608 y 184/1.824 tramas de pausa respectivamente. El discreto,
a 337/608 y 228/1.824. Las ventanas pueden cruzar las uniones. Estos
conteos no localizan las inserciones: una palabra correcta también puede
invadir una pausa. El siguiente diagnóstico debe localizar reinicios y
duraciones antes de cambiar el coste de abrir palabra.

## Reproducción

Entorno del proyecto y FFmpeg compatible con las huellas históricas.
`MODELS` es el directorio con el manifiesto de energía v1 (solo metadatos),
`SELECTION` es `selection-v1.json` y `ARCHIVE` el tar.gz oficial autorizado.
No se distribuyen esos insumos. Las pruebas unitarias no los requieren.

```bash
python3 -B -m unittest discover -s tests -p 'test_connected_digits.py' -q
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
tmp=$(mktemp -d)
for run in a b; do
  python3 -B -m scripts.benchmark_connected_digits \
    --models "$MODELS" --selection "$SELECTION" --archive "$ARCHIVE" \
    --output "$tmp/$run" || exit 1
done
cmp "$tmp/a/connected_digits_83.csv" "$tmp/b/connected_digits_83.csv"
cmp "$tmp/a/connected_digits_83.csv" docs/recognition/connected_digits_83.csv
```

El evaluador exige un destino nuevo y verifica los controles antes y
después. Las dos corridas locales dieron 28 filas idénticas byte a byte.
Solo se guardan agregados. No se cambia el reconocimiento de escritorio.
