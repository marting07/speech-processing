# 8.4 | ¿Dónde aparecen las palabras de más?

**Las uniones no bastan para explicar las inserciones.** En el panel de
una voz sin pausa añadida, al reiniciar Viterbi por toma el gaussiano
emitió dos o más palabras en 74/141 tomas (52,5 %) y el discreto en
123/141 (87,2 %). Cada toma contenía un solo dígito de referencia.
No se cambiaron costes, modelos ni cortes para obtener este resultado.

[Protocolo previo](connected_insertions_protocol_84.md) ·
[Controles congelados](connected_insertions_controls_84.sha256) ·
[Resumen](connected_insertions_84.csv) · [Eventos](connected_events_84.csv) ·
[Análisis](../../experiments/connected_insertions_84.py) ·
[Evaluación](../../scripts/benchmark_connected_insertions.py) ·
[Pruebas](../../tests/test_connected_insertions.py)

## Comparación emparejada

Reproducir [8.3](connected_digits_83.md) con desarrollo CV7 Single Word en
español: 480 tomas de entrenamiento, 300 de validación. Regenerar los dos
bancos HMM y el codebook una vez por corrida, en memoria. Para cada montaje:

1. Extraer una matriz MFCC completa. Ejecutar [Viterbi 8.1](connected_hmm_81.md)
   sin fronteras, número de palabras ni etiquetas verdaderas (`joined`).
2. Usar los centros de trama de 8.3 para separar la misma observación en
   intervalos de toma. Omitir las pausas añadidas, reiniciar el mismo
   Viterbi en cada intervalo y dejarlo emitir cero o más palabras
   (`per_take`). No confundir con Forward de cortes conocidos de 8.3,
   que impone una decisión por intervalo.
3. Puntuar con [8.2](connected_metrics_82.md) por montaje o por toma.
   Contar inserciones (I), sustituciones (S), omisiones (D) y aciertos (C).
   Verificar emitidas = referencias + I − D. El control cambia los
   extremos del camino y del alineamiento; las ventanas que cruzan uniones
   siguen presentes. No es una comparación con audio aislado reextraído.

| Panel | HMM | Pausa (ms) | I juntas | I por toma¹ | Tomas con varias palabras |
|---|---|---:|---:|---:|---:|
| Una voz | Discreto | 0 | 214 | 238 | 123/141 |
| Una voz | Discreto | 80 | 231 | 237 | 123/141 |
| Una voz | Discreto | 240 | 243 | 237 | 123/141 |
| Una voz | Gaussiano | 0 | 94 | 104 | 74/141 |
| Una voz | Gaussiano | 80 | 106 | 102 | 73/141 |
| Una voz | Gaussiano | 240 | 106 | 102 | 73/141 |
| Repetición | Discreto | 0 | 465 | 517 | 262/300 |
| Repetición | Discreto | 80 | 506 | 509 | 261/300 |
| Repetición | Discreto | 240 | 514 | 509 | 261/300 |
| Repetición | Gaussiano | 0 | 210 | 223 | 155/300 |
| Repetición | Gaussiano | 80 | 235 | 224 | 156/300 |
| Repetición | Gaussiano | 240 | 235 | 224 | 156/300 |

¹ Total al reiniciar por toma, no promedio. Una voz: 65 secuencias de dos
a cuatro dígitos. Repetición: 150 pares del mismo dígito con voces distintas.
Los paneles comparten tomas y las pausas son réplicas; no sumar filas.
No hubo caminos fallidos. Estos montajes no equivalen a frases naturales.

## Localización

Sobre la rejilla de 8 kHz, la trama t se asigna por su centro 120 + 80t.
Se recupera el intervalo de energía antes del margen, se comprueba el
recorte contra la onda usada y se distinguen márgenes anterior y posterior,
tomas sin recorte (`full`) y ceros añadidos (`pause`). No se atribuye
una frontera fonética a estos límites. Tras alinear sin silencios, para
cada predicción [a,b) se cuentan el inicio a, el centro ⌊(a+b−1)/2⌋
y todas sus tramas por región. Las omisiones no tienen trayectoria.

| Una voz, 0 ms, juntas | I | Margen anterior | Interior | Margen posterior | Sin recorte |
|---|---:|---:|---:|---:|---:|
| Discreto | 214 | 13 | 124 | 27 | 50 |
| Gaussiano | 94 | 9 | 52 | 4 | 29 |

Más de la mitad de los centros están en el interior, pero **no significa
que el interior concentre más errores por unidad de tiempo**: ya ocupa
6.689 de 10.815 tramas. Las tomas sin recorte ocupan 2.106 tramas y
merecen seguimiento separado. En el gaussiano con 80 o 240 ms añadidos,
17 de 106 inserciones empiezan en la pausa, pero ninguna tiene el centro
allí. Distinguir el inicio y el centro evita atribuir toda la palabra al
silencio.

## Reinicios y duración

En el mismo panel sin pausa, 65/94 inserciones gaussianas siguen de
inmediato a una palabra y 29 son iniciales. En el discreto son 172/214
tras palabra, 40 iniciales y dos tras silencio. Un reinicio correcto
también conecta palabras; una inserción inicial no es un reinicio.
El desempate del alineamiento puede mover la edición entre repeticiones.

| HMM y edición | Palabras | Tramas por palabra | E1 | E2 | E3 | E4 | E5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Discreto C | 89 | 36,82 | 4,24 | 3,47 | 4,71 | 8,89 | 15,52 |
| Discreto I | 214 | 28,62 | 3,55 | 4,87 | 6,12 | 8,25 | 5,84 |
| Gaussiano C | 100 | 54,43 | 11,58 | 11,81 | 13,58 | 11,28 | 6,18 |
| Gaussiano I | 94 | 39,17 | 12,00 | 5,77 | 6,39 | 7,64 | 7,37 |

Cada media divide el total de tramas de la columna por las palabras de
esa fila; salto de 10 ms, no ventanas independientes. Las diferencias
más visibles son E5 en el discreto y E2/E3 en el gaussiano. Las palabras
y posiciones no están emparejadas por clase: estas medias no prueban una
causa ni son umbrales. En 8.5 comparar por separado la penalización por
apertura y la duración aprendida solo en entrenamiento, vigilando omisiones
y repeticiones frente a 8.3.

## Reproducción

Mismo entorno, FFmpeg e [insumos privados de 8.3](connected_digits_83.md#reproducción).
Las pruebas unitarias no requieren el corpus. Elegir destinos nuevos.

```bash
python3 -B -m unittest discover -s tests -p 'test_connected_insertions.py' -q
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
tmp=$(mktemp -d)
for run in a b; do
  python3 -B -m scripts.benchmark_connected_insertions \
    --models "$MODELS" --selection "$SELECTION" --archive "$ARCHIVE" \
    --output "$tmp/$run" || exit 1
done
diff -r "$tmp/a" "$tmp/b"
for file in connected_insertions_84.csv connected_events_84.csv; do
  cmp "$tmp/a/$file" "docs/recognition/$file" || exit 1
done
```

Se exige paridad de las 12 filas Viterbi con voz y las cuatro de silencio
puro de 8.3 antes de escribir las 24 filas de resumen y 72 de eventos.
Las dos ejecuciones locales produjeron tablas idénticas byte a byte.
Solo agregados, sin audio, modelos ni identificadores.
