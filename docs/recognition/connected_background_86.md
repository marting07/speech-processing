# 8.6 | Silencio digital y fondo acústico

[Protocolo previo](connected_background_protocol_86.md) ·
[Controles](connected_background_controls_86.sha256) ·
[Selección](connected_background_selection_86.csv) ·
[Resultados](connected_background_86.csv) ·
[Estimación](../../experiments/connected_background_86.py) ·
[Evaluador](../../scripts/benchmark_connected_background.py) ·
[Pruebas](../../tests/test_connected_background.py)

## Resultado y decisión

**Conservar C con silencio digital como referencia.** Aprender el fondo
redujo las alarmas en los fragmentos grabados y el WER sin pausa añadida,
pero ninguna de las cuatro combinaciones superó todos los criterios
previos. El modelo aprendido sustituyó la emisión del cero: no aprendió
explícitamente una segunda condición para pausas de ceros.

| HMM | Búsqueda | Bloques con palabra, digital → aprendido | Tramas de palabra, digital → aprendido |
|---|---|---:|---:|
| Discreto | Control | 450 → 63 | 3585 → 498 |
| Discreto | C | 450 → 1 | 3588 → 8 |
| Gaussiano | Control | 449 → 43 | 3580 → 339 |
| Gaussiano | C | 449 → 22 | 3580 → 176 |

Denominadores: 450 bloques de 100 ms de 260 tomas de validación y 3.600
tramas solapadas. Son fragmentos filtrados por baja energía, no grabaciones
ambientales certificadas. «Alarma» supone que el fragmento no contiene
voz. En los ceros puros de 80 ms no hubo palabras. A 240 ms el silencio
aprendido produjo palabras en las dos búsquedas gaussianas y el control
discreto, no en C discreta. El digital no falló en ninguno. No hubo
caminos imposibles.

### Palabras y pausas

Una voz sin pausa añadida, 65 secuencias y 141 palabras. S/D/I son
sustituciones, omisiones e inserciones con el fondo aprendido.

| HMM | Búsqueda | WER digital → aprendido | S / D / I | Exactas digital → aprendido |
|---|---|---:|---:|---:|
| Discreto | Control | 188,65 → 171,63 % | 53 / 1 / 188 | 1 → 1 |
| Discreto | C | 97,16 → 89,36 % | 54 / 2 / 70 | 9 → 10 |
| Gaussiano | Control | 95,74 → 89,36 % | 41 / 1 / 84 | 11 → 12 |
| Gaussiano | C | 77,30 → 72,34 % | 44 / 1 / 57 | 16 → 17 |

C gaussiana recuperó tres secuencias y perdió dos. En cambio con 240 ms
perdió 15 sin recuperar ninguna: de 18 a 3 exactas. El deterioro se ve
también al contar tramas clasificadas como palabra dentro de los huecos.

| Panel con C | HMM | Pausa | WER digital → aprendido | Tramas de palabra en pausa |
|---|---|---:|---:|---:|
| Una voz | Discreto | 80 ms | 106,38 → 96,45 % | 389 → 537 de 608 |
| Una voz | Discreto | 240 ms | 112,77 → 109,93 % | 252 → 1803 de 1824 |
| Una voz | Gaussiano | 80 ms | 73,76 → 79,43 % | 184 → 513 de 608 |
| Una voz | Gaussiano | 240 ms | 73,76 → 104,26 % | 184 → 1820 de 1824 |
| Repetición | Discreto | 80 ms | 114,00 → 101,67 % | 714 → 1058 de 1200 |
| Repetición | Discreto | 240 ms | 116,33 → 125,00 % | 492 → 3558 de 3600 |
| Repetición | Gaussiano | 80 ms | 79,00 → 88,33 % | 384 → 957 de 1200 |
| Repetición | Gaussiano | 240 ms | 79,00 → 109,67 % | 384 → 3592 de 3600 |

En los 150 pares repetidos entre voces sin pausa añadida, C discreta
pasó de 111,00 a 98,67 % de WER, pero de una a dos omisiones. C gaussiana
pasó de 77,00 a 74,00 %, con cero omisiones en ambas condiciones.

### Bordes y selección

En una voz sin pausa añadida, C discreta pasó de 0 a 15 tramas de
silencio en 165 tramas finales vigiladas. C gaussiana pasó de 0 a 2
de 155 iniciales y de 0 a 1 de 165 finales. Con 80 o 240 ms, C gaussiana
marcó 4 iniciales y 11 finales. No se puede inferir de estos conteos
cuántas consonantes se perdieron: harían falta marcas independientes.

Entrenamiento: 741 bloques de 428 tomas, 5.928 tramas. De las 480 tomas,
25 no ofrecieron recorte único aceptado. Se descartaron 7 lados cortos,
11 nulos, 26 por energía y 125 por periodicidad. Validación: 13 de 300
sin recorte aceptado, 3 lados cortos, 9 nulos, 23 por energía y 89 por
periodicidad. Cruces por cero altos en 271/741 y 169/450 bloques aceptados:
no excluyen contaminación por voz. No se ajustó el filtro tras medir.

La siguiente comparación útil es conservar el cero digital y representar
el fondo por separado, sin cambiar el coste de apertura de palabra ni
usar los límites de referencia para elegir el silencio.

## Diseño

El control de [8.3](connected_digits_83.md) y la variante C de
[8.5](connected_duration_85.md) se comparan **cada uno consigo mismo**.
Solo cambia la emisión del estado de silencio. El control usa Viterbi
8.1 y C conserva la búsqueda exacta con ln(1000) por palabra y el coste
de duración de entrenamiento. No se cambian la topología, las salidas,
las transiciones ni los modelos de los diez dígitos.

Se reproduce el desarrollo de CV7 Single Word en español. Las 480 tomas
de entrenamiento y las 300 de validación están separadas por hablante,
archivo y PCM completo. No se leen filas de prueba. No son hablantes
inéditos respecto al proyecto ni frases pronunciadas de corrido. No
sumar los dos paneles ni contar las tres pausas como réplicas independientes.

## Estimar el fondo

1. Usar el recorte histórico de energía. Si falló se mantiene la toma
   completa en reconocimiento pero se excluye del muestreo de fondo.
   Para el recorte aceptado [a,b) **con** márgenes de hasta 80 ms, tomar
   [a−1120,a−320) y [b+320,b+1120) a 8 kHz, sin rellenar. Así quedan
   40 ms adicionales de separación. No buscar otro bloque si se rechaza.
2. Excluir el cero exacto y después los bloques con alguna ventana de
   potencia media superior al 1 % del máximo de la toma. Ventanas de 240
   muestras, salto 80, ocho tramas por bloque. Para cada trama restar su
   media y comparar las dos partes solapadas con retardos de 20 a 100
   muestras. Dividir el producto escalar por el producto de sus normas;
   ignorar denominadores nulos y rechazar el bloque si algún valor llega a
   0,8. Contar aparte los aceptados con cambios de signo en al menos el
   25 % de los 799 pares de muestras. No es un clasificador de fonemas.
3. Con los bloques aceptados de **entrenamiento**, extraer MFCC v2 y usar
   las estadísticas y los 64 centroides de 8.3. Mantener el símbolo 64
   reservado al vector del cero original. En discreto contar símbolos y
   estimar p(k) = (n(k) + 0,5)/(N + 65 × 0,5). En continuo obtener por eje
   μ = Σx/N y varianza = max(0,01, Σ(x−μ)²/N). Es una única gaussiana
   diagonal; no se añaden ceros ni se mezcla con el modelo digital.
4. Crear bancos separados sin mutar el original. Extraer observaciones
   una sola vez por señal, siempre con el cuantizador histórico. Los
   decodificadores no reciben referencias, longitudes ni marcas de energía.
   La validación de fondo aplica el mismo filtro, sin actualizar parámetros.

## Lectura de los agregados

- `digital` y `learned` identifican la emisión. `control` y `C` indican la
  búsqueda. `recovered/regressed` cuentan secuencias exactas recuperadas o
  perdidas al cambiar la emisión con búsqueda fija. `gained/lost` mantienen
  la comparación histórica de C contra control con la emisión fija.
- En voz, WER y CER son fracciones y los tiempos se expresan en tramas
  de salto 10 ms. `pause_false_frames` mide tramas de palabra en pausas
  añadidas. En controles sin palabras, `quiet_false` cuenta señales con
  alguna palabra y `quiet_false_frames` las tramas ocupadas por palabras.
  `gap_ms` representa la duración del bloque si no hay voz.
- `interior` usa centros de trama en el intervalo de energía sin márgenes.
  `onset` son sus primeras cinco tramas para seis/siete y `offset` sus
  últimas cinco para seis/tres. Dividir cada total `_silence` por su propio
  `_frames`. Se excluyen las tomas sin recorte solo de este diagnóstico.
  Son indicadores indirectos de pérdida de bordes, no anotaciones de /s/.

## Reproducción

Las dos ejecuciones locales produjeron las mismas 72 filas de resultados
y dos de selección byte a byte. Se confirmó paridad en las 32 filas de
control y C de 8.5 y las 16 de Viterbi de 8.3.

Mismo entorno e [insumos privados de 8.3](connected_digits_83.md#reproducción).
No se requiere audio para las pruebas unitarias. Los destinos deben ser nuevos.

```bash
python3 -B -m unittest discover -s tests -p 'test_connected_background.py' -q
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
tmp=$(mktemp -d)
for run in a b; do
  python3 -B -m scripts.benchmark_connected_background \
    --models "$MODELS" --selection "$SELECTION" --archive "$ARCHIVE" \
    --output "$tmp/$run" || exit 1
done
diff -r "$tmp/a" "$tmp/b"
for file in connected_background_86.csv connected_background_selection_86.csv; do
  cmp "$tmp/a/$file" "docs/recognition/$file" || exit 1
done
```
