# 7.2 | Cierre técnico de transformación de voz

**En limpio, 7.1 se acercó más que PSOLA a la envolvente solicitada en
960 de 960 comparaciones.** Con ruido hay excepciones, especialmente en
la ruta que baja el tono y alarga la señal. Se cierra la evaluación técnica,
no la escucha humana. No se cambió el audio de 7.1, ni PSOLA, ni el
seguimiento, ni el reconocimiento.

[Protocolo previo](transformation_closure_protocol_72.md) ·
[Huellas](transformation_closure_controls_72.sha256) ·
[Agregados por vocal](transformation_closure_72.csv) ·
[Medición](../signal_lab/transformation_closure.py) ·
[Evaluador](../scripts/benchmark_transformation_closure.py)

## Resultados por ruta

Tono p, duración d y escala de formantes f son multiplicadores, no hercios
ni semitonos. Cada celda de las tres últimas columnas muestra **cuántas de
240 señales mejoran** y, entre paréntesis, la **mediana de la reducción
del error en dB** frente a PSOLA con el mismo p y d. Un número negativo
significa más error. Son los mismos 240 diseños en cuatro rutas y tres
niveles de ruido, no 2880 observaciones independientes.

| p | d | f | Limpio | 20 dB | 10 dB |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0,90 | 240 (+2,95) | 194 (+0,62) | 212 (+0,28) |
| 1 | 1 | 1,10 | 240 (+3,07) | 240 (+1,38) | 240 (+0,80) |
| 0,80 | 1,25 | 0,90 | 240 (+3,48) | 144 (+0,26) | 119 (−0,007) |
| 1,25 | 0,80 | 1,10 | 240 (+2,80) | 240 (+1,16) | 239 (+0,66) |

La diferencia mediana de −0,007 dB es prácticamente nula y no demuestra
una degradación audible. En esa ruta a 10 dB hubo 119 mejoras y 121
pérdidas; solo 4/48 mejoras en /o/ y 0/48 en /u/. A 20 dB fueron 5/48 y
0/48 respectivamente. No se extrapola el resultado limpio al ruido.

Una segunda comparación pregunta si la salida queda más cerca de la
envolvente objetivo que de la original, no si supera a PSOLA. En limpio
los conteos son 240, 240, 237 y 240, en el orden de la tabla. A 10 dB son
101, 151, 99 y 160. Por ejemplo, en la primera ruta a 10 dB hay mejora
relativa en 212 señales pero solo 101 se parecen más al objetivo que al
original. El valor absoluto del error también importa: su mediana en esa
ruta pasa de 1,09 dB en limpio a 10,69 dB a 10 dB de SNR.

## Medición independiente de los polos

1. Generar los [diseños de 4.7](../signal_lab/controlled_speech.py) en el
   orden original. Agrupar las versiones limpia, 20 y 10 dB antes de
   distribuir el trabajo. El ruido y la ganancia son comunes por diseño.
   Cada transformador recibe solo su onda y sus parámetros. La entrada
   limpia se usa como referencia del evaluador en los tres niveles.
2. Recortar el tramo estable a partir de la muestra 1280 en la referencia
   y round(1280·d) en ambas salidas. A 8 kHz, tomar tramas completas de
   240 muestras cada 80, centrar, aplicar Hamming y completar con ceros
   hasta 512. Usar la FFT propia y promediar el módulo al cuadrado de los
   257 bins no negativos sobre las tramas. No aplicar preénfasis ni LPC.
3. Para cada frecuencia ν, ponderar las potencias con
   max(0, 1 − |ν−ν'|/200) y dividir por la suma de pesos. Convertir
   a 10 log10 respecto al máximo con suelo de −80 dB. Es una aproximación
   a la envolvente que puede retener estructura armónica, no una medida
   de la posición física del tracto.
4. Usar bins de 150 a 3400 Hz. Interpolar linealmente en la curva limpia
   a ν/f y quitar la media de cada curva en la banda evaluada. Calcular
   la raíz de la media de diferencias cuadráticas con ese objetivo.
   En el CSV, `base_db` y `error_db` son medianas de distancias;
   `gain_db` es la mediana de las diferencias emparejadas, no la resta
   de las medianas. `wins`, `losses` y `ties` usan tolerancia 1e-8 dB;
   `nearer_target` compara la salida con objetivo y original.
5. Los cuatro grupos limpios superan la mayoría estricta en ambos
   contrastes. No se fija un umbral retrospectivo para las vocales ni
   las mezclas. Al usar una referencia limpia, el error con ruido incluye
   el ruido residual, no solo el cambio de escala.

## Tono, duración y señales de artefactos

- Longitud exacta y marcas idénticas al control en 2880 comparaciones.
  Escala 1 reproduce PSOLA. Sin picos sobre 1; máximo de 7.1: 0,9385.
- YIN 40/10 ms, ±5 % del barrido pedido, ausencias como errores, como en
  [7.1](transformation_71.md). Se cumplen los 12 objetivos globales de
  F0: ≥90 % en limpio y ≥75 % con ruido. El mínimo fue 3211/3840
  (83,62 %) en la cuarta ruta a 10 dB. Los recuentos de tono y los
  picos se contrastan con 7.1, también para el control.
- La tercera ruta conserva 71/1680 detecciones anticipadas en limpio,
  45/1680 a 20 dB y 13/1680 a 10 dB, iguales a PSOLA. No se corrigen
  ni se cuentan como aciertos de F0.
- Para cada onda desde round(640·d) dividir el mayor salto absoluto entre
  muestras consecutivas por el RMS de ese intervalo. `jump_delta` y
  `jump_delta_p95` describen el cambio 7.1 menos PSOLA. En limpio la
  mediana aumenta 0,194 y 0,143 en las rutas con f=1,10. Un salto también
  depende del contenido de altas frecuencias. No prueba la presencia
  de clics ni su ausencia. No se mide inteligibilidad ni WER.

## Reproducción

Desde la raíz con el entorno del proyecto:

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
tmp=$(mktemp -d)
python3 -B -m scripts.benchmark_transformation_closure "$tmp/a" --workers 7
python3 -B -m scripts.benchmark_transformation_closure "$tmp/b" --workers 4
diff -r "$tmp/a" "$tmp/b"
cmp "$tmp/a/transformation_closure_72.csv" docs/transformation_closure_72.csv
python3 -B -m unittest discover -s tests -p 'test_transformation_closure.py' -q
python3 -B -m scripts.listen_transformation --check
```

Dos ejecuciones locales idénticas: 72 filas, 12 totales y sus desgloses.
No sumar totales y vocales. Se rechazan destinos existentes.

## Escucha ciega pendiente

El [ejercicio local](../scripts/listen_transformation.py) genera cinco
vocales sintéticas limpias con fricación, 115 Hz nominales, semillas
720001 a 720005. Cada vocal tiene cuatro pares 7.1/PSOLA. Las primeras
dos rutas comparten el mismo control, que se incluye dos veces. Una
ganancia común limita el pico a 0,95. El orden se aleatoriza y no se
muestran los métodos durante la sesión. El tono y la duración pueden
dar pistas; no es un ensayo de doble ciego.

`--check` no reproduce ni guarda respuestas. Para una sesión humana,
elegir un nombre nuevo y un volumen cómodo:

```bash
python3 -B -m scripts.listen_transformation --session voz_72_01
```

Pulsar Intro para escuchar o repetir. Puntuar de 1 a 5 naturalidad,
limpieza de transitorios y continuidad, en ese orden. Un cambio de tono
pedido no es por sí mismo un defecto. Escribir `q` cancela sin guardar.
Solo al completar los 40 estímulos se crea
`private_experiments/voz_72_01/scores.csv`. No se graba audio. Comparar
respuestas dentro de cada vocal y ruta, sin publicar datos privados.
