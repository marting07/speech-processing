# Etapa 4.3: piloto en voz humana y espacio vocálico

**Qué se validó:** ejecución de [LPC multiorden](multiorder.md) sobre audio real,
cobertura y estabilidad ante ruido añadido. **Qué falta:** medir exactitud con
límites fonéticos y frecuencias de referencia independientes. MSWC proporciona
palabra e ID de hablante, no esas anotaciones. No extrapolar los porcentajes de
acierto del sintetizador a estas voces. Los tres estimadores permanecen congelados.

![Proyección F1 y F2 del piloto](vowel_space.png)

## Interfaz

Abrir **Mode > Signal Laboratory > Vowel space 4.3**. Importar un WAV o sintetizar
una vocal. La zona naranja es el intervalo local de 70 ms. Se puede buscar en
toda la vista o en la primera o última mitad de su parte activa. Pulsar en la
onda centra la selección manual, limitada a los extremos del audio disponible.
El intervalo se muestra en segundos respecto del archivo. El análisis usa
siempre 30 ms, salto 10 ms y Hamming. El selector Pilot cambia solo los datos
agregados de fondo, no modifica el audio actual ni su estimación.

El diamante es la mediana del intervalo actual. Los puntos son medianas del
piloto, con barras entre los cuartiles 25 y 75. F2 desciende hacia la derecha
y F1 crece hacia abajo. El mapa no clasifica vocales. No requiere acceso al
corpus para abrirse: utiliza el [CSV agregado](vowel_space_pilot.csv).

## Protocolo de desarrollo

1. Solo mswc_microset/es/es_dev.csv, 3387 filas. De las palabras indicadas
   abajo, elegir 30 enlaces únicos válidos por palabra con ID SPEAKER no vacío,
   sin repetirlo entre palabras. Ordenar por SHA-256 de "vowels-43:" seguido
   de LINK. Comprobar que cada archivo es local y rechazar duplicados de audio
   decodificado. Se obtuvieron 150 clips de 150 IDs según el corpus. No se afirma
   que sean personas inéditas frente a experimentos anteriores.
2. FFmpeg local (9.0.2 en la ejecución) solo decodifica Opus a PCM mono de 48 kHz.
   Remuestreo sinc propio a 8 kHz. No se leen reservas, no se entrena, no se
   graba audio y no se escriben clips, identificadores ni predicciones individuales.
3. En el original, quitar la media por trama y buscar cinco tramas consecutivas
   con energía al menos 1 % del máximo y autocorrelación normalizada máxima
   ≥0,5 en retardos de 16 a 100 muestras. Rechazar si el pico de energía media
   cuadrática es inferior a 1e-8. Maximizar la media de energía por periodicidad
   dentro del grupo. Para primera/última mitad comparar el centro del grupo con
   el punto medio entre primera y última trama activas. Este detector no consulta
   estimaciones LPC. No sustituir clips omitidos.
4. Congelar la ventana y añadir a todo el clip ruido gaussiano centrado y
   escalado por energía en esa ventana a 20 y 10 dB. Misma realización entre
   métodos y niveles, semilla 95000007 + 31 por índice de selección desde cero.
   Son niveles relativos al audio observado, no SNR del habla limpia.
5. Fusion, Hybrid y 8 fijo reciben exactamente las mismas muestras con hasta
   100 ms de historia anterior. Descartar esa historia al puntuar. Tomar las
   medianas de F1, F2 y F3 si hay tripleta completa en al menos tres tramas
   y en más de la mitad de la ventana. Una observación por clip. Los controles
   ruidosos no miden la robustez del localizador de núcleos, que no se repite.

| Vocal supuesta | Palabra | Región | Casos comunes en original | F1 Fusion | F2 Fusion |
|---|---|---|---:|---:|---:|
| a | ciudad | última mitad | 27 | 581 | 1595 |
| e | tres | completa | 26 | 453 | 1796 |
| i | vida | primera mitad | 29 | 319 | 2301 |
| o | dos | completa | 25 | 481 | 1361 |
| u | uno | primera mitad | 23 | 352 | 1664 |

Las medianas están en Hz. Una palabra por vocal confunde vocal, contexto y
composición de hablantes. Una ventana puede contener otra vocal, una consonante
sonora o un recorte. No hay normalización por hablante: hay un clip por ID.
En «uno» se omitió un clip por falta de ventana. Para /u/ el intervalo
intercuartílico de F2 fue 1219 a 2318 Hz con Fusion. Conviene revisar estos
núcleos a ciegas antes de interpretar el solapamiento.

## Resultados y sesgo de cobertura

| Condición | Fusion | Hybrid | Orden 8 | Comunes a los tres en esa condición |
|---|---:|---:|---:|---:|
| Original | 149/150 | 149/150 | 130/150 | 130 |
| +20 dB | 149/150 | 149/150 | 90/150 | 90 |
| +10 dB | 149/150 | 149/150 | 76/150 | 76 |

Cambio absoluto mediano en Hz de la estimación de cada clip respecto a la
del **mismo método** en el original. Menos cambio indica estabilidad, no
necesariamente acierto. No comparar poblaciones distintas como si fueran iguales.

| Ruido | Muestra emparejada | Método | F1 | F2 | F3 |
|---|---|---|---:|---:|---:|
| 20 dB | Fusion y Hybrid, 149 | Fusion | 11,71 | 41,74 | 99,59 |
| 20 dB | Fusion y Hybrid, 149 | Hybrid | 11,75 | 38,95 | 112,98 |
| 10 dB | Fusion y Hybrid, 149 | Fusion | 15,29 | 122,80 | 273,77 |
| 10 dB | Fusion y Hybrid, 149 | Hybrid | 21,72 | 127,58 | 280,27 |
| 20 dB | Tres métodos, 85 | Fusion | 6,65 | 21,29 | 73,65 |
| 20 dB | Tres métodos, 85 | Hybrid | 9,18 | 22,49 | 61,65 |
| 20 dB | Tres métodos, 85 | Orden 8 | 8,87 | 35,66 | 53,24 |
| 10 dB | Tres métodos, 66 | Fusion | 13,44 | 80,08 | 203,91 |
| 10 dB | Tres métodos, 66 | Hybrid | 15,84 | 65,34 | 138,44 |
| 10 dB | Tres métodos, 66 | Orden 8 | 29,77 | 105,64 | 219,23 |

Se añadió el contraste directo Fusion/Hybrid tras observar las omisiones del
orden 8. Las conclusiones sobre F3 cambian con la intersección: con 149 casos
Fusion se desplaza menos; al exigir también detección del 8, Hybrid se desplaza
menos. No se eligió un ganador ni se reajustaron parámetros.

En el CSV, windows cuenta intervalos disponibles; detected cuenta tramas con
tripleta y tokens los intervalos medibles. common es la intersección de los tres
en una condición, usada en el mapa. paired exige los tres en original y ruido;
paired_fh exige solo Fusion y Hybrid en ambos. shift y shift_fh son las medianas
de cambios en esas dos intersecciones. Los campos de exactitud quedan vacíos en
el piloto. Las filas all ya contienen todas las vocales.

## Reproducción y validación anotada

[Script](../scripts/benchmark_vowel_space.py) · [DSP](../signal_lab/vowel_space.py) ·
[Vista](../signal_lab/vowel_space_view.py) · [Pruebas](../tests/test_vowel_space.py)

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
.venv/bin/python -B scripts/benchmark_vowel_space.py --mswc-dev | cmp - docs/vowel_space_pilot.csv
.venv/bin/python -B scripts/plot_vowel_space.py > /tmp/vowel_space_preview.png
.venv/bin/python -B -m unittest discover -s tests -p test_vowel_space.py
```

Para evaluar exactitud, preparar en un directorio privado un manifiesto UTF-8
y WAV PCM autorizados con intervalos y medianas de referencia independientes,
sin mirar las salidas de los estimadores. Ejemplo ficticio, no usar como etiqueta
de una grabación real:

```csv
wav,speaker,vowel,start_ms,end_ms,f1,f2,f3
audio/ejemplo.wav,s01,a,150,250,730,1380,2650
```

```sh
.venv/bin/python -B scripts/benchmark_vowel_space.py --annotated /ruta/privada/vocales.csv
```

Rutas dentro del directorio del manifiesto. Intervalos de al menos 50 ms,
final exclusivo; una tripleta de referencia por intervalo, no por trama.
Se rechazan duplicados exactos, valores fuera de orden y etiquetas ajenas a
a/e/i/o/u. El análisis no necesita FFmpeg con WAV PCM. El MAE se calcula
sobre intervalos medidos; joint_100 cuenta aciertos simultáneos a ±100 Hz,
dividir por clips para incluir omisiones. Se ponderan intervalos, no hablantes.
Esta vía se probó con WAV sintéticos; no se ha ejecutado con anotaciones humanas.
