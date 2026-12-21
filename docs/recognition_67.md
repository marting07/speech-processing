# 6.7 | ¿Mejorar la señal mejora el reconocimiento?

Evaluación **de desarrollo**, no confirmación con participantes nuevos.
Se comparan filtros antes de la segmentación, sin reentrenar ni cambiar
el reconocedor de escritorio. La referencia de cada filtro es su propia
mezcla sin procesar, no el resultado histórico sobre prueba.

[Protocolo previo](recognition_protocol_67.md) ·
[Controles](recognition_controls_67.sha256) ·
[Selección e inferencia](../experiments/frozen_digits_67.py) ·
[DTW](../experiments/recognition_dtw_67.c) ·
[Evaluador](../scripts/benchmark_recognition_67.py)

## Qué cambió

**Los siete filtros mejoraron el promedio de los tres reconocedores,
pero una mejor SNR no garantiza un acierto.** Los resultados siguientes
son Top-1 (%) sobre 300 grabaciones repetidas en seis condiciones.
Sin ruido añadido, DTW obtuvo 249/300 (83,00 %), HMM continuo 257/300
(85,67 %) y CNN temporal 258/300 (86,00 %), incluidos los 13 rechazos.

[Resumen y bootstrap](recognition_summary_67.csv) ·
[Condiciones y macro-F1](recognition_conditions_67.csv) ·
[Confusiones por palabra](recognition_words_67.csv)

| Un canal con calibración | DTW | HMM continuo | CNN temporal |
|---|---:|---:|---:|
| Sin filtrar | 41,39 | 45,78 | 64,44 |
| Sustracción de magnitud | 60,44 | 66,67 | 78,11 |
| Sustracción de potencia | 52,28 | 62,67 | 73,89 |
| Wiener | 60,61 | 63,11 | 77,22 |
| Kalman | 59,17 | 67,89 | 76,72 |

| Dos canales sincronizados | DTW | HMM continuo | CNN temporal |
|---|---:|---:|---:|
| Sin filtrar | 44,50 | 48,50 | 59,11 |
| LMS | 73,28 | 79,06 | 80,39 |
| NLMS | 73,72 | 78,67 | 81,50 |
| RLS | 76,44 | 81,39 | 84,89 |

En un canal, los máximos descriptivos corresponden a Wiener en DTW
(+19,22 puntos frente a no filtrar; intervalo 17,33 a 21,10), Kalman
en HMM (+22,11; 18,47 a 25,88) y magnitud en CNN (+13,67; 11,73 a
15,63). Wiener solo aventajó a magnitud en tres aciertos con DTW.
Los intervalos comparan con no filtrar, no entre filtros.

En dos canales, RLS recuperó 487 aciertos de CNN y perdió 23, para
1.528/1.800 en total (+25,78 puntos; 22,42 a 29,06). De las 23 pérdidas,
21 coincidieron con una mejora acústica. La referencia sincronizada y
el canal fijo impiden extrapolar el 84,89 % a una grabación convencional.
No es una nueva prueba de superar el 80 % con hablantes inéditos.

### Regresiones

- En HMM continuo con Kalman hubo 502 aciertos recuperados y 104 perdidos.
  La SNR mejoró en las 1.800 mezclas, incluidas las 104 pérdidas. Al
  sumar seis condiciones sobre 30 clips por dígito, los aciertos de
  «seis» subieron de 77 a 162 y los de «tres» bajaron de 121 a 80
  (sobre 180). «Tres» reconocido como «seis» pasó de 4 a 52; el error
  inverso pasó de 61 a 8. No se aisló si fue el recorte o el espectro.
- Cuatro comparaciones por condición perdieron aciertos netos frente al
  paso directo, todas con ruido coloreado a 20 dB: Wiener con HMM (−3),
  LMS con DTW (−1), NLMS con DTW (−3) y NLMS con HMM (−2). En el primer
  caso, Wiener mejoró la SNR de las 300 mezclas (mediana +5,36 dB).
- La segmentación también cambió. Con blanco a 0 dB en un canal, los
  rechazos múltiples bajaron de 33 a 13 con magnitud. Los aciertos CNN
  subieron de 72 a 170. Estos totales no separan el efecto de cambiar
  las fronteras del de cambiar las características.

Los resultados no justifican activar un filtro por defecto ni elegirlo
según la palabra verdadera. No se probaron ruidos ambientales reales,
desajuste de calibración, fuga de voz al auxiliar o canales variables.

## Selección y controles

1. Usar el tar oficial autorizado de Mozilla Common Voice 7.0 Single Word
   Target Segment, el archivo histórico de selección v1 y el manifiesto
   de modelos de energía v1. Las rutas son explícitas. No descubrir ni
   cargar el diccionario o los modelos activos de la aplicación.
2. Leer solo el prefijo de entrenamiento y validación. Verificar su
   SHA-256 y la del prefijo de entrenamiento registrado en el manifiesto.
   Verificar también el manifiesto y cada paquete antes de cargarlo.
   Exigir los diez dígitos en ambos conjuntos y descartar la ejecución si
   hay cruces por identificador de hablante, archivo o contenido PCM.
   Los 1.600 clips de entrenamiento de 1.108 hablantes sirven solo para
   auditar procedencia mediante metadatos. No se decodifican.
3. Para validación, 300 clips de 224 hablantes, 30 por dígito. Recorrer
   el tar sin extraerlo y decodificar solo las entradas seleccionadas de
   es/clips. Comprobar longitud y huella del PCM mono de 8 kHz antes de
   dividir el entero con signo de 16 bits por 32.768. Conservar el orden
   de la selección, no el del tar. No leer filas de prueba. No escribir
   ondas, identidades, rutas, matrices de características ni predicciones
   individuales.
4. Antes del ruido, reproducir la matriz de confusión histórica de la CNN
   temporal en validación, no solo el total de 258/300. Se aceptan
   287 recortes y se rechazan 13 por múltiples segmentos. Este control no
   es el panel de 700 clips de [prueba anterior](recognition/mozilla-cv7-isolated-digits.md).
   La validación ya se utilizó en desarrollo y no permite estimar por sí
   sola generalización a otros corpus o hablantes inéditos.

## Construir los pares

Para cada grabación original x, usar la potencia de la onda completa,
incluidos sus silencios. La grabación puede contener ruido previo. Para
el nivel L en 0, 10 y 20 dB, fijar b=RMS(x)·10^(−L/20). Generar ruido
blanco o coloreado con el generador congelado de [6.1](enhancement_61.md).
Se comparten realizaciones entre niveles. El índice i empieza en cero.

- **Un canal:** mezclar x+b·u con u de RMS unitario y semilla 610001+i.
  Dar a los filtros 400 ms de ruido independiente del mismo tipo y nivel
  con semilla 620001+i. Comparar sustracción de magnitud, potencia,
  [Wiener](wiener_62.md) y [Kalman espectral](kalman_66.md).
- **Dos canales:** generar el auxiliar u de RMS unitario con semilla
  630001+i. Aplicar el FIR de [6.3](lms_63.md) y normalizar su salida a
  RMS uno para la mezcla. Entregar la mezcla y u antes de la propagación
  a [LMS](lms_63.md), [NLMS](nlms_64.md) y [RLS](rls_65.md). Reiniciar
  el filtro en cada señal. La referencia simultánea no contiene voz.
  Es un caso controlado favorable a la cancelación adaptativa, no una
  prueba de dos micrófonos reales.

No se ajusta el nivel de salida, ni se recortan picos. Los paneles no
comparten interferencia ni información disponible. Dentro de cada panel
se conserva el paso directo para comparar el mismo clip, ruido y nivel.

## Reconocer desde cero en cada salida

1. Ejecutar el [recorte de energía histórico](../experiments/cnn_file_acceptance.py),
   ventana/salto 30/10 ms, umbral 0,10, mínimo 120 ms, márgenes de 80 ms.
   Exigir exactamente un segmento. Ausencia, multiplicidad y duración
   insuficiente cuentan como errores de los tres métodos. No reutilizar
   límites originales ni aplicar un selector alternativo.
2. Recalcular [MFCC v2](recognition/extraction_contract.md) a 8 kHz con
   preénfasis 0,97, Hamming 30/10 ms, FFT 240, 15 filtros entre 80 y
   4.000 Hz y 15 coeficientes, incluido C0. Convertir a float32.
3. Para DTW y HMM continuo pasar a float64 y restar por columna la media
   de la emisión. DTW evalúa las 1.600 plantillas, sin índices ni poda.
   Con d la distancia euclidiana local, sumar d a los dos predecesores
   axiales y 2d al diagonal. Tomar el mínimo y dividir al final por la
   suma de longitudes. La implementación C conserva una fila; en casi
   empates se recalcula en Python y se elige la primera plantilla mínima.
4. El HMM continuo usa los modelos persistidos con gaussianas diagonales,
   suma de caminos por forward en logaritmos y máximo entre las diez
   verosimilitudes. La CNN temporal recibe MFCC sin ese centrado y usa
   exclusivamente la normalización guardada al entrenar, ventana 9,
   64 filtros y cinco regiones temporales. Elegir el logit máximo.
   Se contrastan nueve predicciones sintéticas y 4.800 distancias DTW
   con controles antes de procesar las grabaciones.

## Medidas

La matriz tiene diez filas de verdad y once columnas: diez predicciones
y rechazo. Top-1 es la diagonal sumada dividida por todos los clips.
Para cada dígito, F1 = 2·aciertos/(total real + total predicho);
macro-F1 es la media simple de los diez F1. Un rechazo reduce el
recobrado de la clase verdadera, sin crear otra clase de verdad.

Ganancia es pasar de error a acierto y pérdida el sentido inverso.
El cambio de Top-1 en puntos porcentuales es 100·(ganancias−pérdidas)/N.
En los resúmenes se agrupan seis condiciones con 300 clips cada una.
El intervalo descriptivo del 95 % usa percentiles 2,5 y 97,5 de 2.000
remuestreos pareados de hablantes con reemplazo, semilla 670001.
Cada extracción incluye todos los clips y condiciones del participante.
Se recalcula el denominador de clips en cada réplica. No es una prueba
de significación simultánea ni hay 1.800 participantes independientes.

Cambio acústico = 10·log10(‖mezcla−x‖²/‖salida−x‖²). La columna
`improved_but_lost` cuenta las pérdidas de reconocimiento pese a mejorar
esa medida. La señal original se usa para construir y evaluar la mezcla,
nunca como entrada adicional del filtro o del reconocedor.

## Reproducir

Las dos ejecuciones locales con ocho y seis procesos dieron resultados
idénticos byte a byte: 27 filas de resumen, 165 de condiciones y 1.650
por palabra. Una verificación local adicional reprodujo las nueve huellas
históricas de puntuaciones sintéticas con DTW Python, HMM y CNN. El
ejecutable comprueba etiquetas y tolerancia de DTW; no exige coincidencia
binaria entre plataformas para esas puntuaciones.

Entorno del proyecto, compilador C99 (`cc` en macOS o Linux), FFmpeg y
los tres insumos privados autorizados. No se distribuyen con el código.
`MODELS` apunta al directorio con `manifiesto.json` y `modelos/`,
`SELECTION` a `selection-v1.json` y `ARCHIVE` al tar.gz oficial.
No se admiten paquetes reconstruidos con huellas distintas.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -B -m unittest discover -s tests -p 'test_recognition_67.py' -q
tmp=$(mktemp -d)
for workers in 8 6; do
  python3 -B -m scripts.benchmark_recognition_67 \
    --models "$MODELS" --selection "$SELECTION" --archive "$ARCHIVE" \
    --output "$tmp/run$workers" --workers "$workers" || exit 1
done
for table in summary conditions words; do
  f=recognition_${table}_67.csv
  cmp "$tmp/run8/$f" "$tmp/run6/$f" && cmp "$tmp/run8/$f" "docs/$f" || exit 1
done
```

Usar salidas nuevas. Sin estos insumos se pueden ejecutar las pruebas
sintéticas, no replicar las métricas del corpus. Cambios de decodificador,
hardware o biblioteca numérica pueden alterar el PCM o los últimos
decimales. Ante un fallo de procedencia o control, detenerse sin adaptar
las referencias.
