# T.7.2 | ¿Cómo cambia la decisión de los HMM al normalizar los MFCC?

[Protocolo previo](transformer_t72_protocol.md) · [Evaluador](../../experiments/hmm_normalization_t72.py) · [Pruebas](../../tests/test_hmm_normalization_t72.py) · [Matrices y contrastes](transformer_t72_results.json)

## Reproducción

Desde la raíz en el entorno del proyecto, la primera orden solo usa datos
sintéticos y controles públicos. La segunda requiere ffmpeg y los insumos
locales autorizados de [T.6](transformer_t6.md): directorio de manifiesto
con el HMM continuo de energía de [6.7](../recognition_67.md), selección
histórica y tar.gz oficial CV7 Single Word. Usa cuatro procesos locales.
No redirigir sobre informes anteriores.

```sh
python3 -B -m unittest discover -s tests -p 'test_hmm_normalization_t72.py' -q
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B -m scripts.benchmark_transformer_t72 \
  --models "$MODELS" --selection "$SELECTION" --archive "$ARCHIVE"
```

## Diseño

1. Verificar el prefijo de desarrollo CV7 y detener la selección antes
   de las filas de prueba. Son 1600 clips de 1108 hablantes para entrenar
   y 300 de otros 224 hablantes para validar. Sin cruce por hablante,
   archivo ni PCM; no hay clave adicional de sesión. Decodificar solo la
   lista permitida y verificar longitud y huella de cada PCM de 8 kHz.
2. Reutilizar el corte de energía y los extractores de [T.7.1](transformer_t71.md).
   Quedan 1489 clips de entrenamiento y 287 de validación. Contar los 13
   rechazos como errores en las 300 referencias. Comparar T.7 (24 bandas,
   FFT 256) y v2 (15 bandas, FFT 240). Conservar 13 o 15 canales desde C0,
   sin las columnas nulas que requiere el núcleo DTW.
3. Para cada combinación evaluar raw (sin cambios), train (restar media y
   dividir por desviación poblacional de cada canal sobre las tramas de
   entrenamiento) y CMN (restar la media temporal de cada palabra sin
   escalar). CMN requiere la palabra entera, no es causal. No combinar
   las estadísticas de una consulta con las de otra.
4. Reutilizar [T.7](transformer_t7.md): ajustar diez modelos por banco,
   cinco estados de izquierda a derecha y cinco iteraciones Baum-Welch.
   Elegir la mayor log-verosimilitud Forward. En el discreto, ajustar de
   nuevo los 32 centroides por condición y semilla usando solo train.
   Escalar los canales cambia los pesos relativos de la distancia euclídea
   y puede cambiar las asignaciones. No comparar índices de centroides
   entre bancos. No es el modelo multistream de experimentos anteriores.
5. En el continuo, volver a estimar medias y varianzas diagonales. Una
   transformación afín global invertible con parámetros transformados
   exactamente añadiría el mismo término a todos los modelos por trama.
   Aquí se reentrena con una constante aditiva de 0.001 en la varianza,
   que no cambia de escala con el canal. No exigir decisiones idénticas.
   El centrado individual no equivale a una transformación global.
6. Verificar las cuatro matrices originales de T.7 y, por separado, el
   HMM continuo de 6.7 con su propio banco verificado, v2/15 y CMN.
   Este último no se reajusta. No interpretar la diferencia entre bancos
   como efecto de la normalización.

## Lectura del informe

Cada elemento de trials identifica extractor, ancho, familia y semilla
(null para continuo). Cada matriz tiene filas de referencia cero a nueve,
columnas de hipótesis en el mismo orden y rechazo al final. Top-1 es la
diagonal dividida por 300. Macro-F1 promedia por clase dos veces los
aciertos divididos por la suma de referencias y predicciones de esa clase.
Para A->B, gained y lost cuentan por palabra correcciones y regresiones;
changed incluye además los cambios entre dos hipótesis erróneas. Los
rechazos son comunes. Las tres semillas discretas reutilizan las mismas
consultas y no representan tres muestras independientes.

## Resultados de desarrollo

Top-1 / macro-F1 en porcentaje. Para el discreto se promedian las tres
semillas sin seleccionar la mejor. Coincidieron las cuatro matrices de T.7
y la del control histórico continuo 6.7 (257/300, 85.67% / 87.57%).

| HMM | Perfil | Train | Raw | CMN |
|---|---|---:|---:|---:|
| Continuo | T.7/13 | 78.33 / 79.97 | 78.33 / 79.97 | 87.00 / 88.81 |
| Continuo | T.7/15 | 78.00 / 79.65 | 78.00 / 79.65 | 86.00 / 87.74 |
| Continuo | v2/13 | 77.00 / 78.67 | 77.33 / 78.99 | 86.00 / 87.72 |
| Continuo | v2/15 | 77.33 / 79.03 | 77.33 / 79.03 | 86.67 / 88.42 |
| Discreto | T.7/13 | 72.00 / 73.43 | 63.33 / 64.37 | 70.11 / 71.31 |
| Discreto | T.7/15 | 72.33 / 73.85 | 64.33 / 65.32 | 70.67 / 71.74 |
| Discreto | v2/13 | 68.33 / 69.76 | 63.11 / 64.21 | 70.33 / 71.54 |
| Discreto | v2/15 | 65.89 / 66.93 | 65.00 / 66.15 | 70.33 / 71.52 |

Contraste principal T.7/13: aciertos sobre las mismas 300 referencias.
Las tres últimas columnas comparan train con CMN.

| HMM | Train | Raw | CMN | Gana | Pierde | Cambia decisión |
|---|---:|---:|---:|---:|---:|---:|
| Continuo | 235 | 235 | 261 | 35 | 9 | 57 |
| Discreto 17 | 223 | 193 | 214 | 35 | 44 | 99 |
| Discreto 29 | 204 | 188 | 208 | 46 | 42 | 118 |
| Discreto 47 | 221 | 189 | 209 | 38 | 50 | 110 |

En el continuo, pasar de train a raw no cambia ninguna decisión salvo
una en v2/13. Con T.7/13, el centrado individual recupera 26 aciertos
netos. Mejoran nueve dígitos, especialmente «ocho» (+7) y «seis» (+5);
«cuatro» pierde dos. De los 57 cambios, 13 intercambian una respuesta
incorrecta por otra. El beneficio observado no se explica por quitar el
escalado de train como sucedía en gran parte con DTW.

En el discreto, CMN supera a raw en los cuatro perfiles en promedio, pero
frente a train pierde en ambos T.7 y gana en ambos v2. En T.7/13 pierde
9 y 12 aciertos netos con 17 y 47, mientras que gana 4 con 29. En las
tres semillas «uno» retrocede y «tres» y «siete» mejoran. Las diferencias
incluyen la nueva cuantización y el reajuste de los modelos. No se aislaron
las contribuciones de esas dos operaciones.

No hay una regla única de normalización para ambas familias. No se cambió
el perfil del escritorio ni se sustituyó ninguna referencia histórica.
Estos resultados reutilizan desarrollo, no son prueba independiente.
