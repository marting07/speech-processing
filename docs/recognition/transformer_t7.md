# T.7 | Ocho reconocedores de palabras aisladas

[Protocolo previo](transformer_t7_protocol.md) · [Comparación](../../experiments/isolated_comparison_t7.py) · [Controles neuronales](../../experiments/isolated_networks_t7.py) · [Pruebas](../../tests/test_isolated_comparison_t7.py) · [Matrices y medidas](transformer_t7_results.json)

## Reproducción

Se necesita el entorno del proyecto y un compilador C para DTW. La primera
orden usa solo datos generados. Para la segunda, configurar los tres insumos
privados autorizados de [T.6](transformer_t6.md), con ffmpeg disponible.
No se cargan checkpoints ni se guardan pesos. No sobrescribir los informes.

```sh
python3 -B -m unittest discover -s tests -p 'test_isolated_comparison_t7.py' -q
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B -m scripts.benchmark_transformer_t7 \
  --models "$MODELS" --selection "$SELECTION" --archive "$ARCHIVE"
```

1. Verificar el prefijo CV7 de desarrollo, roles, hablantes, clips y PCM
   como en T.6. No hay clave de sesión adicional. Aplicar el mismo corte
   de energía, extraer las dos vistas por corte y ajustar estadísticas de
   canal solo en las 1489 palabras de entrenamiento aceptadas de 1600.
   Validar sobre las mismas 300 referencias de 224 hablantes separados
   de entrenamiento. Incluir los 13 rechazos como fallos de todos.
2. DTW: usar cada secuencia MFCC como plantilla. En cada celda sumar el
   coste euclídeo en pasos axiales o su doble en diagonal; dividir por la
   suma de longitudes y elegir el vecino mínimo. Dos canales nulos permiten
   reutilizar el núcleo de 6.7. No hay índice ni reducción de plantillas.
3. HMM: agrupar por palabra y ajustar cinco estados izquierda-derecha con
   cinco iteraciones Baum-Welch. Para el discreto, cuantizar con el centro
   más próximo de un codebook común entrenado exclusivamente con train.
   Para el continuo, estimar medias y varianzas diagonales por estado.
   Elegir la máxima log-verosimilitud Forward entre las diez clases.
4. MLP: concatenar medias y desviaciones temporales de los 13 canales.
   CNN temporal: deslizar nueve tramas sobre todas las bandas. CNN 2D:
   compartir pesos entre siete posiciones de frecuencia con inicios
   0,3,...,18; la última banda (índice 23) queda fuera por el paso válido.
   En ambas CNN, promediar activaciones ReLU en cinco segmentos de tiempo
   excluyendo relleno de lote, concatenar y proyectar a diez clases. En el
   cálculo inverso distribuir el gradiente con los mismos pesos de promedio,
   anularlo en ReLU no activas y sumar los productos exteriores de cada
   parche con su gradiente. Son controles T.7, no réplicas de CNN históricas.
5. Volver a entrenar ambos Transformer. Usar los mismos 400 lotes de 16
   por semilla en las cinco redes. Comparar las seis matrices Transformer
   con T.6 antes de emitir resultados. No elegir el mejor paso ni semilla.
6. El JSON contiene una matriz por ejecución: filas de referencia cero a
   nueve, columnas predichas en el mismo orden más rechazo. Calcular Top-1
   y macro-F1 como en T.6. No sumar repeticiones como datos independientes.

## Costes

Los parámetros cuentan escalares almacenados, no grados de libertad.
La memoria es el tamaño de los tensores de inferencia y dos vectores
float64 para normalizar la entrada. DTW incluye las plantillas ampliadas,
longitudes y etiquetas aunque no ajuste parámetros. No se incluyen objetos
Python, ejecutables, optimizador, buffers de trabajo ni memoria pico.
La latencia de pared incluye preparar la entrada específica de cada modelo
desde rasgos ya normalizados y obtener una decisión. Se calienta con un
ejemplo de entrenamiento, luego se cronometra cada una de las 287 consultas
aceptadas una vez, sin agrupar. El entorno, otras cargas y el uso de C en
DTW frente a bucles Python en HMM influyen; no es latencia de micrófono.

## Resultados locales de desarrollo

Mac arm64, Python 3.13.3, NumPy 2.4.0. Los tiempos se midieron con carga
concurrente, incluida parte de la suite de pruebas. Para métodos aleatorios
se muestran los aciertos en orden 17/29/47 y la media aritmética de cada
métrica (incluidas medianas y p95 por ejecución, no percentiles conjuntos).

| Método | Aciertos / 300 | Top-1 % | Macro-F1 % | Parámetros | KiB | Mediana ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| CNN temporal | 266/262/266 | 88.22 | 90.19 | 17098 | 133.95 | 0.0872 | 0.1136 |
| CNN 2D | 260/245/259 | 84.89 | 86.70 | 3018 | 23.95 | 0.0949 | 0.1139 |
| Transformer log-Mel | 237/239/244 | 80.00 | 81.60 | 4906 | 38.70 | 0.5964 | 0.8609 |
| HMM continuo | 235 | 78.33 | 79.97 | 1600 | 12.70 | 12.2215 | 17.1341 |
| Transformer MFCC | 220/240/238 | 77.56 | 79.24 | 4730 | 37.16 | 0.5917 | 0.8307 |
| HMM discreto | 223/204/221 | 72.00 | 73.43 | 2316 | 18.30 | 2.6576 | 3.7823 |
| MLP | 168/170/165 | 55.89 | 57.03 | 2378 | 18.78 | 0.0276 | 0.0311 |
| DTW | 147 | 49.00 | 51.93 | 0 | 11513.75 | 30.3633 | 42.4368 |

Las seis matrices Transformer coincidieron con T.6. En las 20 ejecuciones
los rechazos por dígito fueron 0,2,2,2,3,0,0,2,2,0. La CNN temporal supera
al Transformer log-Mel en las tres semillas, con 8.22 puntos de diferencia
media, pero usa más parámetros. La CNN 2D también lo supera con menos
parámetros. No se demuestra superioridad general de una arquitectura.

El DTW de T.7 no reproduce el experimento 6.7: cambia el banco de plantillas
y usa MFCC normalizados de T.6 (24 filtros, FFT 256, 13 coeficientes) en vez
del perfil histórico de 15 filtros, FFT 240 y 15 coeficientes. En 6.7 se
resta la media temporal de cada consulta; en T.7 se usan la media y la
desviación por canal de entrenamiento, sin centrado individual. Las columnas
nulas no recuperan ese perfil. No se atribuye la diferencia a una causa sin
un control pareado. Las mismas precauciones aplican a los HMM. Esta es una
comparación de configuraciones, no de algoritmos con idéntica capacidad.
No se consume una reserva ni se promociona un reemplazo del escritorio.
