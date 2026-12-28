# T.6 | Transformer de dígitos aislados en desarrollo

[Protocolo previo](transformer_t6_protocol.md) · [Implementación](../../experiments/transformer_development.py) · [Pruebas](../../tests/test_transformer_development.py) · [Resultados agregados](transformer_t6_results.json)

## Reproducción local

La primera orden usa exclusivamente ejemplos sintéticos. La segunda requiere
acceso autorizado al manifiesto de energía CV7 de [6.7](../recognition_67.md),
al archivo de selección original y al tar.gz oficial de Common Voice 7.0
Single Word. MODELS apunta al directorio de manifiesto, no a un checkpoint.
Se necesita ffmpeg para la decodificación MP3 del protocolo histórico.

```sh
python3 -B -m unittest discover -s tests -p 'test_transformer*.py' -q
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B -m scripts.benchmark_transformer_t6 \
  --models "$MODELS" --selection "$SELECTION" --archive "$ARCHIVE"
```

La ejecución imprime JSON agregado sin persistir pesos ni predicciones por
grabación. No redirigir sobre el informe histórico. Las matrices tienen filas
de referencia y columnas de predicción en orden cero a nueve; la columna
adicional es rechazo.

## Procedimiento

1. Verificar el manifiesto y los prefijos de entrenamiento y desarrollo
   fijados en 6.7. Detener la lectura de la selección al comienzo de test.
   Hay 1600 clips de 1108 hablantes de entrenamiento y 300 de 224 hablantes
   de validación. Comprobar que no se cruzan hablantes, archivos ni huellas
   PCM. No hay identificador adicional de sesión o fuente madre.
2. Recorrer el tar sin extraerlo a disco. Decodificar solo los archivos
   españoles enumerados y verificar su longitud y SHA-256 PCM. Usar el
   mismo corte de energía para las dos representaciones, sin recuperar
   recortes fallidos de entrenamiento por otro método. No es segmentación v3.
3. Aplicar preénfasis 0.97, Hamming 30 ms cada 10 ms a 8 kHz, FFT de 256,
   potencia, 24 filtros Mel y logaritmo natural con piso 1e-12. Los MFCC
   son los primeros 13 coeficientes de la DCT del mismo log-Mel. A diferencia
   del control T.5, normalizar cada canal con media y desviación poblacional
   de todas las tramas de entrenamiento aceptadas, antes de rellenar.
4. Crear el [encoder T.4](transformer_t4.md) y [Adam T.5](transformer_t5.md)
   nuevos por ejecución. Misma arquitectura interna, no idéntico número de
   parámetros: 4906 frente a 4730 por la proyección de entrada. Compartir
   permutaciones de ejemplos por semilla; 400 actualizaciones de 16 palabras.
   La máscara excluye el relleno de atención y promedio.
5. En el paso 400, calcular Top-1 sobre las 300 referencias. Para cada clase
   usar F1 = 2 aciertos / (referencias + predicciones de esa clase); promediar
   las diez clases. La columna de rechazo no crea una
   undécima clase. Comparar aciertos comunes, exclusivos y fallos conjuntos
   sobre los mismos clips, no sobre porcentajes de muestras diferentes.

## Resultados locales de desarrollo

El corte aceptó 1489/1600 clips de entrenamiento, con 144 a 152 por clase,
y 287/300 de validación. Los mismos 13 rechazos cuentan como errores para
todos. Las pérdidas son medias sobre los primeros y últimos 40 pasos.

| Vista | Semilla | Pérdida inicial / final | Top-1 train | Aciertos validación | Top-1 | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| log-Mel | 17 | 2.047 / 0.509 | 87.11% | 237 | 79.00% | 80.54% |
| log-Mel | 29 | 2.129 / 0.481 | 86.70% | 239 | 79.67% | 81.08% |
| log-Mel | 47 | 2.137 / 0.473 | 88.05% | 244 | 81.33% | 83.19% |
| MFCC | 17 | 2.139 / 0.508 | 86.03% | 220 | 73.33% | 75.09% |
| MFCC | 29 | 2.206 / 0.577 | 85.16% | 240 | 80.00% | 81.80% |
| MFCC | 47 | 2.148 / 0.424 | 88.52% | 238 | 79.33% | 80.83% |

Media de las tres semillas: log-Mel 80.00% Top-1 y 81.60% macro-F1;
MFCC 77.56% y 79.24%. Los aciertos exclusivos log-Mel / MFCC fueron
38/21, 23/24 y 26/20 respectivamente. La diferencia media de 2.44 puntos
de Top-1 depende especialmente de la semilla 17. En «seis» el promedio
de aciertos por ejecución fue 23.33 frente a 19.67 de 30, pero en «cuatro»
fue 20 frente a 24. Son observaciones descriptivas, no criterios de ajuste.

Las tres repeticiones usan los mismos 300 clips. No son 900 muestras
independientes ni participantes inéditos para el proyecto. No se eligió
semilla, modelo o paso con validación. Las diferencias incluyen la dimensión
de entrada y su inicialización. No comparar como si fuera el mismo entrenamiento
de los controles históricos: T.7 debe alinear las condiciones de comparación.
