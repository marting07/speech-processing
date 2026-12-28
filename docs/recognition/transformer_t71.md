# T.7.1 | ¿Por qué cambió el resultado de DTW?

[Protocolo previo](transformer_t71_protocol.md) · [Evaluador](../../experiments/dtw_representation_t71.py) · [Pruebas](../../tests/test_dtw_representation_t71.py) · [Matrices y contrastes](transformer_t71_results.json)

## Cómo repetirlo

Usar el entorno de [T.6](transformer_t6.md), un compilador C y ffmpeg.
La primera orden solo utiliza señales y archivos sintéticos. La segunda
requiere autorización local para el archivo oficial CV7 Single Word, la
selección histórica y el directorio del manifiesto y banco DTW de [6.7](../recognition_67.md).

```sh
python3 -B -m unittest discover -s tests -p 'test_dtw_representation_t71.py' -q
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B -m scripts.benchmark_transformer_t71 \
  --models "$MODELS" --selection "$SELECTION" --archive "$ARCHIVE"
```

El comando emite un JSON agregado; no sobrescribir el informe. No hay
reentrenamiento de redes, búsqueda de parámetros ni consumo de prueba.

1. Verificar mediante T.6 el prefijo de desarrollo y el manifiesto. Los
   1108 hablantes de entrenamiento y los 224 de validación no se solapan.
   Verificar clip y PCM. No hay clave independiente de sesión.
2. Aplicar un único corte de energía por grabación mono de 8 kHz. Conservar
   el orden de las 1489 plantillas aceptadas de 1600 y las mismas 287
   consultas. Contar los 13 rechazos como fallos en las 300 referencias.
3. Comparar dos cadenas completas: T.7 (24 bandas, FFT 256, DCT de T.2)
   y v2 de 6.7 (15 bandas, FFT 240, conversión original a float32).
   Truncar cada una a los primeros 13 o 15 coeficientes, incluido C0.
   El cambio de cadena no identifica el efecto aislado de cada operación.
4. Para cada canal comparar raw (sin cambio), train (restar media y dividir
   por desviación poblacional de todas las tramas de entrenamiento) y
   CMN (restar la media temporal de cada grabación sin dividir). En DTW
   euclídeo restar la misma media a todos los vectores se cancela en cada
   distancia. Por eso raw frente a train aísla el escalado salvo redondeo,
   y raw frente a CMN aísla el centrado individual. Train frente a CMN
   cambia ambos. CMN usa la palabra completa, no es procesamiento causal.
5. Usar el mismo DTW exacto de 6.7 para todos los cruces. Completar 13
   canales con dos ceros no altera la distancia. En el control adicional
   cargar solo el banco DTW congelado verificado y reutilizar las consultas
   v2/15/CMN. Exigir coincidencia de las matrices completas de ambos extremos.
6. En scores, filas de referencia y columnas predichas de cero a nueve,
   más columna de rechazo. En contrasts, A->B cuenta por dígito los fallos
   de A corregidos por B (gained) y los aciertos de A perdidos por B (lost).
   Las 25 comparaciones son pareadas, no 25 cohortes independientes.

## Resultados locales de desarrollo

Top-1 / macro-F1 en porcentaje. Las doce celdas usan las mismas 1489
plantillas. El control adicional de 1600 obtuvo 83.00 / 84.88. Se
reprodujeron las matrices completas de T.7 (147 aciertos) y 6.7 (249).

| Extractor y canales | Train | Raw | CMN |
|---|---:|---:|---:|
| T.7, 13 | 49.00 / 51.93 | 76.00 / 77.87 | 83.00 / 84.92 |
| T.7, 15 | 42.33 / 45.53 | 76.33 / 78.23 | 82.33 / 84.18 |
| v2, 13 | 48.33 / 51.60 | 76.33 / 78.09 | 83.33 / 85.14 |
| v2, 15 | 42.00 / 44.90 | 77.00 / 78.74 | 83.67 / 85.49 |

Con T.7/13, retirar el escalado de train recupera 97 aciertos y pierde
16 (neto +81, 27 puntos). Pasar de raw a CMN recupera 38 y pierde 17
(neto +21, 7 puntos). Los cambios individuales pueden revertirse: no se
suman las ganancias brutas entre pasos. En distancia euclídea al cuadrado,
dividir por la desviación equivale a ponderar cada canal por el inverso de
su varianza. La auditoría no identifica qué canales explican el resultado.

| Puente prefijado | Gana | Pierde | Aciertos finales / 300 |
|---|---:|---:|---:|
| T.7/13 train a CMN | 112 | 10 | 249 |
| CMN: 13 a 15 | 1 | 3 | 247 |
| CMN/15: T.7 a v2 | 7 | 3 | 251 |
| v2/15/CMN: banco común a congelado | 1 | 3 | 249 |

La recuperación neta del primer paso aparece en los diez dígitos:
«uno» pasa de 6 a 22 aciertos, «cinco» de 11 a 26 y «ocho» de 10 a 24,
siempre sobre 30. La igualdad de Top-1 entre T.7/13 CMN y el control
congelado no implica predicciones idénticas. Con CMN, añadir dos canales
cambia el total en -2 o +1 según extractor; con train, en -20 o -19.
Por tanto, no atribuir un efecto fijo al número de coeficientes.

El 49% describe una configuración concreta de DTW, no un límite del
algoritmo. No sustituir retrospectivamente los resultados de T.7 ni
trasladar esta normalización a redes u otros modelos sin controles propios.
Son datos de desarrollo reutilizados, no una prueba independiente.
