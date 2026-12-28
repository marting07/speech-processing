# T.9 | Robustez de dígitos aislados ante ruido añadido

[Protocolo previo](transformer_t9_protocol.md) · [Evaluador](../../experiments/robustness_t9.py) · [Pruebas](../../tests/test_robustness_t9.py) · [Resultados agregados](transformer_t9_results.json)

## Reproducción

Desde el entorno del proyecto, la primera orden no necesita datos privados.
La segunda usa cuatro procesos locales, ffmpeg y los insumos autorizados de
[T.6](transformer_t6.md): directorio con manifiesto de energía, selección v1
y tar.gz oficial de CV7 Single Word. Emite JSON agregado por stdout. No
redirigir sobre informes previos. No guarda modelos ni predicciones por clip.

```sh
python3 -B -m unittest discover -s tests -p 'test_robustness_t9.py' -q
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B -m scripts.benchmark_transformer_t9 \
  --models "$MODELS" --selection "$SELECTION" --archive "$ARCHIVE"
```

1. Verificar el prefijo de desarrollo, disyunción por hablante, archivo y
   PCM, y las muestras autorizadas de 8 kHz. Sin clave adicional de sesión.
   Reutilizar los cortes de energía de T.6 y entrenar sobre las mismas
   1489 palabras aceptadas de 1600. No usar validación para normalizar train.
2. Reconstruir las dos CNN y ambos Transformer de [T.7](transformer_t7.md)
   con 400 pasos Adam y lotes de 16. Repetir el HMM discreto de 32 centroides
   y el continuo diagonal con 13 MFCC de T.7 y cinco estados. Para el
   continuo añadir el control con centrado individual de [T.7.2](transformer_t72.md).
   No cambiar pesos ni estadísticas de entrenamiento entre consultas.
3. Para cada una de las 300 referencias generar ruido de potencia unitaria
   de [6.7](../recognition_67.md). El coloreado usa la recurrencia
   y[n] = x[n] + 0.85 y[n-1]. Multiplicar por RMS de la onda original
   completa y por 10 elevado a -SNR/20. Comprobar la SNR de la componente
   añadida antes de segmentar. No se conoce la SNR intrínseca de CV7.
4. En fixed, aplicar los límites originales a la mezcla, equivalente a
   sumar el fragmento correspondiente del ruido al recorte. En redetect,
   ejecutar el detector sobre la mezcla completa sin límites de referencia.
   La diferencia incluye desplazamiento de los límites y cambios de
   aceptación, no solo rechazos. Ningún control usa audio limpio como
   entrada al clasificador de la condición ruidosa.
5. Por modelo y semilla, comparar con la matriz original antes de emitir
   el informe. En cada condición, filas por referencia, columnas por
   predicción más rechazo. Top-1 sobre 300 y macro-F1 como en T.6.
   gained/lost compara aciertos frente al original; vs_fixed compara
   redetect frente a límites fijos. Para cada hablante, promediar el
   cambio de acierto (-1, 0, +1) dentro de sus clips. speakers resume
   la distribución de esos cambios en fracciones. speakers_by_clip_count
   indica cuántas personas aportan exactamente i clips en la posición i.

## Resultados de desarrollo

Las 17 matrices originales coincidieron con T.7 y T.7.2. Porcentajes:
media simple de las seis mezclas por recorrido y después de las semillas
17, 29 y 47 (una ejecución para cada HMM continuo). En la última columna,
cambio de precisión en puntos porcentuales frente al original, con igual
peso por hablante, para redetect. No es la diferencia de las dos columnas
Top-1, donde cada clip pesa lo mismo.

| Modelo | Original Top-1 | Fixed Top-1 | Redetect Top-1 | Redetect macro-F1 | Cambio por hablante |
|---|---:|---:|---:|---:|---:|
| CNN temporal | 88.22 | 60.13 | 58.37 | 56.58 | -28.97 |
| CNN 2D | 84.89 | 55.87 | 54.56 | 51.57 | -29.21 |
| Transformer MFCC | 77.56 | 53.04 | 51.35 | 50.27 | -25.63 |
| HMM continuo CMN | 87.00 | 50.11 | 49.56 | 48.87 | -38.29 |
| Transformer log-Mel | 80.00 | 50.17 | 49.43 | 47.89 | -31.11 |
| HMM discreto | 72.00 | 43.76 | 43.11 | 41.57 | -28.17 |
| HMM continuo | 78.33 | 40.89 | 40.56 | 38.84 | -36.17 |

Top-1 del Transformer por tipo de ruido y SNR añadida:

| Ruido | dB | Log-Mel fixed | Log-Mel redetect | MFCC fixed | MFCC redetect |
|---|---:|---:|---:|---:|---:|
| Blanco | 0 | 18.11 | 17.89 | 27.11 | 24.11 |
| Blanco | 10 | 39.22 | 39.44 | 46.78 | 46.89 |
| Blanco | 20 | 61.78 | 61.67 | 62.67 | 62.67 |
| Coloreado | 0 | 37.22 | 32.89 | 40.67 | 33.22 |
| Coloreado | 10 | 67.33 | 67.44 | 65.44 | 65.67 |
| Coloreado | 20 | 77.33 | 77.22 | 75.56 | 75.56 |

MFCC supera a log-Mel en la media redetect de cada semilla (49.28 frente a
48.83, 52.56 frente a 49.11 y 52.22 frente a 50.33). No gana siempre:
log-Mel conserva ventaja con ruido coloreado a 10 y 20 dB. La mayor parte
de la caída ya aparece manteniendo los cortes originales. Con 0 dB blanco
se pierden 21 aceptaciones y se recupera una; con 0 dB coloreado se pierden
25 y se recuperan tres. A 10 y 20 dB se aceptan los mismos 287 clips, no
necesariamente con los mismos límites. Los seis conteos coinciden con 6.7.

Pérdida Top-1 por dígito en puntos porcentuales, original menos redetect.
Cada cifra compara los mismos 30 clips; una pérdida negativa indica mejora.

| Representación | cero | uno | dos | tres | cuatro | cinco | seis | siete | ocho | nueve |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Log-Mel | 38.15 | 46.67 | 22.59 | 37.78 | 20.56 | 36.11 | 13.15 | 5.56 | 39.44 | 45.74 |
| MFCC | 30.00 | 48.52 | 20.93 | -1.30 | 36.85 | 38.52 | 16.30 | 12.41 | 17.22 | 42.59 |

Los 224 hablantes aportan uno (159), dos (55), tres (9) o cuatro clips (1).
La desviación poblacional de los cambios por persona, promediada sobre
mezclas y semillas, es 43.03 puntos para log-Mel y 44.24 para MFCC.
No identifica variabilidad intrínseca del hablante: palabra y grabación
también cambian. Las 221 matrices reutilizan las mismas 300 referencias,
con una sola realización por tipo y clip. No equivalen a datos de prueba
independientes ni permiten extrapolar a otros entornos acústicos.
