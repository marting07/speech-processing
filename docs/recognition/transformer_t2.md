# Transformer de palabras aisladas | T.1 y T.2

[Protocolo matemático](transformer_t1_protocol.md) ·
[Núcleo](../../experiments/transformer_attention.py) ·
[Ensayo](../../scripts/benchmark_transformer_t2.py) ·
[Pruebas](../../tests/test_transformer_attention.py)

## Alcance

Una cabeza de atención temporal en el recorrido hacia delante. No es aún
un clasificador: no hay entrenamiento, capas de encoder, gradientes,
pesos persistidos, vocabulario ni cambios de interfaz. Ninguna grabación
o reserva participa. Los parámetros se pasan explícitamente y no mutan.

## Reproducción

Desde la raíz con el entorno del proyecto:

```bash
python3 -B -m scripts.benchmark_transformer_t2
python3 -B -m unittest discover -s tests -p test_transformer_attention.py -v
```

El ensayo genera únicamente matrices en memoria y escribe un resumen JSON.
Falla si se supera una tolerancia del protocolo. Cada lote contiene 1, 21,
39, 51 y 63 tramas válidas respectivamente. El silencio digital de 30 ms
es una observación válida, no relleno. No se usa la longitud como etiqueta.

1. Generar señales con PCG64 en el orden del protocolo. Usar amplitud
   unidad para tonos y barrido, ruido normal estándar y 300 ms de primera
   diferencia seguidos de 350 ms de tono para la quinta señal.
2. Formar características mediante la FFT, banco Mel y DCT propios del
   laboratorio. Aplicar el escalado de prueba por trama antes de rellenar.
   No confundir esta prueba con el contrato MFCC de producción.
3. Generar Wq, Wk y Wv por representación y semilla usando el mismo
   generador después de las señales. Compartir matrices entre ambos modos.
4. Pasar las matrices, los vectores y la máscara a self_attention. Se
   proyecta cada trama sobre tres espacios. Q y K determinan la afinidad;
   V determina qué información se combina. El eje de normalización es el
   de las claves dentro de la misma grabación. Restar el máximo válido
   evita desbordar la exponencial. En consultas de relleno, la fila se
   mantiene en cero sin dividir por cero.
5. Comparar pesos y salida con bucles escalares sin relleno y con la
   ejecución individual. En el caso manual de dos tramas, logits
   (ln 3, 0) dan pesos (0,75; 0,25). Con valores 2 y 6, la salida es 3.
   La prueba detecta, entre otros errores, omitir la raíz de la dimensión.
6. Comprobar que modificar el sufijo no afecta al prefijo causal. Eso
   solo se garantiza a nivel de tramas de entrada, no convierte la cadena
   acústica en un reconocedor en tiempo real.

## Evidencia local

12 lotes, 60 evaluaciones de secuencias contando repeticiones. Máximos
absolutos en float64; pueden variar ligeramente entre implementaciones BLAS.

| Comparación | Error observado | Máximo permitido |
|---|---:|---:|
| Sumas de filas | 6,66e-16 | 1e-12 |
| Pesos frente al oráculo | 3,33e-16 | 1e-10 |
| Salidas frente al oráculo | 1,55e-15 | 1e-10 |
| Lote frente a ejecución individual | 1,78e-15 | 1e-10 |

Ceros exactos en posiciones excluidas. El oráculo comparte entradas y
proyecciones iniciales como parámetros, pero recalcula los productos y la
normalización escalar. No certifica por sí mismo el extractor. El ensayo
no mide precisión, robustez de reconocimiento ni mejoras sobre CNN o HMM.
La atención global sin posiciones es equivariante a permutaciones. T.3
deberá probar por separado posición, orden y combinación de cabezas.
