# T.4 | Protocolo previo del encoder

Base d81ac9f. Solo cálculo directo e inverso en float64 sin optimizador,
entrenamiento, corpus, voces, particiones ni lectura de modelos. Las clases
son índices artificiales; no estimar precisión.

1. Proyección lineal sin sesgo y posiciones T.3 una sola vez. Cada bloque
   tiene parámetros independientes. U=X+MHA(LN1(X)), Z=U+FF(LN2(U)).
   Atención global de T.3; FF son dos mapas afines separados por tanh
   (suave para diferenciar). LayerNorm por trama, varianza poblacional,
   epsilon 1e-5, escala uno y desplazamiento cero al inicio. Sin dropout.
2. Anular posiciones inválidas en cada residual. Normalización final y
   media solo de tramas válidas. Clasificador afín y entropía cruzada
   media por secuencia con log-sum-exp estable. Calcular derivadas de
   todos los parámetros y del tensor de entrada sin autodiferenciación.
3. Señales, rasgos y escalado de T.1. Semillas PCG64 17,29,47. Por semilla
   probar MFCC y log-Mel; D=16, H=4, FF=32, dos bloques, diez clases.
   Reiniciar el generador del modelo con la semilla de cada ensayo.
   Matrices normales / raíz de dimensión de entrada, sesgos cero.
   Cinco secuencias de longitudes 1,21,39,51,63 y etiquetas ficticias 0..4.
4. Para cada lote, comparar logits, pérdida y derivadas con ejecución
   individual (promediar por palabra, no por longitud), máximo absoluto
   <= 1e-10. Exigir ceros exactos en salidas temporales y derivadas de
   relleno, aritmética finita y sin mutar datos o pesos. Verificar huecos,
   cambio de tamaño del lote, fallo ante máscaras o etiquetas inválidas,
   secuencia mínima, constantes y logits extremos.
5. Prueba preliminar de cadena completa en un caso pequeño: semilla 73,
   B=2, T=4, F=3, D=4, H=2, FF=5, dos bloques y tres clases. Diferencia
   central de paso 1e-5 en una dirección unitaria por tensor y entrada,
   error absoluto <= 1e-7. No sustituye la auditoría por bloque, Adam
   ni el sobreajuste artificial previstos en T.5. Sin selección de semillas.
