# T.1 | Atención temporal para palabras aisladas: protocolo previo

Base e93451b. Hipótesis matemática: una cabeza de autoatención reproduce
una suma ponderada por similitud, independiente del relleno y del orden
del lote. Sin información posicional, permutar tramas permuta la salida;
esta etapa no puede resolver orden fonético por sí sola.

## Contrato

Float64, X de forma (B,T,F), máscara booleana (B,T) con True para las
tramas válidas, incluso si la señal es silencio. Cada secuencia tiene
al menos una trama válida. Q=XWq, K=XWk, V=XWv sin sesgos. Wq y Wk
tienen forma (F,d), Wv (F,v). Para consulta válida i:

    s_ij = suma_r Q_ir K_jr / sqrt(d)
    m_i = max_j s_ij
    A_ij = exp(s_ij - m_i) / suma_j' exp(s_ij' - m_i)
    Y_i = suma_j A_ij V_j

Solo claves válidas de la misma secuencia participan en máximo y suma.
En modo causal, además j <= i. En modo normal toda la palabra es visible.
Pesos de claves inválidas, filas de consulta inválidas y sus salidas
exactamente cero. No añadir épsilon a la normalización. Rechazar formas
incompatibles, dimensiones vacías, valores no finitos, máscaras numéricas,
secuencias totalmente enmascaradas y desbordamientos sin devolver parciales.
Coste temporal O(B T² (d+v)) más proyecciones; memoria de pesos O(B T²).

## Diseño previo, sin corpus ni entrenamiento

- PCG64 semillas 17, 29, 47. Por semilla: silencio digital 30 ms,
  tono 440 Hz 230 ms, barrido 200 a 3200 Hz 410 ms, ruido blanco 530 ms
  y ruido diferenciado seguido de tono 220 Hz 650 ms. 8 kHz. Las señales
  completas son las entradas: no evaluar ni cambiar la segmentación.
- Preénfasis 0,97 conservando la primera muestra; Hamming simétrica
  30/10 ms sin completar la última ventana, FFT propia 256, potencia /256,
  banco triangular continuo de 24 bandas de 80 a 4000 Hz, ln con piso
  1e-12, o primeros 13 MFCC incluida C0 por DCT-II ortonormal propia.
  Banco de prueba, no reemplaza ni equivale al extractor de producción.
- Proyecciones gaussianas independientes sin entrenar, desviación
  1/sqrt(F), d=8 y v=6. Centrar y escalar cada trama por su propia
  media y desviación poblacional (si es constante, usar vector cero)
  solo para acotar el ensayo. No usar estadísticas de otras tramas.
- Dos representaciones y dos modos por semilla: 12 lotes, 60 secuencias
  evaluadas contando repeticiones. No son ejemplos independientes.
  Oráculo escalar independiente con sumas precisas, sin softmax externo.
  Error absoluto máximo de pesos y salidas <= 1e-10, suma de filas
  válidas a 1 con error <= 1e-12, ceros prohibidos exactos. Comparar
  lote y secuencias sin relleno. Sin excluir fallos o seleccionar semillas.
- Controles: solución manual, uniformidad, empates, extremos, una trama,
  huecos interiores, relleno perturbado, prefijo causal, permutación,
  entradas inválidas y parámetros inmutables. Sin gradientes, ajuste,
  métricas de reconocimiento, reproducción de audio ni modelos previos.
