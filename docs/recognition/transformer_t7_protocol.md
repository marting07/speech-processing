# T.7 | Comparación previa al análisis

Base a7d0e54. Solo desarrollo CV7 de T.6, mismas comprobaciones de roles,
corte único de energía, rasgos y escalado por canal ajustado en train.
Exigir los conteos por clase de T.6 y 287 de 300 aceptadas en validación.
Los 13 rechazos cuentan como errores. Sin búsqueda, calibración ni selección.

- MFCC de 13 canales: DTW exacto 1-NN de 6.7 (dos columnas nulas para el
  núcleo de 15), HMM discretos (32 centroides k-means por semilla) y
  continuos diagonales. Ambos de cinco estados por palabra, cinco
  iteraciones Baum-Welch y decisión Forward. DTW y continuo deterministas
  una vez. MLP de 64 ReLU sobre media y desviación por canal MFCC.
- Log-Mel: CNN temporal 9 x 24, 64 filtros; CNN 2D de 8 filtros 5 x 5,
  paso temporal 1, frecuencial 3 sin relleno frecuencial (7 posiciones).
  ReLU, ceros en extremos temporales y medias en cinco tramos ordenados.
  Proyección afín final. Pesos normales divididos por raíz del ancho de
  entrada, sesgos cero. Son controles nuevos, no checkpoints históricos.
- Ambos Transformer T.6. Para las cinco redes, lotes idénticos de T.6
  (400 pasos de 16 con Adam T.5). Semillas 17, 29, 47 para los métodos
  aleatorios. Verificar las seis matrices Transformer contra T.6.
- Top-1 y macro-F1 según T.6, matriz 10 x 11 por ejecución. Promediar por
  semilla sin multiplicar la muestra. Contar escalares almacenados (incluye
  ceros estructurales HMM y codebook, no plantillas como parámetros).
  Memoria: bytes de matrices numéricas de inferencia, incluidas plantillas,
  índices DTW y dos vectores de normalización, no RSS ni temporales.
  Medir una predicción por ejemplo aceptado tras un calentamiento con train,
  desde rasgos normalizados hasta decisión individual, sin E/S, corte,
  extracción ni escalado común. Mediana y p95 por ejecución. No adjudicar
  causalidad ni generalización a nuevos datos. Publicar solo agregados.
