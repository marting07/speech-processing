# 8.4 | Protocolo previo: inserciones y reinicios

Hipótesis: parte de la sobreproducción persiste incluso si Viterbi
se reinicia en cada toma. No estimar penalizaciones, duraciones objetivo
ni umbrales. No usar etiquetas para decidir cuántas palabras emitir.

- Reproducir íntegramente la selección, preparación y ajuste en memoria
  de 8.3 (480/300 de desarrollo, sin prueba). Reutilizar el mismo ajuste
  para todos los análisis. Ambos paneles por separado, tres pausas y dos
  familias. Exigir igualdad con **todas** las columnas de las 12 filas
  Viterbi con voz de 8.3 y las cuatro de silencio puro. No recalcular
  Forward. Verificar controles antes y después.
- Condición principal: Viterbi completo sin referencias. Control: volver
  a ejecutar el mismo bucle libre sobre los intervalos de cada toma de
  la misma matriz, sin las pausas añadidas. Puntuar cada toma por separado
  contra una palabra. Contar tomas con cero, una y varias predicciones.
  Pueden cambiar puntuaciones de inicio y fin, contexto del camino y
  alineamiento. No interpretar diferencias como efectos causales puros.
- Para cada C, S e I de 8.2 en ambos caminos, medir duración total y de
  E1 a E5 en tramas, entrada inicial, tras silencio o tras palabra y si
  repite la anterior inmediata. Un reinicio no equivale a una inserción.
  D no tiene intervalo predicho. Conservar S/D/I, palabras emitidas,
  exactitud y referencias por condición.
- Localizar por centro de trama: interior del intervalo de energía, margen
  anterior o posterior realmente conservado, toma completa sin recorte o
  pausa añadida. Por región contar tramas disponibles y ocupadas, inicios
  y puntos medios (trama central izquierda) de cada tipo de predicción.
  Las regiones no son anotaciones fonéticas. Una etiqueta de edición
  depende del desempate y puede no corresponder al error acústico.
- Contraste principal: una voz sin pausa añadida. Describir si más de la
  mitad de las tomas individuales producen varias palabras y si más de la
  mitad de las inserciones completas tienen su centro dentro del intervalo
  de energía. No sumar paneles ni réplicas. Verificar partición de tramas,
  estados y ediciones, repetir la ejecución y comparar agregados.
  Solo salidas nuevas. Sin audio, identificadores o predicciones individuales.
