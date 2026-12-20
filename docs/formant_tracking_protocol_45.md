# 4.5: protocolo de seguimiento temporal

Experimento fuera de línea, separado de reconocimiento y localización de
vocales. Sin ajuste con los resultados. Reutilizar las tramas y los
candidatos Burg de 4.2 (8 kHz, 30/10 ms, preénfasis 0,97, Hamming,
órdenes 6, 8, 10 y 12). Sin objetivos ni marcas en el estimador.

- Comparar el mínimo por trama de Consensus, la ruta de coste mínimo
  con continuidad, esa ruta con Kalman hacia delante y suavizado hacia
  atrás, y Fusion de 4.2 sin modificar. Igual cobertura; no interpolar.
- Programación dinámica por tramos completos: coste local de consenso
  de 4.2 más suma de cambios absolutos en Hz divididos por 150, con
  tope 3 por formante. Mantener la separación mínima de 180 Hz.
- Estado frecuencia y velocidad por formante. Ruido de aceleración
  de varianza 4e9, R = (ancho/5)² limitado a [100,14400] Hz². Reiniciar
  en huecos o saltos mayores de 350 Hz. Si la estimación no es válida,
  conservar la terna observada. No confundir suavizado con medición.
- Síntesis: cinco vocales estables y cinco deslizamientos al siguiente
  elemento del ciclo a,e,i,o,u; 0,5 s, F0 113, 159 y 217 Hz. Limpio,
  30, 20 y 10 dB SNR con dos semillas por condición ruidosa. Informar
  MAE de F1/F2/F3 en tramas detectadas y acierto conjunto a ±100 Hz
  sobre todas las tramas. Contar saltos >350 Hz entre tramas consecutivas.
- Voz real: 50 clips MSWC de desarrollo de 4.3.1, sin nuevas lecturas.
  Analizar el clip completo antes de consultar la referencia. Dentro del
  intervalo de consenso usar tramas totalmente contenidas, al menos tres
  ternas válidas y mayoría estricta. Mediana por clip; discrepancia en Hz
  por formante con soporte explícito. No hay verdad temporal por trama.
  Informar también cobertura y saltos en los clips completos.
