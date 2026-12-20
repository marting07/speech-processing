# 4.4.4: protocolo de descomposición de las subidas de E

Análisis descriptivo de desarrollo. Se consultaron las cantidades por
duración de [4.4.3](vowels_geometry_443.md) antes de fijar este protocolo,
no los componentes de las pendientes. No ajustar, entrenar ni sustituir E.

1. Reproducir los dos paneles con el cierre de E, verificar los centros de
   los seis métodos, las pendientes de 4.4.3 y las clases de resultado.
   Calcular las contribuciones sin referencias, palabra ni lector.
2. Para cada pareja admisible contigua (10 ms), usar 10 log10(nuevo/anterior)
   por factor de E: energía transformada media, periodicidad ponderada y
   prioridad temporal. Verificar la suma contra la pendiente original.
   No interpolar huecos ni crear pendientes en inicios de tramo.
3. Conservar la categoría rise de 4.4.3. En el tramo ganador tomar desde su
   comienzo hasta el primer máximo global, sin incluir la salida. Promediar
   por clip en dB/paso y comprobar contra la razón entre extremos dividida
   por el número de pasos. No incluir los valles ni los inicios sin historia.
4. Comparar aciertos y fallos tardíos por panel y número exacto de pasos.
   Mantener visibles los estratos sin contraparte, pero excluirlos del
   contraste. Para resumir, ponderar ambas medias de cada estrato por su
   número de tardíos. Diferencia = tardíos menos aciertos. Sin duplicar
   clips ni tratar las ventanas solapadas como observaciones independientes.
5. Sensibilidad: comparar solo el último paso de todas las subidas, aunque
   la historia completa difiera. Repetir ambos análisis por lector sin
   mezclar sus hojas. Informar cobertura y rangos de los componentes:
   contar los tardíos dentro de los extremos de aciertos del mismo estrato.
   En estratos con un acierto el rango es un único valor.
6. Interpretar como asociaciones con la posición del centro, no como
   detección demostrada de transiciones fonéticas o validación independiente.
