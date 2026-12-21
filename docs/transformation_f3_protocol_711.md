# 7.1.1 | Protocolo de diagnóstico de F3

Base: fusión de #27 (1b83241). Sin modificar 5.7, 4.5 ni 7.1, sin entrenar,
seleccionar parámetros ni leer grabaciones. Congelar controles antes del ensayo.
No es una prueba de escucha ni de aceptación de un algoritmo nuevo.

1. Panel 4.7 completo: 240 diseños (48 por vocal), cada uno limpio, a 20
   y a 10 dB, con ganancia y realización emparejadas. Tono y duración 1.
   Escala 0,90 principal; 1 (PSOLA) y 1,10 como controles. Reproducir los
   54 agregados correspondientes de 7.1 para F3: población, pares, cambio,
   error, error de referencia, dirección y mejora (conteos exactos, tolerancia
   absoluta 1e-8 en Hz). No mezclar escalas ni concatenar los dos niveles.
2. Seguimiento 4.5 del sufijo estable desde la muestra 1280 a 8 kHz:
   14 tramas de 30/10 ms, incluidas las no resueltas. Objetivo de diseño
   = escala por F3 estable original, solo para puntuar. Acierto a ±100 Hz
   inclusive, tanto por trama como sobre la mediana de ternas finitas
   por señal. Una ausencia no es un acierto. No inferir independencia
   de las tramas ni confundir cambio de signo con precisión.
3. Burg 6, 8, 10, 12: disponibilidad estable, admisión y geometría de los
   polos próximos. Unión, terna legal con F3 próxima, Consensus local, DP
   y suavizado. Desglosar fallos finales sin duplicarlos: barrera de 4.7.2,
   sin terna, fallo local y DP, pérdida en DP o pérdida en suavizado.
   Contar también rescates y pérdidas en cada transición.
4. A 0,90 cruzar onda y plan de síntesis (tramos, épocas y radios)
   limpios C o de mezcla N, en ese orden: CC, CN, NC, NN. Contrastar
   NN con CN y NC entre los fallos de NN, incluyendo la intersección.
   Verificar marcas y muestras del replay CC/NN y superposición de voz y
   ruido separados con cada plan (error máximo 1e-10). Plan fijo, no nueva
   detección al sintetizar componentes. Controles solo diagnósticos.
5. Medir potencia media por bin en objetivo ±100 Hz y 3200–3750 Hz con
   preénfasis, ventana y rejilla de 4.5. Contrastar energía alta/objetivo
   y SNR local de componentes procesados por el plan de mezcla. Contar
   estimaciones finales erróneas en la banda alta. Informar las cinco
   vocales, en particular /o/ y /u/. No inferir la posición física de una
   resonancia exclusivamente de un polo, una banda o el estimador.
6. Repetir con distinto paralelismo, comparar tablas, revisar hashes
   antes y después, no sobrescribir salidas. Solo publicar agregados.
