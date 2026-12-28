# T.8 | Protocolo previo de visualización

Base b1d77f7. Solo desarrollo CV7 de T.6, sin reservas ni D2.5. Repetir
en memoria los seis entrenamientos originales (log-Mel y MFCC; semillas
17, 29, 47; 400 pasos). Sin seleccionar modelos, cambiar parámetros ni
guardar pesos. Validar la selección y los PCM con el lector de T.6.

1. Exigir 1489 ejemplos aceptados de entrenamiento y 287 de 300 para
   validación. Reproducir las seis matrices completas de T.6 incluidos
   13 rechazos; estos no tienen atención. Comparar logits instrumentados
   con forward (error absoluto <= 1e-10), predicciones individuales y en
   lote. Sin etiquetas en inferencia. Auditar cada bloque y cabeza.
2. Atención A[consulta,clave] sin relleno. Cada fila debe sumar uno
   (tolerancia 1e-10), valores finitos no negativos. En cada palabra:
   distribución recibida = media de filas, concentración = media de
   1 - entropía(fila)/ln(T) (no definida para T=1), distancia temporal
   media absoluta ponderada en ms y masa recibida por tercio según
   (índice+0.5)/T. Ventana 30 ms, salto 10 ms, centros 15+10t ms
   desde el inicio del recorte. No confundir masa recibida con energía.
3. Promediar por palabra aceptada con igual peso; separar aciertos y
   errores por representación, semilla, bloque y cabeza. Reportar medias
   descriptivas y conteos de confusión; no publicar trazas, identificadores,
   audio ni resúmenes por clip. Comparar semillas sin alinear identidades
   de cabezas entre entrenamientos. No inferir causalidad.
4. Visor opcional solo local, sin reproducción, guardado ni rutas de
   exportación por grabación. Filtrar por resultado y dígitos después de
   puntuar todo. Pruebas sintéticas con máscaras, matrices conocidas,
   paridad, controles negativos y Qt sin pantalla.
