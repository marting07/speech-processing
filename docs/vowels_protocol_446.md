# 4.4.6: ventanas cortas en la salida de /u/

Estudio descriptivo de desarrollo con E congelada. Reproducir 4.4.5,
sin usar el ganador, las pendientes ni el acierto para seleccionar audio.
Mantener separados los 30 y 12 «uno». Una observación por clip y duración.

1. Exigir consenso previo (IoU ≥ 0,5). Sea [a,b) la intersección de las
   marcas de /u/ y c el mayor final. Omitir la zona incierta [b,c).
   Para w = 10, 15 y 20 ms: interior I = [b−w,b), posterior P = [c,c+w).
   Control interior A = [b−2w−(c−b),b−w−(c−b)). Así A→I e I→P tienen
   la misma separación y ninguna ventana comparte muestras. Exigir que
   A e I estén enteras en la intersección y P dentro del clip. Si no
   cabe A conservar el par I,P pero no usarlo para el contraste controlado.
   Sin recorte ni relleno temporal. P no implica nasal.
2. Contar cobertura antes de medir. Comparar el conjunto disponible y el
   común a las tres duraciones por métrica. Repetir con cada lector por
   separado usando su intervalo y sin hueco. No combinar hojas.
3. Audio mono a 8 kHz sin preénfasis. Quitar la media por ventana.
   Energía: 10 log10 de la razón de potencias medias. Cambio espectral:
   distancia de variación total entre distribuciones de potencia Hamming,
   FFT propia de 256 puntos, 16 bandas de 250 Hz como en 4.3.3.
   Periodicidad: cambio del máximo de autocorrelación normalizada entre
   retardos 16 y 40 muestras, mismos retardos en las tres duraciones y
   al menos dos periodos posibles. Es un índice restringido (200–500 Hz),
   no F0 ni evidencia de ausencia de periodicidad fuera de esa banda.
   Potencia ≤ 1e−12 o denominador nulo: no imputar valores.
4. Medir I→P en pares completos. En ternas comparar I→P menos A→I por
   clip. Informar medianas y signos; contraste principal: exceso de cambio
   espectral. Energía y periodicidad son diferencias con signo. Registrar
   cobertura común para no atribuir a w cambios de composición. No ajustar
   umbrales ni elegir un selector con estas observaciones.
