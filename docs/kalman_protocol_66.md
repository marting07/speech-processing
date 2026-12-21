# 6.6 | Protocolo previo: Kalman espectral de un canal

Base 0176edd. Fijar estas decisiones antes de medir. No escoger parámetros
ni método por resultado. Mantener los controles de 6.1 a 6.5 sin cambios.

1. Panel congelado de 6.1: los mismos 240 diseños (48 por vocal), control
   limpio, ruido blanco y coloreado a 0, 10 y 20 dB. Misma mezcla y
   calibración independiente de 400 ms para sustracción de magnitud,
   potencia, Wiener y Kalman. No usar el segundo canal de 6.3 a 6.5,
   el ruido exacto, la voz limpia ni etiquetas para estimar la salida.
2. Fuera de línea, rejilla de 6.2 a 8 kHz: Hamming simétrica de 240,
   salto 80, 121 bins. R por bin: potencia media en tramas completas de
   calibración. S = máximo entre cero y potencia local de la mezcla
   menos R (vecinos 1:2:1 con extremos repetidos). Son estimaciones.
3. Estado complejo por bin, observación Y=X+V. Transición
   a=0,7·exp(j·2πk·80/240), proceso Q=(1−0,7²)S. Primera predicción de
   media cero y varianza S inicial. Después predecir a·X y |a|²P+Q.
   Actualizar con K=P⁻/(P⁻+R), K=1 si R=0. Covarianza de Joseph, sin
   suelo de ganancia ni limitador, estado nuevo por señal. Respetar
   DC, Nyquist y simetría conjugada. No aplicar una máscara estática.
4. Exigir longitud y finitud, 0≤K≤1, varianza no negativa y coherencia
   de Joseph con (1−K)P⁻ (tolerancia 1e-8). Reaplicar la recursión con
   K de la mezcla a voz y ruido por separado solo para evaluar. Exigir
   error aditivo e identidad limpia ≤1e-8. Verificar también el caso
   escalar a mano y una solución independiente de mínimos cuadrados.
5. Como en 6.2: por condición y vocal, mediana y percentil 10 del
   cambio de SNR, mejoras, empates, pérdidas, picos >1, reducción de
   ruido y error vocal. Objetivo por condición: mediana positiva y al
   menos 75 % de mejoras estrictas frente a no filtrar. Comparaciones
   pareadas con los tres métodos: victorias, empates, pérdidas y
   medianas de diferencias en SNR y error vocal. Publicar también fallos.
6. Verificar huellas antes y después, reproducir las 126 filas de 6.1 y
   las 42 y 72 de 6.2 (claves y conteos exactos, métricas a 1e-8).
   Dos ejecuciones en destinos nuevos, CSV idénticos localmente. Solo
   agregados sintéticos. Sin escucha, reconocimiento, datos ni hardware.
