# 4.8.6: protocolo previo de disponibilidad y selección de polos

Sólo desarrollo sintético. Sin ajustes, grabaciones ni entrenamiento.
Verificar el manifiesto de 4.8.5 y su cadena antes y después. Dos
ejecuciones completas, directorios nuevos. No activar el asimétrico.

1. Las 720 ondas congeladas de 4.7 (240 configuraciones a limpio, 20 y
   10 dB). Reconstruir las rutas originales 4.5 y D desde audio y comprobar
   su igualdad con la inferencia de 4.8. No usar referencias, regiones,
   etiquetas ni ruido para seleccionar polos, ternas o trayectorias.
2. Después de inferir, puntuar 6 tramas de transición y 14 estables por
   señal. Foco previo: 288 tramas de transición de /i/ a 10 dB. Medir
   F1, F2, F3, F2+F3 y F1+F2+F3 a ±100 Hz, inclusive. Las omisiones
   cuentan como fallos y se separan de la ausencia de polo observado.
3. En cada nivel (estables, rango y ancho, soporte espectral), exigir un
   polo distinto por rol en orden de frecuencia; no exigir aún 180 Hz.
   Después exigir que haya una misma terna admitida con los roles correctos
   en sus posiciones. Distinguir ausencia total de ternas, bloqueo por
   posición o separación y falta de candidato. Desglosar también los roles
   sin polo estable y sin candidato para no atribuir a un solo rol ausencias
   simultáneas. Los órdenes Burg pueden mezclarse como en el banco original.
4. Medir aciertos de la elección local, de DP y del suavizado original.
   Contar pérdidas y recuperaciones pareadas entre etapas, incluidas
   salidas correctas sin terna viable en la trama. Partición excluyente de
   fallos finales: sin periodicidad, sin polos suficientes, descartes,
   sin terna, bloqueo, fallan local y DP pese a viabilidad, DP pierde un
   acierto local, suavizado pierde un acierto DP. No confundir coste
   local con selección irreversible ni viabilidad con techo del suavizador.
5. Desglosar por vocal, SNR y región. Cotejar F2, F3 y su intersección
   con 4.7.1, los controles compartidos con 4.8.5 y los totales de 4.8.
   Las tramas solapadas no son réplicas independientes; la comparación
   con referencias es un diagnóstico, no un selector para producción.
