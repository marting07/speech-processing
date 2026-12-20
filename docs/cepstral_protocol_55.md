# 5.5 | Protocolo previo de síntesis cepstral

Base 93dfe0c. Verificar antes y después los controles de 5.4.5 y las
dependencias de esta etapa. No cambiar referencias, algoritmos previos,
semillas, perfiles ni resultados. Solo las 720 señales de 4.7, sin datos
privados: cinco vocales, 48 casos por vocal en limpio, 20 y 10 dB. Sin
ajustes a partir de las métricas. Repetir en dos directorios nuevos,
comparar CSV byte a byte y publicar únicamente agregados por panel y vocal.

1. Usar 8 kHz, Hamming simétrica de 240 muestras, salto de 80, STFT
   centrada con ceros y suma solapada normalizada. Cepstrum real sobre
   logaritmo natural de la magnitud, piso relativo de 1e-12 por trama.
   No usar MFCC, preénfasis ni transformadas externas.
2. Control reversible: cepstrum completo y fase original, no un vocoder.
   Contrastar con el residual completo LPC 5.2, sin mover señales ni
   modificar niveles. Exigir por señal en ambos: longitud idéntica, valores
   finitos, máximo absoluto del error y del salto del error en fronteras de
   80 muestras <= 1e-8 y relación señal/error >= 140 dB. En silencio
   exigir salida exactamente nula. Mantener las reflexiones LPC bajo uno.
3. Síntesis experimental CEP1: coeficientes 0 a 12, F0 estimada (Kalman
   3.1, 40/10 ms) y nivel por trama. Envolvente de fase mínima, excitación
   continua de impulsos y ruido determinista, semilla 550001. Decodificar
   solo los bytes propios, sin fase, muestras, residual ni etiquetas.
   Exigir longitud, finitud, determinismo exacto, silencio y validación de
   paquetes. Probar además impulsos, tonos y colas parciales fuera del panel.
4. Para las tres rutas, resumir el error RMS mediano, peor error de muestra,
   peor salto del error y mínima relación señal/error. Registrar picos sobre
   uno sin atenuar, error absoluto medio de nivel por bloques activos de
   10 ms (RMS original >= 1e-6, piso de salida 1e-8), mediana por panel,
   y aciertos YIN a ±5 % sobre todas las ventanas completas 40/10 ms de la
   región vocálica de 4.7, con su curva de diseño; abstenciones son fallos.
   Las medidas de fidelidad de CEP1 son diagnósticas, sin umbral ni elección
   de ganador. La reproducción aplica solo una ganancia común contra picos.
   No se evalúa inteligibilidad, calidad perceptual ni recuperación de fase.
