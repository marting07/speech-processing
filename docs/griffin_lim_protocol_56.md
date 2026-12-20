# 5.6 | Protocolo previo: Griffin-Lim clásico

Base ceed39c. No modificar CEP1 ni los controles de 5.5. Verificar la
cadena de huellas antes y después. Solo panel sintético 4.7: mismas
720 señales, cinco vocales y 48 casos por vocal y nivel (limpio, 20 y
10 dB). Sin entrenamiento, reservas, datos reales ni ajuste por resultados.

1. Perfil 8 kHz de 5.5, sin preénfasis, Hamming simétrica de 240 muestras
   centrada cada 80, ceros a ambos lados. Entregar al reconstructor solo
   las 121 magnitudes lineales no negativas por trama y la longitud original.
   No entregar fase, señal, controles, F0, etiquetas ni paquetes de CEP1.
2. Fase inicial de la STFT de ruido propio de longitud idéntica, semilla
   560001 reiniciada por señal. Proyectar sobre la magnitud, invertir y
   reanalizar: este primer resultado es GL0. Sin aceleración, iterar 32
   veces más. Conservar GL0, GL1, GL4, GL8, GL16 y GL32, sin elegir el
   mejor paso por señal. Fase unitaria en bins nulos. Respetar la simetría
   hermítica y la ganancia de solapamiento, incluidos inicio y cola.
3. Métrica primaria por iteración: norma de Frobenius de la diferencia de
   magnitudes entre la STFT de la onda reconstruida y el objetivo, dividida
   por la norma del objetivo. Usar espectro completo, no la matriz previa
   a invertir. Exigir por señal valores finitos, longitud idéntica, error
   no creciente (tolerancia absoluta 1e-10 por paso) y mejora estricta de
   GL32 frente a GL0 en el panel. Exigir además silencio exacto con error
   cero en prueba aparte. Comprobar impulsos, cola parcial, signo global,
   fase inicial reproducible y una iteración contra DFT directa.
4. Comparar en la misma rejilla con LPC 5.2, cepstrum completo con fase y
   CEP1, sin introducirlos en el bucle. Verificar los límites reversibles
   de 5.5 y reconciliar los conteos con su CSV. Medir por ruta y nivel,
   global y por vocal: mediana y máximo del error espectral, mediana del
   RMS del error temporal sin realinear ni invertir signos, peor salto del
   error en fronteras de 80 muestras, picos absolutos superiores a uno,
   aciertos YIN a ±5 % en la región vocálica con la definición de 5.5.
   Son diagnósticos, no criterios de inteligibilidad o recuperación de la
   fase original. CEP1 dispone de menos información espectral.
5. Repetir en dos carpetas nuevas y comparar los CSV agregados byte a byte.
   Sin guardar audio, fases ni paquetes. Solo al escuchar, compartir una
   atenuación global entre original, referencias y pasos seleccionables.
