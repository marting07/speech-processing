# 7.2 | Protocolo de cierre de transformación

Base 6ce7496. Sin grabaciones, entrenamiento, cambios de parámetros ni otra
iteración de F3. Separar evaluación objetiva, escucha humana y reconocimiento.

1. Emparejar los 240 diseños sintéticos de 4.7 en limpio, 20 y 10 dB,
   cada uno en las cuatro rutas (tono, duración, escala) de 7.1:
   (1,1,0.90), (1,1,1.10), (0.80,1.25,0.90) y (1.25,0.80,1.10).
   Control PSOLA con el mismo tono y duración. Comprobar las marcas, la
   longitud redondeada, la finitud y la paridad de escala 1 (1e-8).
2. Medir F0 como en 7.1: YIN 40/10 ms desde el inicio sonoro nominal,
   ±5 % respecto al barrido escalado, ausencias como fallos. Conservar
   el umbral global por ruta de 90 % en limpio y 75 % bajo ruido.
   Reproducir los recuentos de ambas salidas contra las filas de 7.1.
3. Medir la envolvente sin LPC ni seguimiento en la región estable.
   Referencia única por diseño: entrada limpia desde la muestra 1280.
   En las salidas empezar en round(1280 por duración). Ventanas completas
   de 240 muestras cada 80 a 8 kHz, restar la media, Hamming y FFT de 512.
   Promediar potencias por bin sobre el tiempo y suavizar con triángulo
   de semiancho 200 Hz normalizado por fila. Convertir a dB con suelo de
   −80 dB relativo al máximo. Evaluar bins de 150 a 3400 Hz.
4. Objetivo común en frecuencia ν: envolvente limpia interpolada linealmente
   en ν/escala. Centrar cada curva por su media en los bins evaluados.
   Error RMS en dB por señal. Comparar las dos distancias al mismo objetivo;
   ganancia = error PSOLA menos error 7.1, empate a 1e-8 dB. Medir también
   si la salida se aproxima más al objetivo que a la curva sin desplazar.
   Criterio global de envolvente por ruta limpia: mayoría estricta de
   señales en cada comparación. Ruido y desgloses por vocal descriptivos.
5. Informar picos, excesos sobre uno, sonoridad anticipada y máximo salto
   entre muestras consecutivas desde el inicio sonoro dividido por el RMS
   de esa región. Comparar saltos por pares (mediana y percentil 95 del
   cambio). No equiparar saltos con clics audibles. Para el cierre técnico
   exigir controles exactos, ningún exceso, F0 y envolvente según lo anterior.
   Publicar también fallos, sin retocar. No certificar calidad perceptual.
6. Repetir con distinto paralelismo y comparar CSV. Verificar hashes antes
   y después, sin sobrescritura. Preparar aparte una escucha ciega de las
   cinco vocales limpias por las cuatro rutas y sus controles, en orden
   aleatorio, sin reproducir ni escribir respuestas en la prueba automática.
   La escucha queda pendiente hasta contar con valoraciones humanas.
