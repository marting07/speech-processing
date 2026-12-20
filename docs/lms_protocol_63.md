# 6.3 | Protocolo previo: cancelación adaptativa LMS

Base b2da20c. Congelar la cadena de 6.2. Solo simulación, sin uso de voz
real, ajuste posterior, entrenamiento ni reutilización de reservas.

1. Panel nuevo a 8 kHz. Regenerar los 240 diseños de 4.7 (470001+i,
   2.560 muestras). Ruido blanco o coloreado AR(1) con coeficiente 0,85,
   160 muestras de arranque, media cero y RMS uno como en 6.1. Semillas
   630001+i para referencia sincronizada y 640001+i para control independiente
   del mismo tipo. Formar la interferencia pasando la primera referencia
   por un FIR causal de coeficientes (0,0,0.8,-0.32,0.12,0,0,0.23) con
   historia inicial nula. No entregar el canal al filtro. Escalar el ruido
   primario a SNR global 0, 10 y 20 dB; misma ganancia de protección para
   voz y mezclas de cada diseño (pico conjunto 0,9). No cambiar la escala
   de la referencia auxiliar. Usar las mismas mezclas en ambos brazos.
2. LMS clásico causal: 12 pesos nulos, memoria nula, paso fijo 0,001
   en w[n+1]=w[n]+paso·e[n]·u[n]. Predecir antes de actualizar. Sin
   normalización por trama, calentamiento, recorte ni acceso a señales
   verdaderas. Reiniciar por caso. Paso directo como referencia de SNR.
   Verificar aparte 240 controles con voz limpia y segundo canal nulo.
3. Puntuar desde la primera muestra. Para cada brazo repetir desde cero
   con la misma referencia y solo voz o solo interferencia como entrada
   primaria. Con referencia fija la recurrencia es lineal en la entrada
   primaria. Exigir salida completa igual a la suma de las dos respuestas,
   identidad con referencia nula y paridad por bloques (tolerancia 1e-8).
   Verificar longitud, finitud, causalidad y la recurrencia a mano.
4. Por tipo de ruido, nivel y brazo, en conjunto y por vocal: mediana y
   percentil 10 de mejora de SNR contra paso directo, mejoras estrictas,
   empates, regresiones, error vocal RMS relativo (%), atenuación residual
   de ruido (dB), picos > 1 y error máximo de descomposición. Medir
   atenuación por ocho bloques consecutivos de 40 ms sin reiniciar LMS;
   comparar también primeros y últimos 80 ms por señal. Publicar mediana
   de la ventaja pareada en SNR de la referencia útil sobre la independiente.
5. Objetivo por condición sincronizada (240 casos): mediana de mejora de
   SNR positiva y al menos 75 % de mejoras individuales. Como indicador
   de convergencia exigir mediana positiva del cambio de atenuación
   entre primeros y últimos 80 ms. No exigir beneficio al control negativo.
   Publicar también objetivos fallidos. No comparar como si se dispusiera
   de la misma información que en 6.1 y 6.2.
6. Verificar huellas antes y después. Dos ejecuciones a directorios nuevos,
   CSV idénticos, solo agregados. No inferir calidad auditiva ni reconocimiento.
