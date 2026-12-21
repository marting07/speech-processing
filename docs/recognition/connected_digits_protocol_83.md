# 8.3 | Protocolo de desarrollo: dígitos reales unidos

Fijado antes de medir. No es habla continua natural ni una prueba independiente.
Sin búsqueda de parámetros o selección de resultados.

1. Usar los prefijos y controles de procedencia de 6.7, solo desarrollo CV7
   Single Word español. Verificar los 1.600/300 registros, disjunción por
   hablante, clip y PCM. Leer del tar los primeros 48 por dígito de train
   en orden del manifiesto y los 300 de validación, verificando cada PCM.
   Aplicar el recorte de energía de 6.7 con márgenes; si falla, conservar
   la grabación completa, sin descartar errores. Registrar las excepciones.
2. MFCC v2 de 6.7 (8 kHz, 30/10 ms, 15 columnas). Estandarizar por columna
   con media y desviación poblacional de todas las tramas de train, mínimo
   1e-6. Ajustar HMM nuevos en memoria: cinco estados, seis iteraciones de
   Baum-Welch de la aplicación. Discreto: k-means K=64, semilla 13, 30
   iteraciones máximas, sobre una de cada cuatro tramas de train concatenadas
   en orden de dígito y manifiesto. Gaussiano diagonal: mismas grabaciones.
   Silencio digital: modelo de un estado en el vector MFCC del cero,
   varianza 0,01 por eje estandarizado o símbolo reservado adicional para
   coincidencia exacta. No usar los tiempos de referencia para detectarlo.
3. Panel principal: por cada hablante de validación con al menos dos clips,
   unir todos en orden del manifiesto. Panel de repetición: por dígito
   emparejar sus 30 clips sucesivos de dos en dos, sin duplicar toma ni
   hablante dentro del par. No sumar los paneles. En ambos, repetir el
   montaje agregando entre palabras 0, 80 o 240 ms de ceros. Sin fundidos,
   sin ajustar amplitud y sin retirar márgenes. Control separado de silencio
   digital puro de 80 y 240 ms.
4. Extraer MFCC una vez por onda compuesta. Viterbi exacto 8.1 con sus
   valores por defecto, sin cortes, texto ni cardinalidad. Solo al puntuar
   y para el diagnóstico Forward de 8.2, asignar cada trama por su centro
   (120 + 80t muestras) a intervalos semiabiertos del montaje. Las uniones
   no son fronteras fonéticas. Medir WER, CER, exactitud de secuencia,
   S/D/I, MAE condicional y falsas alarmas como en 8.2. No contar réplicas
   de pausa como hablantes independientes.
5. Comprobar los controles congelados y repetir el cálculo. Publicar solo
   agregados. Nunca escribir audio, claves, rasgos, modelos o salidas por clip.
