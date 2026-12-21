# 8.5 | Protocolo previo: apertura y duración de palabra

Hipótesis: cobrar por palabra o por duraciones improbables reduce las
inserciones observadas en 8.4, a riesgo de perder palabras repetidas.
Fijar estos criterios antes de medir. No elegir pesos con validación.

1. Reproducir desarrollo CV7 de 8.3: misma selección verificada, recortes,
   480 tomas de entrenamiento y 300 de validación. Ajustar una vez ambos
   bancos de modelos y el codebook con entrenamiento. No leer prueba.
   Compartir la matriz de cada montaje entre variantes, sin etiquetas,
   cortes, número de palabras ni pausas de referencia en la búsqueda.
2. Control: decodificador 8.1 sin cambios. Exigir igualdad de todas las
   columnas de las 16 filas Viterbi de 8.3 (12 de voz y 4 de silencio).
   Mantener salida 0,4, terminación 0,25, vocabulario, silencio y emisiones.
3. A: restar ln(1000) por palabra emitida, también la primera y cada
   repetición. B: restar 0,5 × ((ln d − μ)/σ)² por palabra de d tramas.
   μ y σ son media y desviación poblacional del logaritmo natural de los
   conteos de tramas MFCC de entrenamiento por dígito; mínimo σ = 0,15.
   Es una penalización relativa al centro, sin término de normalización.
   C: sumar ambos costes. Ningún coste adicional para silencio. No ajustar
   estos valores por familia, longitud, pausa, palabra verdadera o panel.
4. Maximizar exactamente sobre todas las segmentaciones completas. Validar
   frente a enumeración exhaustiva de caminos diminutos con ambas emisiones,
   silencios y repeticiones. Con coste cero comparar puntuaciones con 8.1;
   conservar el camino original de 8.1 como control ante empates.
5. Informar WER, CER, S/D/I, exactitud de secuencia, cambios de exactitud
   por pares, errores de tiempo, ocupación de pausa y falsas alarmas en
   ceros puros. Separar una voz y repeticiones entre voces; 0, 80 y 240 ms
   añadidos. No sumar réplicas. Contraste principal: una voz, 0 ms.
6. Criterio exploratorio por variante y familia frente al control: menos
   inserciones y menor WER en el contraste principal; en cada una de las
   seis condiciones de voz, no aumentar WER ni reducir secuencias exactas,
   y no aumentar la tasa de omisiones en más de un punto porcentual
   absoluto. Sin fallos de camino ni falsas alarmas en silencio puro.
   Una mejora parcial no sustituye la referencia. No es prueba con habla
   continua natural ni validación con hablantes inéditos.
7. Verificar huellas antes y después. Repetir y comparar agregados en
   destinos nuevos; sin guardar audios, modelos, identificadores ni
   predicciones individuales.
