# 4.8: protocolo previo de las variantes de Consensus

No ajustar coeficientes después de medir. Experimento aislado, sin cambiar
4.5, la UI ni los controles previos. Los nombres A/B/C/D aquí son propios
de 4.8. Sin grabaciones, entrenamiento, instalaciones ni rutinas DSP externas.

## Inferencia

Sólo la onda a 8 kHz. Reutilizar análisis de 4.5 (30/10 ms, preénfasis
0,97), Burg 6/8/10/12 y las mismas ternas, máscara, costes de continuidad,
DP y suavizado. Cambiar sólo los costes locales indicados. Conservar MDL
y penalización de rango. No usar SNR, onda limpia pareada, etiquetas,
referencias ni fronteras en la inferencia.

Planitud Q de un conjunto de bins: media geométrica de potencia dividida
por media aritmética. Usar potencias normalizadas por su máximo, piso
relativo 1e−12 en ambas medias y Q=0 para silencio. Proxy de espectro
difuso, no estimación calibrada de ruido. Los factores van de 0,5 a 1
para no anular los términos originales.

- A: multiplicar el término ancho B/450 por 1−Q/2, con Q de toda la
  trama, excluyendo DC y Nyquist.
- B: sustituir el respaldo por −0,6 veces el voto medio de los otros
  órdenes capaces de ocupar la posición. Para cada orden, máximo de
  max(0,1−|Δf|/150) entre polos que aparecen en alguna terna admisible
  en esa posición. Un orden elegible sin vecinos aporta cero y cuenta en
  el divisor. Sin otro orden elegible usar cero. No usar DP para votar.
- C: multiplicar el término de contraste original por 1−Q/2 usando
  bins a ±500 Hz del polo, incluidos extremos disponibles.
- D: combinar A, B y C en un solo coste. Sin coeficientes adicionales.

## Evaluación

1. Reproducir las 100 filas de 4.5 de 4.7 y verificar la cadena de
   manifiestos hasta 4.7.6 antes y después. Exigir paridad de la ruta
   sin cambios, sus mediciones, suavizado y máscaras.
2. Ejecutar los cinco métodos en las mismas 720 ondas del factorial de
   4.7 (240 configuraciones a limpio, 20 y 10 dB). Puntuar después,
   tomando 6 tramas de transición y 14 estables. Sin evaluar tramas
   mixtas o no sonoras. No unir regiones ni atravesar huecos en saltos.
3. Principal: acierto simultáneo de F1, F2, F3 a ±100 Hz en todas las
   tramas evaluables, contando omisiones como fallos. Por método frente a
   4.5: ganancias, pérdidas, MAE en detecciones, saltos >350 Hz y sus
   denominadores. También por formante, vocal, SNR y región, incluyendo
   cruces vocal × ruido y control específico de F2 de /u/.
4. Describir cuántas configuraciones mejoran, empatan o empeoran en
   acierto conjunto acumulando los tres niveles; no tratar las tramas
   como réplicas independientes. No promover variantes automáticamente.
   Para considerar una candidata a réplica exigir más aciertos globales,
   no aumentar saltos ni MAE de ningún formante y no perder aciertos
   conjuntos en ningún marginal por vocal o por SNR.
5. Probar fórmulas, separación y combinación de términos, empates,
   huecos, regresiones y repetibilidad en dos salidas nuevas. Sólo
   agregados, no audio. Panel de desarrollo reutilizado, no evidencia
   de generalización a hablantes reales.
