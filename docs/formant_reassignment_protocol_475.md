# 4.7.5: protocolo previo de pérdidas y recuperación de F2

Sólo el panel sintético de 4.7.4. Verificar la cadena de huellas y
reproducir las 52 filas previas. Mantener LPC 12, los otros órdenes,
Consensus, la ruta 4.5 y el suavizado sin cambios. Diagnóstico posterior
a la inferencia, sin entrenamiento, ajustes ni nuevas grabaciones.

1. Comparar baja 20, alta 20 → 10 en las 14 tramas estables de cada
   una de las 48 configuraciones de /u/. Comprobar las 241 pérdidas y
   la recuperación por separado; conservar los dos grupos sin cambio.
   Repetir recuentos con el control ya fijado de cambio absoluto de SNR
   local de F2 ≤0,1 dB. Umbral inclusivo de ±100 Hz. Omisión = fallo.
2. Registrar por trama sintética y extremo: disponibilidad LPC 12 y unión,
   viabilidad en el rol F2, acierto local, DP y suavizado. Distinguir
   en el extremo fallido las barreras de 4.7.1, detallando el filtro
   según 4.7.2. Clasificar el lado inicial de la recuperación, no el final.
   Contrastar con los aciertos mantenidos. Inspeccionar presencia y
   viabilidad de F3, viabilidad conjunta, cambios de orden, saltos de
   la elección F3 >350 Hz entre condiciones y F2 elegida cerca de la
   referencia F3 (y viceversa). No inferir intercambio por proximidad.
3. Sólo ante fallo DP con alternativa F2 viable, restringir F2 en esa
   trama al intervalo de referencia y resolver el tramo válido completo.
   Descomponer sobrecoste en Consensus local puntual, local del recorrido
   y continuidad de F1, F2 y F3. Repetir conservando exactamente los
   índices de F3 de la ruta original en todo el tramo. Separar bloqueo,
   sobrecoste adicional y empate (tolerancia 1e−8). Verificar monotonicidad.
   No reemplazar las predicciones ni usar las restricciones como método.
4. Guardar sólo tablas sintéticas sin audio ni datos personales. Verificar
   con casos artificiales, paridad de tramas y dos corridas idénticas.
   No sumar contrafactuales solapados como observaciones independientes
   ni interpretar el coste condicionado como causalidad acústica.
