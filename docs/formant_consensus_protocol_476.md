# 4.7.6: protocolo previo de descomposición local

Sólo síntesis de 4.7.5. Verificar huellas antes y después y reproducir
sus cinco CSV (891 filas). No cambiar LPC 12, los otros órdenes, filtros,
costes, DP ni suavizado. No evaluar pesos nuevos ni usar audio humano.

1. Registrar las 672 tramas estables de /u/ del contraste 20/20 → 20/10.
   Analizar la segunda mezcla, sin usar objetivos en la inferencia. Dos
   grupos fijados por 4.7.5: loss con fallo local_and_dp y terna viable
   (181); kept con error local, acierto DP y final (154). Repetir en el
   subconjunto local de 4.7.4 (cambio absoluto de SNR de F2 ≤0,1 dB).
   No incluir la única ganancia final, las 15 pérdidas con acierto local
   ni pérdidas sin terna viable. Verificar los grupos contra las trazas.
2. Usar los polos, ternas e índices congelados. Reconstruir los cinco
   términos por polo y posición con 4.5.3 y verificar cada suma frente
   al coste de 4.5. Elegir después el mínimo local entre las ternas con
   F2 a ±100 Hz, sin exigir acierto de F1 o F3. Preservar orden de empate.
   Registrar elección local, alternativa y terna de DP. Verificar que
   el sobrecoste local no sea negativo (tolerancia 1e−8).
3. Diferencias = alternativa menos mínimo local. Desglosar por ancho,
   contraste, MDL, rango y respaldo, y por F1/F2/F3 y total. Informar
   medias, signos, mayor penalización positiva única (empates aparte)
   y cuántas veces el término supera por sí solo el margen entre esas
   dos ternas. No es una reoptimización sin el término ni una predicción
   de mejora. Separar cambios de índice F3 y coincidencia de DP con la
   alternativa en F2 y en la terna completa.
4. Controlar la concentración por configuración: además de promedios de
   trama, promediar medias de configuración y comparar ambos grupos sólo
   en configuraciones compartidas cuando existan. No asumir independencia
   entre tramas, ni atribuir causalidad. Verificar con ternas artificiales
   y repetir en salidas nuevas. Sólo trazas sintéticas y agregados.
