# 4.4.5: cobertura y pendientes al final de /u/

Análisis descriptivo con E congelada. Reutilizar únicamente los pasos
admisibles de [4.4.4](vowels_slopes_444.md) en los 30 «uno» iniciales y
los 12 «uno» del panel de cinco vocales, siempre por separado. No condicionar
por ganador, acierto, dirección de la pendiente ni posición respecto al pico.
No entrenar, cambiar umbrales ni buscar un punto de corte.

1. Antes de comparar valores, contar pasos y clips. Para un lector con
   intervalo [a,b), el paso entre centros t y t+10 ms es interior si
   a ≤ t < t+10 < b; es cruce si a ≤ t < b ≤ t+10. Los demás no entran.
   No crear pasos a través de huecos. La unidad es el desplazamiento del
   centro, no dos ventanas de audio independientes.
2. Análisis principal: exigir consenso previo de /u/ (IoU ≥ 0,5) **y**
   coincidencia de clase en ese paso de ambos lectores. El final de la
   intersección por sí solo no prueba un cruce compartido. Contar pasos
   discordantes y distinguir falta de referencia de falta de candidatos.
   Repetir por lector con sus propias marcas, sin sumarlos.
3. Para comparar dentro del mismo clip exigir el cruce y el paso interior
   inmediatamente anterior: tres centros contiguos. Si no hay pares no
   estimar diferencias. Con pocos pares describirlos sin inferir validez
   poblacional. Como sensibilidad usar la media de todos los pasos interiores
   del mismo clip frente a su cruce. Un voto por grabación.
4. Comparar energía transformada, periodicidad ponderada, prioridad y
   puntuación total en dB/10 ms. Informar medias de cada lado, diferencia
   cruce menos interior, mediana de diferencias y signos. Una diferencia
   negativa expresa menor pendiente, no necesariamente caída de nivel.
5. Control de interpretación: contar pasos interiores donde ambas ventanas
   de 70 ms están contenidas en /u/. En el primer panel contar también
   cruces cuyo centro final cae en la /n/ de consenso. No equiparar final
   del núcleo anotado con inicio de la nasal ni ausencia de marca con ausencia
   de sonido. Las referencias visuales no son verdad fonética humana.
