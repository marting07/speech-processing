# 7.1.2 | Margen de F3 y criterio de cierre

Protocolo previo. Solo panel sintético 4.7, 240 diseños por nivel,
48 por vocal. Misma mezcla, semillas y 14 tramas estables de 7.1.1.
Escala 0,90, tono y duración 1. No cambiar el audio de 7.1, PSOLA,
4.5 ni las variantes de 4.8. Sin ajuste, grabaciones ni reconocimiento.

1. Aplicar 4.5 y A, B, C, D de 4.8 a la misma salida. Ninguna recibe
   la referencia. Medir por señal la mediana temporal de ternas finitas;
   acierto a ±100 Hz inclusive respecto a cada centro de diseño por 0,90.
   Ausencias son fallos. Publicar aciertos de F1, F2, F3 y conjuntos,
   error absoluto mediano y ganancias/pérdidas de F3 frente a 4.5.
   Comparar por nivel y vocal; no seleccionar variante por caso.
2. Separar dos controles privilegiados. Por trama antes del suavizado,
   la cobertura de ternas legales con F3 próxima es el techo de selección
   de polos. Por señal, obligar a DP a elegir F3 próxima en todas las
   tramas viables a la vez, preservando opciones donde no sea viable,
   y suavizar como 4.5. Es una simulación con referencia, no una cota
   matemática de la mediana ni un método desplegable.
3. En cada fallo de DP con opción próxima comparar el coste Consensus
   local mínimo entre ternas próximas y el mínimo libre. Separar F1,
   F2 y F3 y, para F3, ancho, contraste, MDL, rango y apoyo. Aparte,
   imponer la restricción solo en esa trama y reoptimizar la ruta
   completa. Atribuir el incremento a coste local central, exterior y
   continuidad por formante. Verificar identidades a 1e-8. No sumar
   intervenciones individuales para predecir el resultado conjunto.
4. Criterio de inversión, no de significación: una misma variante sin
   referencia debe ganar al menos 5 puntos porcentuales netos en F3
   (12/240) a cada nivel ruidoso, mejorar /o/ y /u/ por separado en
   ambos y no bajar los aciertos globales de F1 o F2 en ningún nivel
   ni los de F3 en limpio. Solo entonces proponer 7.1.3 para confirmar
   en otros diseños. En caso contrario cerrar 7.1.x sin sustituir 4.5.
5. Verificar hashes antes y después. Reproducir 7.1 en la métrica de
   error de F3 y cotejar con las 18 filas de 7.1.1 al disponer de su CSV.
   Repetir con distinto paralelismo y comparar los agregados. Ninguna
   cifra mide calidad perceptual o generalización a voces reales.
