# 4.8.4: protocolo previo del historial de F2

Sólo desarrollo sintético, sin entrenamiento, ajuste ni política nueva.
Comprobar el manifiesto de 4.8.3 y su cadena al inicio y al final.
Repetir dos veces las 720 ondas, con nuevas salidas. Reproducir las
1.840 filas de 4.8.3. No modificar las rutas 4.5 y D ni mezclar sus saldos.

1. Para cada ruta DP congelada, contrastar shared con spare_f2 sobre
   la trayectoria completa. La segunda conserva F2 en todos los saltos
   exclusivos de F3 (>350 Hz); un hueco o salto de F1 o F2 sigue cortando.
   Observar la misma medición DP, ancho, predicción, innovación, varianza
   de innovación S, ganancia, estimación filtrada, corrección hacia atrás
   y guarda. No imputar predicción ni innovación en un reinicio.
   Exigir paridad con el suavizador congelado, comprobar el filtrado y la
   reconstrucción aditiva en Hz con tolerancia absoluta 1e−8.
2. Puntuar después de inferir. Incluir 6 tramas de transición y 14
   estables por señal. Contar omisiones aparte como fallos sin MAE.
   Separar tramas con ampliación sólo anterior, sólo posterior, ambas
   o ninguna respecto a shared. Comparar aciertos de F2 y conjuntos a
   ±100 Hz, MAE y cambios entre filtrado y salida final, incluyendo los
   controles donde ambos aciertan o ambos fallan. Desglosar por vocal,
   nivel y región. Foco previo: las 288 transiciones (tramas) de /i/
   a 10 dB. No confundir el cambio de corrección con efecto futuro puro.
3. Diagnóstico de un corte a la vez: unir sólo para F2 los dos segmentos
   shared contiguos en cada salto exclusivo de F3. Conservar los demás
   cortes, F1, F3 y guarda conjunta. Comparar por separado las tramas
   anteriores (se añade futuro) y posteriores (se añade historial) dentro
   de cada región, aunque el corte caiga fuera. Registrar longitud de
   historial, salto, R y |innovación|/sqrt(S) de la primera predicción
   conservada en el borde. Describir por bandas prefijadas ≤1, (1,2] y >2
   sin optimizarlas. Separar resultados en el propio borde de los de
   toda la región. Estas intervenciones pueden solaparse y sus efectos
   no se suman para predecir spare_f2.
4. No convertir asociaciones en reglas ni tratar ventanas, bordes,
   rutas o niveles como réplicas independientes. Mantener las referencias
   fuera de la inferencia. Publicar resultados reproducibles sin audio.
