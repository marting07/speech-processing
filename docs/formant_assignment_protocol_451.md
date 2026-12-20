# 4.5.1: protocolo de diagnóstico de F2 y F3

No ajustar parámetros, entrenar, cambiar el seguimiento ni usar reservas.
Validar el manifiesto de 4.5 y reproducir sus dos tablas de desarrollo.
Usar los 50 clips de 4.3.1 y el consenso visual ya fijado. Analizar primero
el clip completo, sin referencias. Comprobar que las ternas reconstruidas,
órdenes y anchos coinciden con 4.5. Sólo después evaluar.

1. Por referencia disponible de F2 o F3 usar la misma ventana de consenso,
   tramas completas y mediana de 4.5. Acierto si el error absoluto no excede
   100 Hz. Separar abstenciones, aciertos comunes, pérdidas, recuperaciones
   y fallos comunes de local a DP. Informar cambios de DP a suavizado.
2. En núcleos medibles clasificar cada trama por formante: sin terna,
   DP cercano, sin polo admitido cercano, polo cercano pero no asignable
   en esa posición o alternativa viable omitida. Para estas dos últimas
   situaciones distinguir si el mínimo local estaba dentro del margen.
   Registrar tramas en las que otra posición ocupa el intervalo de la
   referencia y la dirección; no equivale a un intercambio demostrado.
   Una frecuencia ajena a las referencias disponibles no prueba que sea
   una resonancia espuria. Informar por separado los núcleos no medibles.
3. Para cada omisión viable repetir la minimización en todo el tramo
   contiguo válido, restringiendo sólo la terna de esa trama en el
   formante analizado a ±100 Hz. Restar costes de la ruta original a los
   de la mejor ruta restringida: suma local de Consensus y continuidad
   por F1, F2 y F3, incluyendo ambos lados del núcleo. Verificar margen
   total no negativo (tolerancia 1e-8). Clasificar si el coste local de
   la ruta alternativa mejora pero la continuidad compensa, lo contrario,
   ambos desfavorecen o hay empate. Distinguir el cambio local puntual
   del coste agregado del recorrido. No sumar como evidencia independiente
   contrafactuales solapados ni interpretar la restricción como corrección.
4. Verificar con ternas artificiales, enumeración exhaustiva y pruebas de
   regresión. Publicar sólo agregados, sin audio ni identificadores.
   Los objetivos son constantes por núcleo, no verdad por trama.
