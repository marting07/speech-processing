# 4.10.2: protocolo de auditoría interna de F3

Análisis diagnóstico posterior a 4.10.1, sin ajuste ni promoción. Repetir sólo
Burg y LPC-E con la señal completa y el panel sintético de desarrollo de 4.10.
Conservar ambos selectores, DP, cortes, Q, R y protección final. No usar la
referencia para calcular estados ni controles. Fijar antes del cómputo:

1. Verificar las huellas anteriores y la igualdad de detección, decisiones y
   errores archivados de las 70.272 filas de 4.10 y de las trayectorias binarias
   de 4.10.1. Comparar la salida reconstruida de los tres formantes con el
   seguimiento original en toda la señal, incluidos huecos. Verificar la pasada
   directa de F3 por el último estado de cada prefijo evaluado (tolerancia de
   redondeo 1e−8 Hz para la recursión escalar independiente).
2. En las tramas 8–13 registrar error firmado estimación menos referencia,
   desplazamientos y aciertos (±100 Hz inclusive) en DP, pasada directa,
   pasada hacia atrás y protección final. Contar ganancias y pérdidas de cada
   paso; huecos como fallos, no como errores de cero Hz. Registrar ancho de F3,
   R, predicción, innovación, varianza de innovación, ganancia y límites del
   tramo conjunto. No imputar ganancia en el inicio de un tramo.
3. En pares detectados recortar cada tramo a la intersección que contiene la
   trama. Dentro de ese intervalo cruzar las dos secuencias de anchos de F3
   con las dos trayectorias DP, manteniendo F1/F2 y la protección del receptor.
   No unir tramos ni recalcular DP. Separar por diferencia el efecto del
   contexto exterior y, por promedio de ambos órdenes de sustitución, anchos
   y trayectoria receptora. Reconciliar con el saldo original, incluidos los
   casos sin detección conjunta. No interpretar el recorte como efecto causal
   de quitar o añadir cortes.
4. Comparar sin promediar selectores, niveles ni particiones. Focos ya
   conocidos: contraste, entrada débil, explosión 1/32 (tramas 8–10) y
   fricación 32/32 (8–13); describir las ganancias por conservación cuando
   ambos DP acertaban, sin tomarlas como muestra representativa. Comprobar
   controles limpios, todo el barrido de 4.10 y exploración. Registrar dos
   ejecuciones reproducibles en directorios nuevos.
