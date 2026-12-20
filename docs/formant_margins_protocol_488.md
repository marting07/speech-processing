# 4.8.8: protocolo previo de los cinco términos de Consensus

Sólo desarrollo sintético. Congelar la cadena de 4.8.7 antes y después.
Dos ejecuciones nuevas, sin ajustes, entrenamiento, voz real ni cambios
a 4.5, D, el banco Burg o el suavizador compartido.

1. Tomar las 48 ondas de /i/ a 10 dB del generador congelado. Inferir
   sobre las ondas completas sin referencias. Reconstruir para las dos
   rutas las 576 filas de transición de 4.8.6, incluidas omisiones, y
   verificar las 288 claves y las 83 tramas viables de 4.8.7.
2. Reproducir los cinco sumandos por polo y posición, y el coste de
   todas las ternas admisibles de ambas rutas. Usar la elección y el orden
   de desempate originales. Sólo después consultar las referencias:
   exigir simultáneamente F1, F2 y F3 a ±100 Hz, extremos incluidos.
3. Por ruta y trama viable registrar el mínimo local, el mínimo correcto,
   el mínimo incorrecto y la elección de DP. Coste local sin continuidad.
   Margen firmado = mejor correcta menos mejor incorrecta; positivo
   desfavorece acertar. En fallos la incorrecta es la elegida. En aciertos
   la correcta es la elegida y se usa la incorrecta como control. No
   fabricar margen si todas son correctas. Medir rango de la correcta
   por coste, alternativas correctas y empates. Tolerancia 1e−8 sólo en
   controles numéricos y clasificación de empates, no en selección.
4. Separar ancho, contraste, MDL, rango y respaldo; registrar aportes
   por rol, suma, medias, medianas y mayor contribución positiva
   (negativa en controles). Contar empates aparte. Separar fallos
   locales que DP recupera o no, roles locales fuera de margen y saldo
   final. Incluir sensibilidad a igual peso por configuración sintética.
5. Contraste pareado: aplicar los costes ya congelados de D a las mismas
   dos ternas óptimas de 4.5 y separar el cambio de los cinco sumandos
   del cambio por reemplazo de mínimos. Registrar aciertos ganados y
   perdidos sin confundir el margen local con el coste temporal de DP.
   No usar la mejor correcta para modificar la trayectoria ni deducir
   el resultado de una ablación a partir de un único par. Ventanas
   solapadas y selección por viabilidad: análisis descriptivo.
