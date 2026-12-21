# 8.6.1 | Protocolo previo: silencio mixto

Hipótesis: un solo estado que admita fondo y cero reducirá las alarmas
del modelo digital sin perder el reconocimiento de las pausas. Una única
mezcla, sin búsqueda de pesos, sin retocar C, sin cambiar la aplicación.

1. Reproducir 8.6 en desarrollo CV7, mismas particiones, recortes, MFCC,
   normalización, cuantizador y modelos. Estimar el fondo únicamente con
   los bloques de entrenamiento de 8.6. Exigir paridad de ambas filas de
   selección y de las 72 de resultados, incluidas las 32 referencias de
   8.5 y las 16 de 8.3. Comprobar huellas antes y después.
2. Para el mismo estado de silencio y cada trama usar la media aritmética
   de las dos probabilidades (discreto) o densidades (gaussiano), pesos
   0,5 y 0,5. Calcular de forma estable en logaritmos. No promediar medias,
   varianzas ni logaritmos. Sin elección por etiqueta, señal o referencia.
   Sin nuevas transiciones, costes ni estados. Conservar control y C.
3. Comparar caminos y puntuaciones de los extremos con la búsqueda
   congelada en pruebas sintéticas y contrastar la mezcla contra
   enumeración independiente en casos pequeños. Medir las tres emisiones
   sobre las mismas observaciones. Compartir el ajuste de entrenamiento.
4. Mantener los paneles separados de 8.6: 65 secuencias de una voz y 150
   pares repetidos entre voces, pausas añadidas de 0, 80 y 240 ms, ceros
   puros y bloques de fondo de validación. WER, CER, S/D/I, secuencias,
   ganancias y pérdidas frente a digital, tiempos, alarmas, ocupación
   de pausa y silencio en interior y extremos de energía como en 8.6.
5. Reutilizar sin cambios los criterios de 8.6 frente a digital por
   familia y búsqueda: menos bloques de fondo con falsas alarmas, ninguna
   en ceros puros, sin fallos de camino; por condición con voz, no subir
   WER ni reducir exactas y máximo +1 punto porcentual de omisiones,
   ocupación de pausas y silencio en cada extremo vigilado. Informar
   también la diferencia frente a fondo solo. No promover automáticamente.
6. Repetir en destinos nuevos, publicar solo agregados y no sumar las
   réplicas. No leer prueba, guardar audio, identificadores o modelos ni
   extrapolar a habla continua natural. Cerrar el contraste sin reajustes.
