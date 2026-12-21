# 8.1 | Protocolo previo de decodificación continua

Base 2db0518. Trabajar solo con observaciones sintéticas en memoria.
No entrenar, extraer audio, cargar datos privados ni cambiar los modelos,
la puntuación Forward, los formatos o la interfaz de palabras aisladas.

1. Concatenar modelos izquierda-derecha con estado inicial único y final
   absorbente. Entrada uniforme sobre las palabras y, si se declara, un
   modelo de silencio. Por defecto reservar 0,4 de la fila final para
   salir; de esa masa, 0,25 termina la secuencia y el resto se reparte
   uniformemente entre las siguientes entradas. Permitir repetir palabra
   sin pausa. Desde silencio no reiniciar silencio; puede prolongarse,
   preceder o seguir palabras, o ser toda la secuencia.
2. Viterbi logarítmico exacto, sin poda. Exigir salida completa, conservar
   ceros imposibles y distinguir reinicio de permanencia. Empate exacto:
   menor estado final, luego preferir transición interna y menor predecesor
   en orden temporal inverso. Estados ordenados por etiqueta y posición.
   Devolver tramos [inicio, fin) y camino, no probabilidades de confianza.
3. Contrastar con enumeración exhaustiva independiente de trayectorias
   pequeñas, no con Forward. Comparar existencia, puntuación logarítmica
   (tolerancia absoluta 1e-10), estados y reinicios exactos. Usar todas las
   secuencias binarias de 1 a 6 tramas sobre dos palabras de dos estados,
   con y sin silencio de un estado, en discreto y gaussiano diagonal.
   Incluir pruebas específicas de empates, modelos de una trama, rutas
   imposibles, entradas inválidas y secuencias largas.
4. En un segundo panel separable, comprobar la transcripción y todos los
   límites conocidos sin darlos al decodificador. Dos palabras, todas las
   cadenas de una a tres palabras, con o sin silencio en cada frontera
   incluida la inicial y la final, además de silencio solo. Duraciones
   variables y repeticiones. Ambos tipos de emisión. Exigir 100 % de
   paridad y de reconstrucción en estos controles de construcción.
5. Repetir el evaluador en destinos nuevos, verificar controles y guardar
   solo agregados. No interpretar la paridad como WER ni como evidencia
   de rendimiento en grabaciones de personas. WER/CER pertenecen a 8.2.
