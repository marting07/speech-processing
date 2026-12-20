# 4.9.6: protocolo previo de raíces limpias y con ruido

1. Reutilizar las 24 fuentes sintéticas de /i/, sus 20 realizaciones y los
   seis centros 8–13 de 4.9.5. Limpia = fuente con la misma rampa de entrada
   desde −12 dB; comprobar muestra a muestra limpia + ruido = mezcla débil
   previa. Ruido calibrado a 10 dB sobre la fuente de 0 dB, sin recalibrar.
   Longitudes relativas 0,9 y 1,1 en exploración; 1,0 en contraste interno.
   El panel es de desarrollo, no inédito. Cada fuente limpia se procesa una
   vez y se repite como comparador, no como 20 observaciones independientes.
2. Preparar por separado cada señal completa con los bancos LPC-B/C
   congelados, incluida su estimación interna de ruido, máscara periódica,
   preénfasis y ventanas. Sin forzar detecciones. Órdenes 6, 8, 10, 12.
   No modificar 4.5 ni D. Comprobar decisiones ruidosas contra 4.9.1 y los
   centros coherentes, disponibilidad y geometría contra 4.9.5.
3. Puntuar sólo tras inferir. Por orden y por unión, distinguir puerta
   cerrada, cálculo no resuelto, ninguna raíz compleja estable a ±100 Hz
   inclusive de F3, frecuencia fuera del rango, ancho >600 o <10 Hz,
   otros descartes y candidato aceptado. Contar altas y pérdidas de
   candidato con respecto a limpio. Candidato no implica terna ni selección.
   En la unión no sumar órdenes. Separar raíces ausentes en limpio de
   raíces cercanas ya rechazadas en limpio.
4. Por orden, anclar el candidato limpio admitido más cercano a F3.
   Asociarlo únicamente si hay vecindad recíproca única por frecuencia entre
   todos los polos complejos estables del mismo orden. No casar entre órdenes.
   Distinguir desplazamiento fuera de ±100 Hz, cruce del límite superior,
   otros descartes, falta de polos, ambigüedad y posible reemplazo si otra
   raíz mantiene la oferta. Registrar distancia, dirección, ancho y radio;
   no inferir identidad física ni llamar desaparición a un emparejamiento
   incierto. Si coinciden desplazamiento y ensanchamiento, priorizar el
   primero en la partición y contar explícitamente el solapamiento.
5. Presentar panel completo por banco sin duplicar selectores, y los grupos
   coherentes de 4.9.5 por ruta: sin raíz, filtradas, demás errores y aciertos.
   Comparar raíces limpias, pérdidas y anchos con esos controles. Mantener
   la referencia fuera de la inferencia. Ningún ajuste o nueva trayectoria.
6. Probar límites y ambigüedades, identidades, cobertura, integridad y salida
   exclusiva. Ejecutar dos veces con distintos procesos y comparar byte a byte.
