# 4.8.12: protocolo previo de correspondencia de F3

1. Sólo desarrollo sintético: reproducir las cinco tablas de 4.8.11 con
   las mismas 48 señales de /i/, 20 mezclas por señal a 10 dB, tramas
   8 a 13, 4.5 y D congeladas. Unidad = configuración, réplica y trama.
   Casos: group=missing y stage_union=absent (2.043). No sumar los 14
   huecos con esa barrera ni las pérdidas por ancho. Control descriptivo:
   group=available (2.393), no necesariamente con F3 en cada orden.
2. Extraer los bancos de Burg de limpio y mezcla sin referencias. En cada
   orden (6, 8, 10 y 12) contar pares complejos conjugados antes del filtro
   de estabilidad según 4.8.7, registrando menos, igual o más y cambio neto.
   No identificar una reducción del total con la pérdida específica de F3.
   No convertir periodicidad rechazada ni fallos de resolución en desapariciones.
3. Ancla de 4.8.7: polo limpio admitido más cercano a F3 dentro de ±100 Hz.
   Asociar por frecuencia con raíces estables de la mezcla del mismo orden,
   sin filtrar por ancho. Exigir vecino único recíproco; distinguir falta de
   ancla, conjunto vacío, empate y retorno a otra raíz limpia. Comparar con
   vecinos únicos recíprocos por distancia euclídea en el plano complejo.
   No asignar movimiento a casos sin pareja por frecuencia. Registrar Δf,
   Δángulo, Δradio, Δancho, salida de tolerancia y ancho >600 Hz. No confundir
   distancia a la referencia con cambio desde el ancla.
4. Cruzar emparejamiento y topología por orden; agregar también por
   observación sin contar cuatro veces. Comparar las 59 posiciones con
   ≥10 ausencias en 20 réplicas con las otras 229, por inicio, longitud
   relativa, F0, ancho relativo, nivel inicial y posición temporal. Separar
   la frecuencia del fenómeno por posición de las métricas condicionadas al
   fallo. Ningún ajuste, inferencia causal o extrapolación a voz real.
5. Pruebas de identidades, casos ambiguos, exclusiones y denominadores.
   Dos ejecuciones con distinto número de procesos, salidas nuevas,
   comparación byte a byte y control de integridad al finalizar.
