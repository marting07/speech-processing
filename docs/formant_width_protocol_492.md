# 4.9.2: protocolo previo de intercambio de anchos F3

1. Sólo el panel sintético de /i/ a −12 dB de 4.9.1, sin reentrenar ni
   cambiar 4.5, D, Burg, LPC-B o LPC-C. Reproducir las cuatro tablas de
   4.9.1 y verificar sus huellas. Las referencias sólo sirven para puntuar
   y definir cohortes, nunca para estimar anchos, frecuencias o cortes.
2. Cohorte primaria: grupo 00 con detección común (1.456 centros con B,
   1.445 con C, por selector). Ambos tienen alguna terna y ninguno ofrece
   F3 dentro de ±100 Hz. No seleccionar por éxito final. Separar los huecos.
   Cada centro pertenece a una configuración, una realización y una trama.
3. Intervención local por centro, en ambos sentidos y dentro del mismo
   selector. Reproducir el intervalo completo del receptor delimitado por
   los cortes originales, incluidos los vecinos fuera de la transición.
   Intercambiar sólo anchos F3 en la intersección de los intervalos que
   contienen el centro. Mantener el contexto exterior del receptor.
   Principal: toda la intersección. Sensibilidad: centro solo y vecinos
   compartidos sin centro. No cruzar cortes ni rellenar huecos. Mantener
   DP, F1, F2, matrices dinámicas y regla de R originales. Cuando se
   intercambia el primer ancho se incluye su efecto en la covarianza inicial.
4. Control sin intercambio: exigir coincidencia con la pasada hacia delante,
   la corrección hacia atrás y la salida protegida de 4.9.1. Comprobar F1
   y F2 antes de la protección y registrar las reversiones de terna.
   Verificar que las intervenciones no modifican las trayectorias originales.
5. Comparar contra el mismo receptor sin intervención: MAE en Hz, cambio
   pareado de error absoluto, aciertos a ±100 Hz, ganancias y pérdidas
   hacia delante, hacia atrás y al final. Separar cambios del filtro y
   de la corrección posterior. Informar dispersión por configuración y
   réplica y efectos en pérdidas y ganancias previas. No sumar las tres
   intervenciones: pueden interactuar. No sumar rutas como independientes.
6. Interpretación: buscar si prestar anchos Burg a las variantes recupera
   aciertos y reduce MAE, y si ocurre lo inverso al prestarlos a Burg.
   No es una propuesta de reemplazo ni una validación sobre voz real.
   Repetir en directorios nuevos, comparar byte a byte y verificar integridad.
