# 4.8.11: protocolo previo de pérdidas de F3

1. Sólo panel sintético de 4.8.10: 48 configuraciones de /i/, las mismas 20
   réplicas a 10 dB por configuración y tramas 8 a 13. Reproducir las cinco
   tablas y comprobar los manifiestos. No modificar la generación de audio,
   los candidatos, las puntuaciones de 4.5 y D ni el seguimiento.
2. Contar cada configuración, réplica y trama una sola vez. Verificar la
   partición: 3.335 tramas con terna sin F3 correcta, 2.393 con F3 correcta
   disponible, 32 huecos separados. F3 correcta = ±100 Hz inclusive en la
   tercera posición de alguna terna, sin exigir que F1 y F2 acierten.
3. Reconstruir el banco de Burg desde la mezcla antes de consultar referencias.
   Describir órdenes 6, 8, 10, 12 y unión. Asignar la primera barrera donde
   desaparece el último polo cercano: periodicidad, polinomio sin resolver,
   ausencia de raíz estable cercana, frecuencia 100 a 3.750 Hz, ancho 10
   a 600 Hz (separar ancho excesivo, insuficiente y mixto), soporte espectral
   de al menos −45 dB en ±180 Hz, elegibilidad como F3 con dos polos menores
   y separación ≥180 Hz entre vecinos. En huecos distinguir periodicidad y
   falta de terna. No confundir penalizaciones blandas con exclusiones.
4. La elegibilidad por orden usa el orden del tercer polo, no exige que los
   otros dos provengan del mismo. Comparar cobertura exclusiva y solapada
   sobre las 5.760 observaciones, barreras en el subconjunto de pérdidas y
   por posición temporal. Medir distancia absoluta al polo estable más cercano
   si falta uno dentro de tolerancia y mínimo ancho cercano si todos son
   demasiado anchos. Contar por barrera las recuperaciones finales de 4.5 y D
   y por trama la recurrencia en ≥10/20 réplicas. No tratar ventanas solapadas
   ni réplicas de una misma fuente como hablantes independientes.
5. Pruebas de límites y barreras, ejecución repetida en dos directorios nuevos
   con distinto número de procesos, comparación byte a byte e integridad
   posterior. Sin optimizar umbrales ni ensayar cambios del seguidor.
