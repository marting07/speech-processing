# 4.9.8: protocolo previo de resolución en amplitudes bajas

1. Mismas 24 fuentes de /i/ con rampa de entrada desde −12 dB, 20
   realizaciones por fuente y tramas 8–13 de 4.9.7. Mismo ruido aditivo
   sin recalibrar. x(k) = limpia + (k/32) ruido, k=0…8. El extremo es 25 %
   de la amplitud original, no de su potencia. Reutilizar por separado las
   16 configuraciones de exploración y 8 de contraste interno. No entrenar
   ni ajustar LPC-B/C, 4.5 o D. Referencia sólo para diagnóstico.
2. Analizar las señales completas en cada nivel. Reproducir por clave las
   23.040 rutas de 4.9.7 sobre el prefijo k=0,4,8 con su paso original:
   oferta por orden, enlace, frecuencia, ancho y admisión de la raíz.
   Verificar también cobertura conjunta. Sin extender el análisis más allá
   de 25 %. Las etiquetas 4.5/D de 4.9.7 pertenecen a 100 % y no se
   utilizarán para escoger los centros.
3. Repetir seguimiento en k=0…8 (paso 3,125 %) y k pares (6,25 %).
   Ancla limpia admitida a ±100 Hz de F3 sin empate. Seguir vecinos únicos
   recíprocos por frecuencia en el mismo orden entre polos estables, sin
   reconectar una ruta interrumpida. Separar censura, puerta y ambigüedad.
   Comparar al 12,5 % y 25 % con el paso previo: rutas recuperadas, nuevas
   interrupciones, destinos distintos y concordancia del primer cruce
   entre rutas completas. Recuperar un enlace no prueba identidad física.
4. Separar salida de ±100 Hz frente al objetivo, cruce de ancho >600 Hz
   y desplazamiento >100 Hz respecto del ancla. Para los dos primeros,
   distinguir precedencia, mismo paso, sin cruce o censura anterior.
   Comparar retención ininterrumpida y final de 6, 8, 10 y 12 en el
   subconjunto común con las cuatro anclas; no contar interrupción como
   error de frecuencia. Mostrar también cobertura de todos los centros.
5. Medir por nivel pérdidas y recuperaciones respecto al anterior, por
   orden y unión. Intervalo de mayor sensibilidad = mayor pérdida neta
   de cobertura conjunta entre dos pasos consecutivos. Mostrar conteos
   por configuración y ambas particiones. Sin inferir un umbral universal.
6. Pruebas sintéticas de límites, trayectorias y recuentos. Dos ejecuciones
   en destinos nuevos con distinta cantidad de procesos, comparación byte
   a byte, huellas congeladas y verificación de archivos preexistentes.
