# 4.9.3: protocolo previo de incertidumbre temporal de F3

1. Repetir las 480 mezclas débiles de /i/ sintética de 4.9.1 (entrada
   −12 dB, ruido pareado sin recalibrar, seis centros 8–13). Mantener
   4.5, D, LPC-B/C, Burg, frecuencias DP, cortes y Kalman congelados.
   Dirección de interés: Burg dona sólo anchos F3 a B o C. Nada se entrena.
2. Recalcular cada centro por separado con todo el intervalo del receptor.
   En la intersección con el intervalo de Burg que contiene ese centro,
   aislar cuatro subconjuntos disjuntos: inicialización de posición del
   receptor (P0), actualizaciones anteriores sin la primera trama, medición
   central sólo si no inicializa y actualizaciones posteriores. Nunca tomar
   el comienzo de la intersección como reinicio. Conservar las regiones
   vacías como identidad. No cruzar huecos, no reemplazar frecuencias.
3. Repetir además centro (incluye reinicios), vecinos e intervalo compartido
   de 4.9.2. No sumar efectos de intervenciones separadas. Verificar las
   tablas de 4.9.1, la dirección estudiada en 4.9.2 para 00, identidad sin
   cambio efectivo de R, invariancia del filtro ante futuro y de F1/F2
   antes de la protección conjunta. Registrar activaciones de la protección.
4. Puntuar después de inferir, a ±100 Hz inclusive. Partición exhaustiva
   de las detecciones comunes: grupo 00 sin candidato correcto en ningún
   banco, demás fallos DP del receptor, y aciertos DP del receptor (control
   de seguridad). No seleccionar por el resultado suavizado. Comparar cada
   intervención con el receptor original en filtro, suavizado y salida:
   ganancias y pérdidas pareadas, saldo, MAE y cambio de error. Informar
   cuántos centros cambiaron realmente R y cuántos aciertos DP sobreviven.
   Desglosar por configuración y réplica. Para el saldo sobre 2.880 centros
   conservar sin intervención los casos sin detección común; los huecos
   del receptor no aciertan y no se les asigna un error en Hz.
5. No considerar una mejora del grupo 00 evidencia suficiente de beneficio
   global si aparecen pérdidas en aciertos DP. Repetir con dos cantidades
   de procesos, comparar archivos byte a byte y verificar huellas originales.
   Las rutas y ventanas se solapan; no son ensayos independientes. No se
   propone activar reglas basadas en referencias verdaderas en producción.
