# 4.10.1: protocolo de descomposición de F3

Análisis descriptivo posterior a [4.10](formant_estimators_410.md). Se conocen
los saldos generales. No hay selección de parámetros, reajuste ni nuevos datos.
Sólo leer las tablas sintéticas congeladas y los metadatos del diseño. Mantener
Burg, LPC-E, LPC-H, los selectores 4.5 y D y el seguimiento sin cambios.

1. Emparejar por configuración, realización, semilla, entrada, paso de ruido,
   trama y selector. Comparar E y H por separado contra Burg, sin promediar
   condiciones. Incluir controles limpios, los cuatro pasos bajos y ruido
   completo, respetando las entradas disponibles. Conservar el umbral ±100 Hz
   y los huecos como fallos. Verificar panel, huellas, ganancias y pérdidas
   originales por configuración, partición y agregado.
2. Registrar cuatro indicadores binarios de F3: A disponible en alguna terna,
   L elección local, P programación dinámica, S salida suavizada. Para cada
   banco contar recuperaciones 0→1 y pérdidas 1→0 de cada transición. Medir
   el saldo entre bancos en cada punto y sus cambios A, L−A, P−L y S−P.
   La suma debe reproducir el saldo final. No son efectos causales aislados.
3. Cruzar ganancias y pérdidas finales con el resultado DP de ambos bancos:
   ventaja conservada, ambos fallaban, ambos acertaban o inversión. Separar
   aciertos finales sin F3 disponible y cruces opuestos de F2 y F3 en la misma
   trama. Informar la terna simultánea sin deducirla de los saldos marginales.
4. Comparar exploración y contraste interno por separado, desglosar por inicio,
   longitud relativa, configuración y trama 8–13. Foco en contraste de E,
   entrada débil, 1/32 y 32/32; comprobar D y H, otros niveles y entrada 0 dB.
   No tratar tramas o réplicas como independientes. Comprobar dos ejecuciones
   idénticas y verificar que se preserva el archivo de 4.10 y anteriores.
