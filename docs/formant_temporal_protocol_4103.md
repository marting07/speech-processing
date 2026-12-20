# 4.10.3: protocolo de sustitución temporal de anchos de F3

Diagnóstico sobre el panel sintético ya observado de [4.10.2](formant_kalman_4102.md).
No ajustar, entrenar ni promover variantes. No modificar la aplicación, los
bancos, 4.5, D, la programación dinámica, los cortes, Q, la ley de R ni
la protección conjunta. Ejecutar en directorios nuevos y verificar huellas.

1. Regenerar las 2.928 señales. Comprobar las 70.272 filas de 4.10.2
   (incluidos los huecos). Sólo si ambos bancos detectan la trama, usar
   el tramo común que la contiene. No interpolar ni unir tramos. Conservar
   ambos receptores; fijar todas las frecuencias y los anchos de F1 y F2.
2. En cada centro 8–13, definir pasado como todo el prefijo anterior del
   tramo común, presente como la medición central y futuro como el sufijo
   posterior, sin recortar en los límites de evaluación. Para las ocho
   máscaras m=0…7, cada bit activo toma el ancho de LPC-E en vez de Burg:
   pasado 1, centro 2, futuro 4. La orientación B→E es la misma en ambos
   receptores. Incluir la inicialización del tramo. Bloques vacíos son
   identidades. No usar frecuencias verdaderas para construir las variantes.
3. Registrar la directa, inversa antes de la protección y salida protegida.
   Verificar igualdad exacta de los extremos con las salidas comunes de
   4.10.2, invariancia de la directa al futuro y de cualquier paso a bloques
   vacíos. La referencia sólo puntúa. Acierto a ±100 Hz inclusive, MAE y
   error firmado estimación menos referencia. Los huecos no tienen MAE.
4. Para cada receptor y paso, descomponer la diferencia 7−0 promediando los
   incrementos marginales de cada bloque en las seis permutaciones (Shapley).
   Informar también sustituciones aisladas y ganancias y pérdidas de 7 vs 0.
   La media de los dos receptores en aciertos protegidos debe recuperar el
   componente de anchos de 4.10.2 en todos sus grupos, sin atribuirle el
   efecto del recorte. El cambio inverso se calcula respecto a la directa.
5. Separar contraste y exploración, selectores, entradas, niveles, inicio y
   región. Focos conocidos: contraste débil, explosión al 3,125 % tramas
   8–10 y fricación al 100 % tramas 8–13. No seleccionar por desenlace como
   estimación principal. Contrastar ambos receptores, niveles restantes y
   controles limpios. No inferir independencia entre tramas o generalización
   a voz real. Repetir con otro número de procesos y cotejar las tablas.
