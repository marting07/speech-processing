# 4.8.1: protocolo previo de comparación D frente a 4.5

Usar sólo los 720 estímulos de desarrollo de 4.8 y las 14.400 tramas
evaluables. No ajustar parámetros, cambiar algoritmos ni utilizar datos
reales. Verificar la cadena de huellas antes y después. Reproducir las
1.444 filas de 4.8, incluidas las otras variantes como controles. Ejecutar
dos veces en carpetas nuevas y comprobar igualdad.

1. Reconstruir con las funciones originales los índices locales y de DP
   de 4.5 y D en el mismo banco, y sus salidas suavizadas. No usar las
   frecuencias de referencia, condición, SNR ni fronteras al inferir.
   Puntuar después con las máscaras de 4.7 y margen inclusivo ±100 Hz.
2. Clasificar las salidas en ganancia, pérdida, doble acierto, doble
   fallo con detección y omisión común. Verificar 138 ganancias y 137
   pérdidas. En cada cambio conjunto registrar la combinación exacta de
   formantes fallidos del lado incorrecto, sus errores y los índices,
   órdenes y frecuencias antes y después del suavizado. Desglosar por
   vocal, SNR y región; prestar atención a /i/ y /u/.
3. Separar los cambios finales según el resultado conjunto de DP previo:
   mismo cambio, inverso, ambos aciertan o ambos fallan. Informar cuándo
   no cambió la terna DP de esa trama y cuándo cambió el mínimo local.
   La comparación de estados no aísla una causa: el suavizado puede
   propagar decisiones de otras tramas.
4. Para cada rol cruzar aciertos de 4.5 y D con los cambios de error
   absoluto en Hz (D menos 4.5, tolerancia 1e−8 sólo para igualdad de
   errores). Separar mejoras que no alcanzan 100 Hz, deterioros en
   fallos persistentes y cambios dentro de tolerancia. Descomponer el
   cambio de MAE por estado con el denominador común de detecciones.
5. Contar ganancias de F2 con pérdida de F3 y viceversa, separadas de
   ganancias de un rol sin acierto conjunto porque otro continúa fuera.
   Medir viabilidad simultánea de F2 y F3 en una misma terna en esos
   conflictos. Contar configuraciones afectadas; no asumir independencia
   ni extrapolar a hablantes. Guardar sólo trazas sintéticas y agregados.
