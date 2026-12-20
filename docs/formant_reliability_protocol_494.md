# 4.9.4: protocolo previo de fiabilidad de la medición de F3

1. Mismo panel sintético de /i/ con rampa de entrada desde −12 dB de 4.9.3.
   24 configuraciones × 20 realizaciones × centros 8–13. Rutas 4.5 y D con
   LPC-B/C congeladas. Sin entrenar, ajustar Kalman ni ejecutar una nueva
   intervención. Separar por configuración: longitudes relativas 0,9 y 1,1
   para exploración (16); 1,0 para contraste interno (8). No mezclar semillas,
   rutas ni tramas de una configuración entre particiones. El panel ya fue
   examinado en otros estudios: no es validación independiente.
2. Sobre toda detección del receptor, sin exigir Burg, riesgo alto indica
   posible error de DP. Usar el intervalo completo sin cruzar huecos ni
   cortes (salto mayor de 350 Hz en cualquier formante). Sólo datos estimados:
   - Innovación: |medición − predicción| / raíz(S), S varianza de innovación
     antes de actualizar. No definida en el inicio del intervalo.
   - Discrepancia temporal offline en Hz: valor absoluto de la diferencia
     respecto de la media de las mediciones DP inmediatamente vecinas
     disponibles dentro del intervalo, sin incluir el centro. Si hay una,
     usarla; si no hay ninguna, dejar ausente.
   - Falta de consenso: 3 menos el soporte del polo DP en los otros órdenes
     de su banco (6, 8, 10, 12). Un voto triangular máximo por orden,
     radio de 150 Hz como en Consensus. No es evidencia independiente de DP.
3. Comparación principal sobre las mismas actualizaciones, con los tres
   indicadores presentes. Separar reinicios con vecino y tramas aisladas
   (sólo consenso). No imputar. Informar cobertura, huecos y clases.
   Referencia sólo para puntuar: error si |DP − referencia| > 100 Hz.
   AUROC por pares (empate = 0,5), precisión media por bloques de empates
   frente a la prevalencia de error, y AUROC por configuración. No invertir
   signos a posteriori. Sin ambas clases, no informar discriminación.
4. Alerta descriptiva si riesgo ≥ percentil 75 empírico (rango techo de
   0,75 n) de exploración por ruta, estrato e indicador. Mismo umbral en
   contraste sin reajustar, empates completos. Informar cobertura, errores
   señalados y falsas alarmas entre aciertos DP. No elegir umbral por acierto.
5. Análisis secundario pareado sólo donde existen ambas detecciones en
   4.9.3: entre las alertas, contar ganancias y pérdidas ya observadas al
   intercambiar el ancho central, incluyendo P0 si es reinicio. Comparar
   con todos los cambios del mismo estrato. No sumar indicadores, no
   presentar esa selección local como trayectoria o mejora de producción.
6. Verificar las 11.520 filas de 4.9.1 y las 11.256 comunes de 4.9.3,
   huellas congeladas, salida exclusiva y reproducibilidad byte a byte.
   No contar rutas, tramas solapadas ni réplicas como hablantes distintos.
