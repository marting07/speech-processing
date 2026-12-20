# 5.4.2 | Protocolo previo de protección de picos

Experimento de desarrollo, sin promoción automática. No cambiar 5.4 ni
5.4.1. Verificar huellas en cadena antes y después, reproducir las filas
de 5.4 (18 sintéticas, 6 opcionales de voz real) y los agregados de picos
y transiciones de 5.4.1. Comparación exacta de conteos y tolerancia
absoluta de 1e-10 para métricas continuas. Repetir en otro destino.

- Mismas 720 señales de 4.7, agrupadas en limpio, 20 y 10 dB; opcionalmente
  las 100 grabaciones autorizadas y selladas de desarrollo de 4.6.2. Nunca
  usar reservas, anotaciones, micrófono ni entrenamiento. Sólo agregados.
- Aplicar las dos variantes a la misma salida flotante de 5.4 antes de la
  ganancia de escucha. Techo 1 en valor absoluto de muestra, no entre
  muestras. Global: factor uniforme mínimo necesario. Local: por cada
  exceso, atenuación necesaria con flancos de medio coseno en ganancia
  lineal, anticipación de 5 ms y recuperación de 20 ms a 8 kHz; combinar
  por mínimo de ganancias y truncar los soportes en los bordes. Sin
  recorte, normalización posterior ni ajuste de constantes según resultados.
- Control obligatorio por clip: misma longitud y muestras finitas, sin
  amplificar, cambiar polaridad, introducir excesos ni afectar clips que
  ya cumplían el techo. Informar clips, muestras y rachas por encima de
  escala, muestras modificadas y pérdida de RMS global por clip.
- Separar el panel completo de los clips con excesos en la referencia
  (se esperan 8, con 34 muestras y 13 rachas). Comparación pareada con
  5.4: error medio absoluto de nivel por clip en bloques activos de 10 ms,
  mediana, peor incremento y recuento de mejoras y deterioros.
- Reutilizar el criterio YIN de 5.4: acierto a ±5 % de la curva sintética
  o de YIN de entrada en voz real, misma máscara y denominadores. Contar
  pérdidas y ganancias por ventana sin compensarlas y máximo desplazamiento
  en cents cuando ambas salidas tienen F0. No confundir con precisión
  fonética ni inteligibilidad.
- Las nueve parejas dirigidas S/U/V de 5.4.1 permanecen fijas. Informar
  salto entre muestras (P95), mediana y P95 del error en el cambio de RMS
  frente al original (sólo parejas activas), además del máximo cambio
  absoluto del propio salto de nivel respecto a 5.4. Contar también
  fronteras que empeoran. Evitar que las parejas estables oculten U→V o V→U.
- Criterio conservador de continuidad: ninguna pérdida de acierto de F0,
  ningún cambio en detección de F0 y ningún cambio del salto de nivel
  en fronteras activas superior a 1e-8 dB. Separar este criterio de la
  protección obligatoria. Es una prueba de conservación numérica, no un
  umbral perceptual. Cuantificar el coste de conservar el nivel medio
  incluso si no se alcanza esta condición. No elegir parámetros nuevos.
