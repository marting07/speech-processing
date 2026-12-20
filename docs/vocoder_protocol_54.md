# 5.4 | Protocolo previo del vocoder LPC

**Hipótesis:** la excitación generada sólo a partir de parámetros puede
seguir la F0 estimada sin transmitir el residual. La corrección adaptativa
debe reducir el error de nivel frente a la misma síntesis sin corrección.
No es una prueba de inteligibilidad ni de compresión óptima.

- Verificar los controles de 5.2 y 5.3. Usar las 720 señales de 4.7 en
  orden original (240 por nivel, cinco vocales), más el panel opcional
  sellado de 100 grabaciones de desarrollo de 4.6.2. Sin entrenamiento,
  anotaciones nuevas, recortes de síntesis, selección de casos ni reservas.
- Codificar el clip entero a 8 kHz, LPC 12 de 5.2, 30/10 ms y preénfasis
  0,97. F0: seguimiento Kalman de 3.1 sobre 40 ms, salto 10 ms, 80 a
  500 Hz. Silencio si RMS <= máximo de 1e-6 y pico RMS de bloque por
  10^(-50/20). Trama activa sin tono válido: sorda. No usar palabra,
  condición, frontera, F0 de referencia ni mediciones de salida al codificar.
- Transmitir sólo longitud y 14 dobles por salto (12 reflexiones, Hz o
  cero, RMS). Decodificar desde bytes, con Rosenberg y ruido de semilla
  540001 reiniciada por clip. Fase continua, fundido de potencia entre
  fuentes, envolvente interpolada. Corregir nivel a partir del RMS enviado
  y del sintetizado por salto. No recortar para las métricas.
- Obligatorio por señal: referencia 5.2 (pico y salto añadido <= 1e-8,
  SER >= 140 dB o silencio exacto); longitud, formato y muestras finitas,
  reflexiones estables, determinismo al decodificar dos veces, silencio
  exacto para entrada nula. Exigir paridad de los conteos históricos del
  residual con 5.3. Fallar sin sobrescribir experimentos previos.
- Medir error absoluto RMS en dB por bloque de 10 ms, suelo 1e-8,
  sólo donde el RMS codificado es positivo. Resumir la media por señal
  y su mediana por panel. Criterio de nivel: disminuir esa mediana frente
  a la salida sin corrección en cada panel. Reportar también los clips
  con picos > 1 antes de atenuación de escucha.
- Diagnóstico sintético de sonoridad: por bloque de 10 ms, los primeros
  80 ms no son periódicos (incluyen cierres); el resto es sonoro por
  diseño. Contar activaciones antes del inicio, cobertura y aciertos de
  F0 codificada a ±5 % en bloques sonoros, sin omitir abstenciones.
- Evaluar F0 de salida mediante YIN de 40/10 ms como en 5.3, ventanas
  completas desde 80 ms, tolerancia 5 % sobre todas las elegibles. En
  desarrollo usar el mismo enmascaramiento de energía de 5.3 y comparar
  con YIN de la entrada sólo cuando éste detecta F0; no existe verdad
  anotada. Contrastar con los agregados de 5.3 sin regenerar su síntesis
  guiada por referencia. No tomar ventanas solapadas como independientes.
- Publicar sólo agregados. Pruebas de escucha simuladas, sin capturar
  audio ni transmitir paquetes fuera de memoria.
