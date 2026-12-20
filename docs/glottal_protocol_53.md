# 5.3 | Protocolo previo a la evaluación

**Pregunta:** ¿qué cambia en la periodicidad y la energía de salida al
sustituir únicamente el residual de 5.2? No se entrena, no se ajusta F0
a resultados ni se intenta seleccionar al ganador por parecido muestra
a muestra. El residual conserva fase y ruido que las fuentes no conocen.

- Verificar [huellas de los controles](glottal_controls_53.sha256) y los
  controles anteriores de 4.12. Analizar una vez por señal a 8 kHz con el
  LPC 12 de 5.2 (30/10 ms, preénfasis 0,97). Decodificar el residual
  completo y tres sustituciones con las mismas reflexiones y estados
  iniciales. No recortar amplitud ni normalizar salidas para las métricas.
- Fuentes: impulsos de fase fraccionaria, diferencia de flujo de Rosenberg
  (40 % apertura, 20 % cierre), y la segunda con 20 % de energía de ruido
  gaussiano ortogonal antes de modular. Semillas 530001 + índice desde
  cero de condición seca, compartida entre niveles, y 540001 + índice de
  desarrollo. Envolvente RMS por salto interpolada y energía total de
  sustitución igual a la del residual reemplazado. Sin reinicio por trama.
- Replicar las 720 señales de 4.7 sin cambiar semillas. Mantener el
  residual del ataque de 80 ms y sustituir los 240 ms restantes siguiendo
  la pendiente conocida de 105 a 95 % de F0 nominal (115 o 205 Hz).
  No es una estimación ciega. Tres niveles emparejados por condición.
- Opcional: panel sellado de 100 grabaciones de desarrollo de 4.6.2,
  mismas comprobaciones de 5.2. Sustituir el segundo completo con F0
  impuesta de 150 Hz, sin buscar la F0 del hablante. Es una prueba
  de estrés que también sonoriza consonantes. No usar marcas ni reservas.
- Criterios obligatorios por señal: longitud y muestras finitas, |k| < 1,
  paridad de reconstrucción de 5.2 (pico y salto añadido <= 1e-8,
  SER >= 140 dB o silencio exacto); prefijo idéntico, error relativo de
  energía de excitación <= 1e-10 (silencio exacto) y salida no nula para
  región activa. Probar fase fraccionaria, forma de onda, mezcla, semillas,
  silencio y aislamiento del filtro por separado.
- Diagnósticos sin umbral de promoción: YIN de fase 3 sobre **salidas**,
  ventanas completas de 40 ms cada 10 ms dentro de la región sustituida,
  80 a 500 Hz. En desarrollo excluir ventanas con energía media de entrada
  menor de 1e-4 del máximo o nula. Contar estimaciones finitas y aciertos
  dentro del 5 % sobre **todas** las ventanas elegibles, incluidas las
  no detectadas. En desarrollo el residual no tiene objetivo de F0.
  Medir también mediana del cambio RMS en dB frente al original, pico
  máximo y señales que rebasan escala unitaria, por fuente y panel.
  Las ventanas se solapan; no son observaciones independientes.
- Publicar sólo agregados. No evaluar inteligibilidad, naturalidad ni
  identificación glotal física con estas métricas. Validación de interfaz
  sin micrófono ni reproducción física.
