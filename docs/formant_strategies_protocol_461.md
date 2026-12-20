# 4.6.1: protocolo previo de contexto, continuidad y consenso

Sólo desarrollo 4.3.1 y síntesis. Sin ajustar después de observar resultados,
sin etiquetas, límites de núcleo ni referencias en la inferencia. No tocar
4.5, 4.6, UI, reconocimiento ni reservas. Misma preparación, Burg, ternas,
coste local Consensus, DP, saltos y suavizado que 4.5 salvo lo indicado.
Huecos separan tramos; ninguna estrategia interpola. Fuera de línea.

- D, contexto dinámico: en cada tramo continuo, cortar donde el peso acústico
  de B (4.6) sea ≤0,5, es decir TV + cambio relativo de energía ≥1. Usar DP
  original y Kalman con retroceso dentro de cada bloque estable completo.
  Así se limita contexto en las dos direcciones sin ventanas contradictorias.
- E, continuidad selectiva: calcular TV y cambio relativo de energía por
  separado dentro de los tres rangos suaves originales de Consensus
  (150–1050, 500–2800, 1700–3500 Hz, inclusive). Un peso por enlace y
  posición según la fórmula de B; conservar todas las ternas. Sólo estos
  pesos cambian en la DP global. No partir el espectro en bandas excluyentes.
- F, consenso de trayectorias: comparar las ternas observadas por A y por
  DP global 4.5. Para cada fuente sumar su coste acústico Consensus a lo
  largo de la trama y una vecina por lado, sin pasar huecos. Elegir la
  terna completa de la fuente de menor suma, empate a favor de la global.
  Sin sumar penalizaciones de continuidad al voto ni promediar polos.
  Usar el suavizado de 4.5 sobre la secuencia elegida.
- Reproducir los seis CSV de 4.6, medir los tres métodos con y sin suavizado
  con idéntica cobertura. Repetir 210 señales (10.080 tramas), 40 cambios de
  vocal y 50 grabaciones de desarrollo. Comparación directa con 4.5 y A:
  aciertos conjuntos a ±100 Hz, MAE por formante, saltos >350 Hz, pérdidas
  recuperadas y controles conservados. Registrar cortes, pesos por formante
  y elecciones locales en desacuerdos. Agregados sin identificadores.
- Mismo criterio de 4.6 para las salidas suavizadas: superar 4.5 en aciertos
  sintéticos agregados sin perder en limpio, no aumentar saltos en desarrollo,
  conservar 6/6 controles y recuperar al menos una pérdida sin aumentar MAE de
  F2 ni F3 (Hz a tres decimales). Objetivo adicional: recuperar ambas como A.
  La prueba de cambios de vocal es secundaria. No sustituir automáticamente
  4.5 ni considerar el panel reutilizado validación independiente.
