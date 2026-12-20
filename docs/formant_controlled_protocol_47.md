# 4.7: protocolo previo de validación acústica controlada

Sólo señales sintéticas. Verificar la cadena de manifiestos congelados
hasta 4.6.2. No entrenar, elegir parámetros con resultados, modificar la
UI ni usar grabaciones. Aplicar las salidas suavizadas de 4.5, A, E y F
mediante la misma función de inferencia de 4.6.2, sobre la onda completa.
Ni las condiciones ni los límites o frecuencias objetivo entran en ella.

## Diseño factorial

- 720 estímulos de 320 ms a 8 kHz: producto en orden a,e,i,o,u;
  fricación y estallido; longitud relativa 0,90/1/1,10; F0 base 115/205 Hz;
  ancho nominal/amplio (×1/1,6); entrada normal/débil (0/−12 dB respecto
  a la normal); limpio, 20 y 10 dB SNR. 240 configuraciones limpias,
  mismo ruido aleatorio escalado por SNR. Semillas 470001+i para la
  fuente consonántica y 480001+i para el ruido de canal, i índice de
  la configuración sin SNR desde cero. No réplicas independientes.
- 0–80 ms: fricación sintética de ruido diferenciado o cierre y
  estallido corto. 80–160 ms: entrada sonora con desplazamiento de
  polos por medio coseno desde (300,1800,2900) o (300,950,2200) Hz hacia
  la plantilla de la vocal del laboratorio. Dividir las tres frecuencias
  por la longitud relativa; no cambia F0 por ese factor. 160–320 ms:
  centros estables. Fuente armónica de fase continua con pendiente de F0
  de +5 % a −5 %, anchos nominales 70/100/140 Hz, aumento transitorio
  de 25 % al comienzo. Aplicar envolvente de amplitud y desvanecimiento.
  Ajustar ruido gaussiano por energía de la parte sonora del estímulo
  terminado. Evitar recortes. Las consonantes son aproximaciones, no
  etiquetas fonéticas reales.
- Referencia exacta del modelo: ángulos de los polos instantáneos en el
  centro de cada trama (incluida la media muestra), no máximos espectrales
  ni formantes humanos. Conservar la rejilla 30/10 ms y las ternas válidas
  comunes. Evaluar todas las tramas totalmente contenidas en transición
  o vocal estable (6+14 por clip), sin seleccionar por resultado. Separar
  6 tramas sin voz y 4 que cruzan fronteras; sólo informar detecciones en
  ellas. No crear pares adyacentes sobre huecos o fronteras.
- Principal: F1, F2 y F3 simultáneamente a ±100 Hz sobre todas las tramas
  evaluables, incluidas omisiones como fallos. Secundarias: cobertura, MAE
  por formante en detecciones, acierto F2+F3, saltos >350 Hz, ganancias
  y pérdidas pareadas contra 4.5. Informar por región, SNR y cada factor,
  así como las 5 vocales. Los cortes marginales se solapan. No afirmar
  superioridad en voz real ni sustituir métodos por este experimento.
- Validar la síntesis, las máscaras, SNR, paridad, conservación de
  denominadores y repetibilidad. Sin cambios en el protocolo tras medir.
