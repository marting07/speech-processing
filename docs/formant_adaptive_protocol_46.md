# 4.6: protocolo previo de seguimiento adaptativo

Experimento separado, sin cambiar la aplicación ni 4.5. Reutilizar audio,
preparación 8 kHz, 30/10 ms, Burg 6/8/10/12, candidatos, Consensus, separación
y suavizador de 4.5. La inferencia sólo recibe audio y tasa. No usar marcas,
clases, referencias, límites vocálicos ni estadísticas aprendidas. No buscar
hiperparámetros ni retocar tras evaluar. Sólo síntesis y desarrollo 4.3.1.

- **A**: DP de coste original por ventana centrada de cinco tramas (dos
  vecinas por lado: soporte de 70 ms para la rejilla de 30/10). Cortar en
  extremos o huecos. Conservar sólo el centro de cada ruta y de su suavizado
  dentro de esa misma ventana. No volver a suavizar la serie concatenada.
- **B**: DP en cada tramo completo. Multiplicar la penalización de salto de
  los tres formantes por w = 1 − (TV + D)/2. TV es la mitad de la suma de
  diferencias absolutas de los espectros de potencia normalizados, D es
  |E1−E2|/(E1+E2). Doblar los bins interiores del espectro unilateral
  de 4.5 antes de normalizar. Ambos términos están en [0,1] y pesan igual;
  energía nula implica enlace de peso cero. Suavizar en el mismo tramo.
- **C**: ventana de A con la penalización adaptativa de B. Mismos criterios
  de reinicio, sin interpolación. El contexto limitado se refiere a los
  candidatos y espectros, no a la memoria del preénfasis o remuestreo.
- Publicar DP antes y después del suavizado. Referencia primaria: 4.5
  suavizada; auxiliares DP original, selección local y Fusion 4.2.
  Exigir misma cobertura, reproducir los tres CSV de 4.5 y verificar huellas.
- Repetir 210 señales sintéticas: acierto simultáneo de F1/F2/F3 a ±100 Hz
  sobre todas las tramas (huecos son fallos), MAE en detectadas, por SNR y
  movimiento. Control suplementario: concatenar dos vocales estables de
  250 ms con los desvanecimientos de síntesis, todos los 20 pares dirigidos,
  F0 159 Hz, limpio y 20 dB, semilla 460000+5*i+j (índices desde cero).
  Evaluar sólo tramas completas de un lado u otro, por separado las dos
  más próximas a cada lado y el resto. No son fronteras fonéticas naturales.
- En 50 clips de desarrollo contar saltos >350 Hz en cualquier formante
  entre ternas adyacentes. Repetir las medianas por núcleo y discrepancia
  absoluta por formante de 4.5. Contrastar las dos pérdidas F2/F3 y seis
  controles definidos por 4.5.2 sin usarlos como señal de entrada.
- Sólo considerar candidata una variante suavizada si mejora el acierto
  sintético agregado de 4.5 sin perder en limpio, no aumenta los saltos
  de desarrollo, mantiene los seis controles y mejora al menos un núcleo
  perdido sin empeorar el MAE de F2 ni F3. Criterio exploratorio, no
  validación independiente ni autorización para sustituir 4.5.
