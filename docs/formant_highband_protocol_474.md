# 4.7.4: protocolo previo para intervenir el ruido de 2 a 4 kHz

Sólo las 48 configuraciones de /u/ de 4.7. Sin grabaciones, reservas,
entrenamiento ni ajuste. Verificar huellas antes y después. Conservar
anclas Burg 12, seguimiento multiorden 4.5, preénfasis 0,97, tramas
240/80 y rejilla de 4.7.3. La referencia no entra en la inferencia.

1. Por configuración usar la misma onda limpia, ganancia, fase y ruido.
   Separar la DFT completa del ruido de 20 dB en |f| < 2 kHz y
   2 kHz ≤ |f| ≤ 4 kHz, incluyendo Nyquist. Aplicar factores
   10^((20-nivel)/20) para niveles nominales 20 y 10 en baja, y 20,
   15 y 10 en alta. Son etiquetas de origen, no SNR locales. Mantener
   la señal limpia y no renormalizar, recortar ni aplicar la máscara a
   la voz. Comprobar el espectro complejo de cada versión y usar las
   ondas originales en las diagonales 20/20 y 10/10 tras verificar
   reconstrucción. Reproducir los agregados de /u/ de 4.7.3.
2. Evaluar primero las 672 tramas estables (48 × 14). Separar las 288
   transitorias: F2 puede acercarse al corte. En cada nivel bajo, el
   contraste principal es subir 10 dB la potencia de ruido alta (etiqueta
   20 → 10); mostrar también el punto medio. Comparar los niveles bajos
   con alta fija como control. No mantener fija la potencia total.
3. Principal: cambio firmado de frecuencia de F2 de LPC 12 con vecinos
   mutuos de la misma ancla limpia en ambos extremos. Informar parejas,
   cambio de desplazamiento absoluto, ángulo, radio y ancho. Contar
   configuraciones con media positiva, negativa o cero. Secundarias:
   disponibilidad a ±100 Hz y aciertos finales 4.5 de F2 y F3 sobre
   todas las tramas, pérdidas y recuperaciones pareadas, omisiones como
   fallos. F3 está en la banda manipulada, no es un control negativo.
4. Verificar SNR de la banda alta y de F2 ±100 Hz antes y después del
   filtro; la DFT global no garantiza aislamiento en ventanas cortas.
   Medir cambios absolutos medios y máximos de SNR local y perturbación
   compleja relativa tras preénfasis. Repetir los contrastes de alta
   completos en tramas con cambio absoluto de SNR de F2 ≤0,1 dB después
   del filtro, sin filtrar la muestra principal. Informar denominadores.
5. Probar tonos, límites de banda, paridad, correspondencia y sumas.
   Repetir en directorios nuevos, sólo agregados. No inferir efectos en
   voces reales, ni identidad física de polos, ni que el preénfasis
   cause el efecto. La máscara global es una intervención no causal
   en tiempo y las tramas no son independientes.
