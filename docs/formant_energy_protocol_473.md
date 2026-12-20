# 4.7.3: protocolo previo de energía espectral y desplazamiento

Repetir las 240 configuraciones sintéticas de 4.7 (limpio, 20 y 10 dB),
sin grabaciones ni ajuste. Reproducir las 1.296 filas de 4.7.2 y
verificar huellas antes y después. No cambiar la inferencia de 4.5.
El análisis principal es F2 de /u/ en Burg 12, el orden que aportó
178 de las 190 tramas cubiertas a 10 dB. Controles: demás vocales y F3,
transición y región estable separadas. No seleccionar otro orden.

1. Con la ganancia común de 4.7 recuperar ruido como mezcla menos limpio.
   Antes y después del preénfasis continuo 0,97: tramas de 240 muestras
   cada 80, a 8 kHz, quitar media, Hamming y FFT propia de 240. Energía
   unilateral por Parseval; verificar linealidad compleja y magnitudes
   contra el seguidor. El espectro sin filtro sólo es diagnóstico.
2. Medir SNR local 10 log10(E limpia / E ruido) en ±100 Hz de cada
   centro sintético F1, F2 y F3, y en 0-4 y 2-4 kHz. Informar ganancia
   en dB de señal y ruido por separado y cambio de SNR. No usar la
   energía de mezcla como suma de potencias. El ruido de 10 dB debe
   reducir exactamente 10 dB la SNR de cada banda respecto de 20 dB.
3. Contraste del pico: 10 log10 del máximo de potencia central dividido
   por la media de los dos flancos juntos (100 < distancia ≤ 300 Hz).
   Asimetría: 10 log10 del cociente de potencias medias superior/inferior.
   En F2 y F3 informar limpio y mezcla, sin buscar el pico en la posición
   predicha. Medias de dB por trama; grupos vacíos sin estimación.
4. Reutilizar anclas limpias admitidas, retención a ±100 Hz, pérdidas
   y parejas mutuas de 4.7.2. Incluir pérdidas sin pareja en las medias
   espectrales. Sólo con pareja: cambio de frecuencia firmado y absoluto,
   cambio de ancho y de radio. Correlaciones de Pearson descriptivas:
   SNR local y contraste de mezcla frente a |Δf|, cambio de asimetría
   frente a Δf, SNR frente a ΔB. No estimar con menos de tres pares o
   varianza nula. Separar niveles, regiones y vocales.
5. Emparejar también 20 y 10 dB por configuración y trama, separando
   conserva/conserva, conserva/pierde, pierde/conserva y pierde/pierde.
   Comparar cambios espectrales en todas; cambios geométricos y
   correlaciones entre cambios sólo con pareja en ambos niveles.
   No correlacionar cambios constantes de SNR. Verificar identidades,
   controles sintéticos y dos corridas idénticas. Sólo agregados.
   Ni las tramas solapadas ni los niveles son muestras independientes.
   No inferir causalidad ni rendimiento de un seguidor sin preénfasis.
