# 6.2 | Protocolo previo: Wiener espectral local

Base d72e522. Sin ajustes posteriores ni datos reales. Verificar antes y
después los archivos de 6.1 y su cadena de controles.

1. Reutilizar el panel 6.1 sin cambios: 240 diseños, 48 por vocal, limpio
   y ruido blanco o coloreado a 0, 10 y 20 dB. Mismas semillas de voz
   (470001+i), mezcla (610001+i) y calibración independiente (620001+i).
   Mismo nivel de ruido en calibración y mezcla. No usar la señal limpia,
   el ruido añadido ni el nivel nominal para estimar la ganancia.
2. STFT propia de 6.1, Hamming simétrica de 240 muestras, salto de 80,
   8 kHz. Potencia de ruido B por frecuencia: media de las potencias de
   las tramas completas de calibración. Potencia de mezcla P: media local
   de tres potencias consecutivas con pesos (1,2,1)/4 y réplica de bordes.
   Estimar S=max(P−B,0), aplicar G=max(0,10; S/(S+B)) a la STFT compleja
   sin suavizar de la mezcla. Si B=0 usar G=1. Sin recorte ni reescalado.
   Algoritmo fuera de línea, no causal.
3. Repetir paso directo y ambas sustracciones. Comprobar los 126 agregados
   previos: mismos conteos y objetivos; tolerancia numérica de 1e-8 en
   las métricas. Exigir longitud intacta, valores finitos, máscara en
   [0,10; 1], identidad limpia y descomposición aditiva con error máximo
   de 1e-8. Aplicar la misma máscara a voz y ruido solo al puntuar.
4. Objetivo primario frente al paso directo, como en 6.1: para cada una de
   las seis condiciones ruidosas, mediana de mejora de SNR positiva y
   mejora estricta en al menos 75 % de las 240 mezclas. No condicionar la
   publicación al resultado. Informar también percentil 10, empates,
   regresiones, picos > 1, error RMS de voz (%) y atenuación de ruido (dB).
5. Comparación pareada descriptiva frente a cada sustracción: por señal
   restar a la mejora de Wiener la de la referencia. Publicar mediana de
   las diferencias, victorias, empates y pérdidas, así como mediana de
   la diferencia del error vocal en puntos porcentuales. Desglosar por
   vocal y en conjunto. No asignar SNR al control limpio ni interpretar
   mejoras como calidad perceptiva, inteligibilidad o reconocimiento.
6. Dos ejecuciones en carpetas nuevas. Comparar byte a byte los CSV.
   No guardar ondas, identificadores ni resultados individuales.
