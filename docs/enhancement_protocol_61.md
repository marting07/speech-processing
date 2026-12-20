# 6.1 | Protocolo previo de sustracción espectral

Base 0d8ed76. Comprobar las huellas de 5.7 y la cadena anterior antes y
después. Solo simulación, sin reconocimiento, ajuste posterior, audio
personal ni reservas. La prueba de escucha de fase 5 es independiente.

1. Regenerar los 240 diseños de 4.7 con semilla 470001+i. Cada uno se
   presenta limpio y con ruido blanco o coloreado a 0, 10 y 20 dB:
   1.680 entradas. Semillas independientes 610001+i para la mezcla y
   620001+i para una calibración de 400 ms, compartidas entre niveles.
   Para colorear aplicar y[n]=x[n]+0,85 y[n-1], con 160 muestras previas.
   Quitar la media y fijar RMS unitario de cada ruido antes de escalarlo.
   La SNR usa los 320 ms completos. Igual RMS nominal de ambos ruidos;
   no usar el ruido exacto de la mezcla para estimar el perfil. Atenuar
   conjuntamente voz, mezcla y calibración por diseño para admitir picos
   de hasta 0,9 en las entradas. Control limpio con calibración nula.
2. Comparar paso directo, sustracción de magnitud y de potencia. Solo
   entregar mezcla y calibración al procesador. STFT propia a 8 kHz,
   Hamming simétrica 240/80 centrada. Fondo por frecuencia = media de
   |N|^q en tramas completas de calibración, q=1 o 2. En la mezcla
   restar una vez el fondo, con piso de ganancia de amplitud 0,10.
   Mantener la fase de la mezcla. Sin suavizado, recorte o ajuste de nivel.
3. Exigir longitud intacta, salida finita, ganancia en [0,10; 1],
   reconstrucción limpia y descomposición aditiva con error absoluto
   máximo <= 1e-8. Aplicar la misma máscara ya estimada a voz y ruido
   por separado solo al evaluar. No volver a estimar a partir de ellos.
4. Indicador primario por mezcla: mejora de SNR en dB contra la onda
   limpia, sin realinear ni reescalar. Objetivo por método y condición
   ruidosa (240 casos): mediana positiva y mejora estricta en al menos
   75 % de los casos. Publicar también negativos, empates y percentil 10.
   Diagnósticos: atenuación del ruido residual en dB, error RMS de la
   componente vocal filtrada en % del RMS limpio, picos > 1, error máximo
   de descomposición y de identidad. Por nivel, ruido y vocal, incluyendo
   los 48 casos por vocal. No asignar SNR infinita al control limpio.
5. Ejecutar dos veces en directorios nuevos, exigir CSV idénticos. Solo
   guardar agregados. No extrapolar a fondos variables, calidad auditiva,
   inteligibilidad ni reconocimiento de palabras.
