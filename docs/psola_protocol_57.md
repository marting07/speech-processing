# 5.7 | Protocolo previo de TD-PSOLA

Base cf80720. Verificar antes y después la cadena de 5.6 y sus archivos.
Solo las 720 señales de 4.7: semillas 470001+i y 480001+i, 240 condiciones
por nivel (limpio, 20 y 10 dB), 48 por vocal y nivel. Sin datos reales,
reentrenamiento, ajuste por resultados ni selección del mejor caso.

1. Entregar al algoritmo solo onda mono de 8 kHz y factores de F0 y duración
   (p,d). Medir (1,1), (0.8,1), (1.25,1), (1,0.8), (1,1.25),
   (0.8,1.25), (1.25,0.8). Sin normalizar las salidas. F0 de 3.1 Kalman,
   40/10 ms. Marcas en extremos de igual polaridad, ventanas de Hann
   sincronizadas, suma normalizada; en zonas no sonoras usar solapamiento
   regular sin cambiar la frecuencia de muestreo.
2. Exigir longitud round(N*d), cobertura completa, valores finitos, marcas
   crecientes y en rango, pico no superior al de entrada más 1e-10.
   Identidad con solapamiento real: error absoluto máximo <= 1e-8 con
   respecto a entrada y LPC 5.2 con residual. Probar además silencio,
   impulso, tono, material sordo, fronteras y longitudes no divisibles.
3. Hipótesis: cambiar el espaciado entre marcas controla F0 aunque cambie
   d. Usar YIN 40/10 ms de 5.5 desde round(640*d); para cada centro t en
   segundos desde ahí evaluar p*F0_nominal*(1.05-0.1*t/(0.24*d)).
   Acierto a ±5 %, abstenciones cuentan como fallo. Objetivo por ruta:
   >= 90 % en limpio y >= 75 % en cada nivel con ruido, global por nivel.
   Medir también falsas detecciones YIN antes de round(640*d), solo en
   ventanas completas. No inferir independencia de tramas solapadas.
4. Diagnósticos por nivel y ruta, globales y por vocal: conteos de F0,
   casos sin marcas y picos > 1, máximo salto absoluto entre muestras
   adyacentes y mediana por señal de ese máximo. Comparar F1-F3 de 4.5
   sin modificar: en región estable desde round(1280*d), calcular por
   señal la mediana temporal de las ternas suavizadas completas, luego
   la mediana del desplazamiento absoluto frente a la entrada por formante.
   Informar pares disponibles. No confundir cambio del estimador con
   desplazamiento del tracto, ni estas métricas con calidad perceptiva.
5. Guardar solo agregados. Dos directorios nuevos, CSV idénticos byte a
   byte. Ningún cambio en CEP1, Griffin-Lim ni en las rutas predeterminadas.
