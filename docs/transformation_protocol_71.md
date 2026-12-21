# 7.1 | Protocolo previo de transformación de voz

Base af2b002. Conservar PSOLA 5.7 y la cadena hasta 6.7 sin cambios.
Sin grabaciones, modelos privados, ajuste posterior ni selección por señal.

1. Panel 4.7 original: 240 diseños por nivel (limpio, 20 y 10 dB),
   48 por vocal y nivel. Reutilizar señales, ruido, tiempos y semillas.
   Solo la onda de 8 kHz y tres factores (p,d,f) entran al transformador.
   p controla F0, d duración y f la escala conjunta de los formantes.
2. Siete rutas de 5.7 con f=1. Añadir (1,1,0.9), (1,1,1.1),
   (0.8,1.25,0.9) y (1.25,0.8,1.1). Emparejar siempre con PSOLA de
   igual p,d. Usar sus marcas, calendario y base no sonora sin modificar.
   Releer dentro del grano a desplazamiento f·k, con sinc de radio 12,
   ventana de Hann y corte relativo min(1,1/f). Respetar bordes del grupo.
   No normalizar picos ni limitar la señal. No usar objetivos como entrada.
3. Exigir longitud round(N·d), finitud y marcas idénticas al control en
   todas las rutas. Con f=1 exigir paridad de onda a 1e-8 e identidad
   frente a la entrada para p=d=f=1. Reproducir las 126 filas de 5.7
   sin sobrescribirlas. Comprobar silencio, impulsos, frecuencia de un
   seno, antialias, bordes, argumentos inválidos y ausencia de marcas.
4. F0: aplicar YIN 40/10 ms y el objetivo de 5.7, acierto a ±5 %, con
   abstenciones como fallos. Objetivo por ruta global: 90 % en limpio
   y 75 % con ruido. Contar falsas detecciones previas al inicio, picos
   >1, señales sin marcas y cambio de RMS. No equiparar F0 a naturalidad.
5. F1-F3: mismas ternas de 4.5 en parte estable desde round(1280·d).
   Por señal comparar mediana temporal con f por los centros conocidos
   del generador. Reportar mediana de error absoluto en Hz, desplazamiento
   firmado respecto a PSOLA y desviación absoluta frente a f por la
   estimación de entrada. Medir por formante cuántas veces se acerca más
   al objetivo que PSOLA sin desplazar y cuántas cambia en la dirección
   pedida. Contar ternas ausentes como fallos para proporciones.
6. Hipótesis para f distinto de 1: en cada ruta limpia y formante,
   al menos 75 % de cambios en dirección pedida y más de 50 % de
   mejoras estrictas de error frente al control. Con ruido, describir
   la degradación sin cambiar parámetros. Informar global y por vocal
   sin sumar dos veces los mismos casos. No atribuir todo cambio a
   desplazamiento físico del tracto.
7. Verificar huellas antes y después, ejecutar dos veces en destinos
   nuevos con agregados idénticos localmente y publicar también fallos.
