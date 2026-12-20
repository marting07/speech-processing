# 4.8.5: protocolo previo del suavizado asimétrico de F2

Sólo desarrollo sintético. Verificar huellas hasta 4.8.4 antes y después,
reproducir sus tres CSV completos por SHA-256. Dos ejecuciones en rutas
nuevas. Sin ajuste, entrenamiento, voz real ni cambios en 4.5, D o la UI.

1. Mantener DP y mediciones distintas para cada ruta congelada. Aplicar
   la misma máscara, anchos, Q, R, inicialización y guarda conjunta.
   Un hueco o un salto >350 Hz de F1 o F2 corta en ambos sentidos.
   Si salta únicamente F3, conservar el estado filtrado y la covarianza
   de F2 hacia delante pero impedir que la corrección hacia atrás de F2
   cruce el borde. F1 y F3 mantienen sus cortes compartidos. No cambiar
   el umbral ni limitar el número de saltos exclusivos consecutivos.
2. Verificar contra el suavizador congelado en prefijos: para cada tramo
   compartido [a,b) usar en F2 datos desde el último reinicio hacia
   delante hasta b, reteniendo sólo [a,b). Comprobar antes de la guarda
   a 1e−8 Hz y después de ella, incluyendo máscara y ternas sustituidas.
   Comparar con shared sin historia adicional y spare_f2 bidireccional
   en la misma ruta. Sin pasado adicional debe coincidir con shared;
   sin futuro adicional, con spare_f2.
3. Inferir sobre la señal completa antes de usar referencias y factores.
   720 ondas, 240 configuraciones a limpio, 20 y 10 dB. Puntuar por onda
   6 tramas de transición y 14 estables. Acierto conjunto y por rol
   a ±100 Hz, omisiones como fallos, MAE en detecciones. Contar saltos
   >350 Hz entre pares válidos de la misma región y guardas. Desglosar
   por vocal, SNR y región. Separar los cuatro contextos de 4.8.4 sin
   seleccionar sólo tramas que cambian. Foco en transición /i/ 10 dB.
4. Criterios de 4.8.3 para recomendar réplica, no adopción: respecto
   a shared de cada ruta exigir saldo conjunto positivo sin aumentar
   saltos conjuntos o individuales, guardas ni MAE de cada rol, y sin
   pérdidas netas en ningún marginal por vocal o SNR. Sin redondear.
   Comparación secundaria apareada contra spare_f2. Contar configuraciones
   mejores, iguales y peores sumando niveles. No tratar ventanas como
   muestras independientes ni interpretar como reconocimiento de palabras.
