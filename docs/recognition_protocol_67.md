# 6.7 | Protocolo previo de reconocimiento con filtros congelados

Base f348f37. Evaluación descriptiva de desarrollo, no prueba final.
No entrenar, cambiar umbrales, seleccionar configuraciones ni reemplazar
métodos según el resultado. Solo resultados agregados.

1. CV7 Single Word español, prefijo histórico de entrenamiento y validación
   de selección v1. Detener la lectura antes de la primera fila de prueba.
   Verificar huellas del prefijo, manifiesto y paquetes de energía v1.
   Exigir 1.600/300 clips y 1.108/224 hablantes, 160/30 por dígito,
   sin cruce por hablante, nombre ni SHA-256 del PCM. Del tar local
   decodificar solo los 300 miembros de validación, verificando cada PCM
   mono de 8 kHz. No volcar audio, identificadores ni predicciones individuales.
2. DTW exacto con 1.600 plantillas, HMM continuo y CNN temporal originales.
   MFCC v2 de 15 componentes en float32; centrar por emisión en float64
   solo para DTW y HMM. Verificar inferencia con tres señales de control.
   Sin ruido añadido exigir 287 aceptados, 13 rechazos múltiples y 258
   aciertos CNN, con la matriz de confusión histórica. No es voz limpia
   de laboratorio. Usar siempre el recorte de energía de este perfil.
3. Perturbar antes de segmentar. Blanco y coloreado, 0/10/20 dB de SNR
   añadida sobre la onda completa, sin recortar ni normalizar la salida.
   Una realización por índice i (desde 0) y tipo, compartida entre niveles.
   Un canal: generador de 6.1, semillas 610001+i y 620001+i para ruido
   y calibración independiente de 400 ms. Paso directo, sustracción de
   magnitud y potencia, Wiener y Kalman. Dos canales: fuente de RMS uno
   630001+i, FIR de 6.3 ajustado a la SNR, auxiliar sincronizado antes
   del FIR. Paso directo, LMS, NLMS y RLS desde cero en cada clip.
   No comparar ambos paneles como si tuvieran la misma información.
4. Recalcular segmentación y MFCC en cada salida; no pasar etiquetas,
   recortes, ruido exacto ni SNR al filtro o al reconocedor. No omitir
   rechazos. Por condición, método y reconocedor: Top-1, macro-F1,
   confusión por palabra con columna de rechazo, fallos de segmentación,
   aciertos recuperados y perdidos frente a su mezcla. Medir por separado
   la mediana de mejora acústica y contar cuándo mejora la onda pero
   se pierde un acierto. Conservar resultados negativos.
5. Resumen por panel y modelo: promedio sobre las seis condiciones con
   igual peso; intervalo descriptivo del 95 % del cambio de Top-1 por
   bootstrap pareado de 2.000 remuestreos de los 224 hablantes (semilla
   670001). Mantener juntas sus palabras y condiciones. No interpretar
   1.800 ensayos como hablantes nuevos ni inferir significación múltiple.
6. Comprobar controles antes y después, generar en destino nuevo, validar
   conteos y reproducir los agregados desde una segunda ejecución. No
   modificar las rutas de escritorio, modelos ni conjuntos anteriores.
