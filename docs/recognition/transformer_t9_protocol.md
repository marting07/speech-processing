# T.9 | Protocolo previo de robustez

Solo desarrollo CV7 del lector T.6 y cortes de energía originales. Sin
D2.5, prueba, ajustes ni promoción. Nada de audio, pesos, identificadores
o resultados individuales publicados. Verificar antes de informar:

1. 1489/1600 aceptados de train y 287/300 de validación. Repetir T.7
   en memoria sin aumentar datos: Transformer log-Mel y MFCC, CNN temporal
   y CNN 2D log-Mel, HMM discreto y continuo MFCC con normalización train.
   Añadir HMM continuo CMN T.7.2 por separado. Semillas 17,29,47 salvo
   continuos deterministas. Exigir las 17 matrices originales. Un ajuste
   por modelo y semilla, fijo en todas las condiciones.
2. Panel 6.7 sin filtros: ruido blanco y coloreado, semilla 610001+i
   por índice de validación. Una realización por tipo y clip para 0,10,20
   dB de SNR añadida sobre la onda completa, sin limitar amplitud.
   Calcular las dos rutas sobre las mismas muestras: conservar límites
   originales y sumar el tramo correspondiente del ruido después del
   corte (fixed), o sumar antes del detector y volver a cortar (redetect).
   SNR dentro del corte no necesariamente igual al nominal. Mantener los
   rechazos de origen en fixed; redetect puede recuperar o perder clips.
3. Reportar por ejecución y condición Top-1 y macro-F1 sobre 300, matrices
   por palabra con rechazo, cambios de aceptación y aciertos ganados y
   perdidos frente al original y entre rutas. Calcular por hablante la
   diferencia pareada de precisión respecto al original; publicar media,
   desviación poblacional, conteos de mejora/empate/empeoramiento y tamaño
   de grupos, sin desgloses individuales. La media por hablante da igual
   peso a cada persona aunque tenga distinto número de palabras.
4. Resumen principal: media simple de las seis condiciones por ruta y
   semilla, luego entre semillas de cada modelo. Detallar SNR y tipo.
   No interpretar repeticiones como sujetos independientes. No optimizar
   niveles ni atribuir toda diferencia entre rutas a rechazos.
