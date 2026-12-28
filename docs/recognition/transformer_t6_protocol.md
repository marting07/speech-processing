# T.6 | Protocolo previo: desarrollo CV7, sin selección de ganadores

Base 62d59f2. Usar únicamente el prefijo de desarrollo fijado por 6.7,
sin leer filas de prueba. Verificar manifiesto, procedencia, roles, 160
ejemplos por dígito de train y 30 de validation, 1108 y 224 hablantes
disjuntos. Clip y PCM únicos; no existe clave adicional de sesión o
grabación madre. Decodificar solo la lista permitida y cotejar longitud y
huella de cada PCM. Nada de D2.5, piloto, reservas, modelos ni escritorio.

1. Mono 8 kHz. Aplicar el corte de energía de 6.7 a ambos roles sin
   sustitución. Excluir rechazos de train, contar rechazos de validation
   como errores. Exigir las diez clases en entrenamiento. No usar etiquetas
   en el corte. Extraer ambas vistas juntas mediante T.2 (30/10 ms, 24
   log-Mel o 13 MFCC). Para cada vista, centrar y dividir por desviación
   poblacional por canal sobre tramas válidas de train únicamente; usar
   divisor uno en canales constantes. Sin aumento ni recorte adicional.
2. Encoder T.4 por defecto, diez salidas, tamaños de entrada nativos.
   Adam T.5 sin cambios. Semillas PCG64 17, 29, 47 para inicialización y
   generador independiente con la misma semilla para permutaciones de
   train sin reemplazo por época. Mismos 400 lotes completos de 16 por
   semilla y vista, continuar entre épocas. Rellenar solo hasta el máximo
   del lote y enmascarar. Sin parada anticipada ni elección por validación.
3. Evaluar solo el último paso; registrar pérdida media del primer y último
   grupo de 40 pasos, Top-1 de entrenamiento aceptado, Top-1 y macro-F1 de
   validación sobre 300, matrices 10 x 11 con rechazo final. Comparar por
   semilla aciertos exclusivos y comunes; medias descriptivas sin tratar
   repeticiones como hablantes independientes. Sin meta de precisión.
4. Solo resultados agregados; parámetros y predicciones individuales en
   memoria. Los roles de desarrollo ya fueron usados en investigaciones
   previas. No inferir precisión independiente ni sustituir controles.
