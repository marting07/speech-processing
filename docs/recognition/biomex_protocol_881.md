# 8.8.1 | Protocolo previo: BIOMEX-DB, habla pautada

1. Solo voz BIOMEX-DB v1 (DOI 10.17632/s7chktmb6x.1), con autorización
   verificada y atribución. Sin EEG ni vídeo. Separar de 8.8 natural y de
   las palabras aisladas unidas. No usar la reserva natural ni la de CV7.
2. Fijar antes de evaluar el registro privado y su SHA-256. Solo adultos
   verificados; ambas series del mismo participante en la misma partición.
   Para el panel principal exigir diez G04 y diez G10 por participante
   de desarrollo. Apartar participantes completos para prueba futura, sin
   archivos ni etiquetas de prueba en el evaluador. No usar la división
   histórica por longitud para separar personas. Verificar fuentes,
   sesiones, PCM, etiquetas, procedencia e independencia antes de medir.
3. Mantener cada WAV original mono PCM16 de 16 kHz (70 ms a 30 s). Filtrar
   con sinc enventanada de 161 coeficientes, Blackman, corte 3,8 kHz y
   decimar a 8 kHz sin desplazar el origen. No recortar, normalizar,
   concatenar ni partir. No reiniciar preénfasis, ventanas o Viterbi.
4. Reproducir en memoria ambas familias de 8.8 con las 480 tomas fijadas
   de entrenamiento CV7 y verificar su huella. Solo control libre y C
   digital libre de 8.5. Ningún dato de BIOMEX ajusta parámetros. No
   entregar LAB, grupo, duración objetivo, cadencia, identidad ni texto al
   decodificador. Etiquetas temporales solo para comprobar el registro.
5. Por separado en G04 y G10, comparar C con control por HMM: WER principal,
   CER, S/D/I, aciertos de secuencia y longitud, cambios pareados, silencios
   y ausencia de camino. Sin camino y solo silencio cuentan como todas las
   omisiones. No inferir efecto causal de la longitud, velocidad ni calidad
   del habla natural. Sin reajustes ni promoción.
6. Verificar controles antes y después. Repetir en destinos privados nuevos;
   comparar agregados byte a byte. No publicar registros por persona,
   transcripciones, predicciones, pesos o audio. Sin acceso a la fuente,
   limitarse a validación técnica sintética y dejar la medición pendiente.
