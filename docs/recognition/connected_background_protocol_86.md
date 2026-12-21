# 8.6 | Protocolo previo: fondo acústico frente a cero digital

Hipótesis: un estado de silencio aprendido reduce las falsas alarmas en
fondo grabado. Puede absorber consonantes o confundir los ceros añadidos.
No variar reglas ni costes después de medir.

1. Selección, recortes, MFCC, estadísticas, codebook y HMM de 8.3 en
   memoria, exclusivamente desarrollo CV7 (480 train, 300 validación).
   Comparar control y C de 8.5 sin cambios, cada uno con silencio digital
   y acústico. Exigir paridad de las 32 filas históricas correspondientes
   de 8.5 y de las 16 del control 8.3. Verificar huellas antes y después.
2. Solo tomas con recorte único aceptado. Fuera del recorte con márgenes,
   examinar por cada lado el bloque de 100 ms más próximo con 40 ms extra
   de separación. Omitir lados incompletos. Usar bloques no nulos cuyas
   ocho ventanas 30/10 ms tengan potencia máxima ≤ 1 % del máximo de
   ventana de la toma y sin autocorrelación normalizada ≥ 0,8 en retardos
   20 a 100 muestras (ventanas centradas en amplitud, normalización por
   energías solapadas). Informar descartes por motivo y cruces por cero
   ≥ 0,25 como indicio ambiguo de ruido o fricación. No hay verdad de voz.
3. Estimar con todos los MFCC de esos bloques de train un único estado:
   frecuencias de los 65 símbolos con +0,5 por celda; gaussiana diagonal
   con momentos poblacionales y mínimo de varianza 0,01 por eje en el
   espacio normalizado. No añadir ceros artificiales al ajuste. Mantener
   siempre el cuantizador original con su referencia al cero digital,
   los modelos de palabra, la red, transiciones, costes y duración de 8.5.
4. Emparejar sobre las mismas observaciones sin referencias en la búsqueda.
   Ambos paneles de 8.3 y pausas añadidas de 0, 80 y 240 ms por separado.
   Medir WER, CER, S/D/I, exactitud, ganancias y pérdidas frente al silencio
   digital del mismo decodificador, tiempos y ocupación de pausa. Evaluar
   aparte los dos silencios puros y los bloques de fondo de validación
   (mismo filtro; sin ajustar con ellos). Informar falsas alarmas por
   bloque y trama. No sumar paneles ni asumir independencia de las tomas.
5. Como diagnóstico, contar tramas asignadas a silencio en el interior
   del intervalo energético sin márgenes, en sus primeras cinco tramas
   para seis/siete y sus últimas cinco para seis/tres. Excluir de este
   diagnóstico tomas sin recorte. Son aproximaciones, no fonemas anotados.
6. Aceptación exploratoria por familia y decodificador: estrictamente menos
   bloques de fondo con palabra espuria, sin falsas alarmas en ceros puros
   ni fallos de camino. En cada condición con voz no aumentar WER, no bajar
   secuencias exactas y no aumentar en más de un punto porcentual absoluto
   las omisiones, la ocupación de pausas ni la fracción de silencio en
   cada extremo vigilado. Sin promoción automática, tampoco si pasa.
7. Repetir en destinos nuevos y comparar agregados. No publicar audio,
   identificadores, características, modelos o predicciones individuales.
