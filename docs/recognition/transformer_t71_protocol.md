# T.7.1 | Protocolo previo de auditoría acústica DTW

Solo desarrollo CV7 con selección verificada de T.6. No test, piloto,
D2.5, ajuste, promoción ni modificación de artefactos previos. Referencias:
T.7 en 9fea765 y control 6.7 de energía original. Mantener el mismo 1-NN
DTW exacto, empates y coste normalizado. No extrapolar a otros motores.

1. Reutilizar lector y corte de T.6 una vez por clip. Verificar conteos de
   train por clase, 1489 plantillas aceptadas, 287 consultas y 13 rechazos
   contados como fallos sobre 300. No recortar ni sustituir según etiqueta.
2. Cruce completo 2 x 2 x 3 en el banco común, mismo orden:
   - T.7: DCT del log-Mel T.2 de 24 bandas. Histórico: MFCC v2 de 6.7,
     15 filtros, conversión float32 original y cálculo posterior float64.
   - Primeros 13 o 15 coeficientes de cada extractor. Completar con ceros
     solo al entrar al núcleo DTW de 15 canales.
   - Sin normalizar, normalización por canal de train de T.6, o resta de
     media temporal individual sin escalar (CMN), igual para ambos roles.
3. Control adicional: banco congelado de 1600 plantillas 6.7 con su
   perfil de 15 y CMN, sin reestimación. Verificar matriz original de
   recognition_words_67.csv. Para T.7/13/train exigir matriz de 9fea765
   por SHA-256 de sus 110 conteos uint8 en orden de filas:
   666c79883be181fe47321d973f888a82c25e4fe06a957a06aa0a435857e93f18.
4. Contraste principal: train a CMN con T.7/13. Puente prefijado hasta
   6.7: después cambiar a 15, luego extractor y al final banco congelado.
   Reportar Top-1, macro-F1, matrices y aciertos ganados/perdidos por par
   y palabra; comparar factores dentro de los demás estratos para detectar
   interacciones. La descomposición depende del orden. El cambio de banco
   incluye su construcción, no asumir que difiere solo en el tamaño.
   No guardar identificadores, audio, pesos ni predicciones individuales.
