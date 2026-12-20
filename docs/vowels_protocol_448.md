# 4.4.8: especificidad de la caída de 500 a 1.000 Hz

Hipótesis fijada antes de las nuevas marcas y de puntuar. Conservar E,
lectores vocálicos, ventanas y potencia de 4.4.7. Desarrollo únicamente.
La banda surgió del primer panel; no usarlo como réplica independiente.

1. Confirmar en los 12 «uno» del segundo panel, sin filtrar por resultado.
   Dos lecturas visuales nuevas de consonantes, sin marcas anteriores ni
   predicciones. Congelar ambas antes de calcular contrastes. Vocal inicial:
   marcas de 4.3.8. Exigir intersección con IoU ≥ 0,5 por región y orden
   sin solapamiento. No recortar para resolver desacuerdos. Informar
   también sensibilidad por hoja (vocal A con consonante A, B con B).
2. Comparar /a/→/n/ inicial en «canción» y /o/→/s/ en «dos» del mismo
   panel. En el panel de descubrimiento comparar /u/→/n/ con /n/→/o/.
   No equiparar una región sin etiqueta con una consonante. No mezclar
   lectores, paneles o transiciones en los denominadores.
3. Tomar la última ventana completa de la región origen y la primera del
   destino (10, 15 y 20 ms). Controles en cada región: dos ventanas no
   solapadas, ancladas al mismo borde, con separación de centros idéntica
   a la transición si caben. Informar aparte ventanas adyacentes (sin
   hueco), incluso si falta una marca del otro sonido. Desglosar cobertura.
4. Potencia Hamming en bins 16–31 de la FFT de 256 a 8 kHz, sumada antes
   de calcular dB. Medir también cambio de cuota en puntos porcentuales.
   Excluir silencios y potencias nulas sin imputación. Criterio primario:
   descenso en dB en las tres duraciones del mismo clip. Secundario: descenso
   simultáneo en dB y cuota en las tres (tolerancia numérica 1e−12).
   Informar medianas y signos por duración y en la intersección, y contraste
   emparejado con controles del mismo clip. Una grabación no son tres votos.
5. Contar cuántos controles también cumplen la regla. Si aparece en otras
   transiciones no basta para identificar /u/→/n/. Si no hay soporte
   suficiente, declarar el límite. No seleccionar otro umbral ni promover F.
