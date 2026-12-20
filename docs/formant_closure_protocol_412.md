# 4.12: protocolo de cierre, previo a la ejecución

Validación retrospectiva de desarrollo, no prueba inédita. Sólo entradas
de 4.7 y del panel privado autorizado y sellado de 4.6.2. No crear ni
modificar anotaciones, reproducir audio, entrenar ni ajustar parámetros.
Repetir las 16 combinaciones Burg/LPC-E × 4.5/D × fijo/R/Q/QR de 4.11.
Referencia de decisión: Burg + 4.5 + fijo. Informar además diferencias
pareadas respecto al fijo del mismo banco y selector. No entregar vocal,
anotaciones, ruido, identidad ni verdad sintética al estimador.

## Medición

- Sintético: 240 configuraciones de las cinco vocales × limpio/20/10 dB,
  fuente y ruido compartidos según 4.7. Sólo las 6 tramas completas de
  transición y 14 estables por señal. Acierto primario: F1, F2 y F3
  simultáneamente a ±100 Hz inclusive. Desglosar vocal, SNR y región.
- Voz real: verificar panel, firmas PCM y dos hojas privadas originales.
  Evaluar los 100 clips de MSWC español de desarrollo, 20 por vocal, sin
  añadir ruido. Los 210 anteriores sólo intervienen en la comprobación
  histórica de no repetición. No tratar IDs como identidades verificadas.
  Repetir consenso y sensibilidad por lector de 4.6.2. En el núcleo usar
  mediana de ternas completas, mínimo tres y mayoría estricta. Primario:
  F2 y F3 simultáneas a ±100 Hz donde ambas estén anotadas, para mantener
  la comparación histórica. Además informar terna donde existan las tres
  marcas, cobertura, macro por vocal y MAE por formante. Son lecturas
  visuales de agentes de IA, no mediciones humanas ni frecuencias físicas.
- Referencia ausente no entra en el denominador. Estimación ausente con
  referencia es fallo; MAE sólo en medibles. Salto >350 Hz en cualquier
  formante cuenta una vez por par de tramas detectadas adyacentes dentro
  de cada región sintética o grabación completa real. No sumar paneles,
  regiones solapadas, lectores ni tramas como si fueran independientes.

## Criterios de cierre

Comparar cada alternativa con la referencia, sin elegir después el mejor
subgrupo. Para recomendar un reemplazo deben cumplirse **todos**:

1. Sintético: ganar aciertos conjuntos globales, sin perderlos en ninguna
   vocal, SNR ni región evaluados marginalmente. No reducir detecciones ni
   aumentar saltos globales o por vocal. No aumentar MAE global de F1, F2
   ni F3 (precisión publicada de 4.7).
2. Real: ganar aciertos F2+F3 en consenso global, sin pérdidas en ninguna
   vocal ni en los totales de cada lector. Conservar referencias medibles
   y detección, sin más saltos globales ni por vocal. No aumentar MAE global
   de consenso por formante (precisión publicada de 4.6.2).
3. Suficiencia: al menos cinco núcleos de consenso F2+F3 medibles por vocal.
   Este mínimo operativo ya se sabe insuficientemente cubierto en 4.6.2;
   no es una prueba de potencia estadística. Mostrar por separado resultados
   de rendimiento y falta de cobertura. No ampliar la muestra tras medir.

Verificar los controles sintéticos 4.5 y D de 4.8 y el control real de
4.6.2, rechazar entradas o huellas distintas, ejecutar dos veces y cotejar
tablas. Publicar sólo agregados sin identificadores. Si no hay evidencia
suficiente, cerrar conservando la referencia. Sin cambios automáticos de
la aplicación ni nuevos ciclos de ajuste.
