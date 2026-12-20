# 4.7.1: protocolo previo de atribución de errores de 4.5

Sólo las 240 configuraciones sintéticas de 4.7 con sus tres niveles de
ruido. Sin ajuste, reentrenamiento, reservas ni audio externo. Verificar
la cadena hasta 4.7 antes y después. Ejecutar 4.5 sobre la onda completa,
reconstruir el banco Burg y las ternas sin referencias, comprobar paridad.
Exigir que los agregados de 4.5 reproduzcan las tres tablas de 4.7.

## Tareas y denominadores

- Evaluar las mismas 6 tramas de transición y 14 estables por estímulo,
  centro de media muestra y margen inclusivo de 100 Hz. Por separado F2,
  F3 y ambos simultáneos. Omisiones como fallos; MAE individual sólo en
  detecciones. SNR limpio/20/10 dB por vocal, región y conjunto.
- Clasificar cada **fallo final individual** en una sola categoría:
  1. No pasa la máscara de periodicidad (no se calcula LPC).
  2. Ningún polo complejo estable cercano en los cuatro órdenes.
  3. Ninguno cercano pasa frecuencia y ancho de banda.
  4. Ninguno de los anteriores pasa el soporte espectral.
  5. Hay candidato cercano pero no existe terna válida en la trama.
  6. Hay terna pero ninguna permite el candidato en ese rol.
  7. Hay alternativa viable pero fallan tanto el mínimo local como DP.
  8. El mínimo local acierta, la ruta DP falla y el error persiste.
  9. DP acierta pero el suavizado pierde el acierto.
- Informar también ganancias y pérdidas entre local, DP y suavizado
  aunque no sobrevivan al final. Separar la viabilidad de F2 y F3 de su
  viabilidad simultánea en una misma terna. No sumar errores de dos
  formantes como si fuesen tramas distintas.
- Emparejar por configuración y trama cada nivel ruidoso con limpio.
  Separar pérdidas nuevas por categoría, fallos persistentes y
  recuperaciones. Verificar sumas, identidades pareadas, paridad de
  observaciones, pruebas sintéticas y dos ejecuciones idénticas.
  Publicar agregados, no señales.
- La primera barrera observada no identifica una causa física única.
  Una alternativa por trama no prueba que la ruta completa mejore;
  el suavizado puede acertar incluso sin polo cercano. No estimar
  significación suponiendo independientes tramas o niveles de ruido.
