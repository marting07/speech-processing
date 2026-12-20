# 4.9.7: protocolo previo del barrido de amplitud de ruido

1. Mismas 24 fuentes sintéticas de /i/ con rampa de entrada desde −12 dB,
   20 realizaciones y centros 8–13 de 4.9.6. Separar exploración (16) y
   contraste interno (8) por configuración. Sin entrenamiento ni ajuste.
   x(k) = limpia + (k/8) ruido, k=0…8. Misma realización aditiva en toda
   la serie y en ambos bancos. No escalar la fuente, no recalibrar ruido.
   Comprobar la mezcla final y las 28.800 filas de extremos de 4.9.6.
2. Reprocesar señales completas en cada nivel con LPC-B y LPC-C intactos.
   Contar cobertura por orden 6, 8, 10 y 12 y unión, incluso sin ancla
   limpia. Conservar 4.5 y D sin cambios; sus cohortes de 4.9.5 sólo
   identifican aciertos y errores coherentes al nivel final, nunca entran
   en la extracción ni en la asociación.
3. Tras inferir, anclar al candidato limpio admitido más próximo a F3 en
   ±100 Hz inclusive. Excluir empates de ancla. Por orden y centro fijo,
   seguir vecinos únicos recíprocos en frecuencia entre conjuntos completos
   de polos complejos estables consecutivos, incluidos los no admitidos.
   Detenerse ante puerta cerrada, orden sin resolver, conjunto vacío o
   ambigüedad. Nunca reconectar ni inferir identidad física.
4. Registrar primer nivel fuera de ±100 Hz del objetivo, primer ancho
   >600 Hz y primer movimiento >100 Hz respecto al ancla. Clasificar el
   primer cruce observado: frecuencia, ancho, ambos en un paso, ninguno
   con ruta completa o censura previa. Registrar reentradas y la primera
   sustitución posible (otro candidato admitido cuando el polo seguido
   ya no sirve). No interpretar coincidencia de paso como simultaneidad
   física. Informar cobertura, retención final y retención ininterrumpida.
5. Sensibilidad: repetir sobre k=0,2,4,6,8 y comparar ambos recorridos
   con el salto directo de 4.9.6. Separar cambios de destino, ausencia
   de pareja y cambios en el primer cruce. Contrastar órdenes sobre la
   misma muestra de centros con cuatro anclas. No sumar como observaciones
   independientes pasos, ventanas, órdenes, rutas ni repeticiones de fuente.
6. Ensayar cruces, empates, interrupciones y sustitución con casos pequeños.
   Comprobar huellas y paridad byte a byte entre dos ejecuciones en destinos
   nuevos. No usar voz real ni consumir reservas.
