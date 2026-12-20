# 4.8.10: protocolo previo de repetibilidad con ruido

- Desarrollo sintético, 4.5 y D congeladas. Verificar manifiestos y reproducir
  4.8.9. El ruido original sólo fija las cohortes y frecuencias, no cuenta
  como réplica. Mantener las 48 ondas limpias exactas de /i/ de 4.7,
  configuraciones 97 a 144 y seis tramas de transición (8 a 13) por señal.
- Veinte réplicas por onda, sin selección posterior. Park-Miller y Box-Muller
  originales, semilla inicial 4810001, salto modular de 4096 estados por
  bloque de 2560 muestras, índice 48*(réplica−1)+configuración−97. Restar
  media global del ruido y fijar SNR de 10 dB en la región desde la muestra
  640, como en 4.7. Sin recorte ni cambio de ganancia. Misma mezcla para
  ambos métodos. Sólo la mezcla interviene en la inferencia.
- Contar las 5760 tramas por método, incluidas las ausencias. Distinguir
  disponibilidad de F3 y viabilidad conjunta (alguna terna admisible con
  los tres errores absolutos ≤100 Hz). Contar aciertos F3 y conjuntos
  locales, DP y finales, ganancias y pérdidas pareadas de D. Separar
  fallos locales F3 con terna correcta disponible (casos de 4.8.9) de
  los que no tienen tal alternativa. Conservar el denominador completo
  y el condicionado a viabilidad; ausencia no es una selección incorrecta.
- Seguir por trama los errores originales, controles y demás tramas.
  Medir recurrencia de selección incorrecta de F3, proximidad a ±100 Hz
  del polo erróneo original (no identidad), y repetición del caso viable.
  Informar cuántas tramas repiten el evento al menos 10 de 20 veces.
  En casos viables comparar mejor correcta C con ganadora I: reasignación
  sólo si I usa como F3 el índice exacto de F2 de C; no presuponer que
  F1 siempre acierta. Inversión si el contraste limpio favorece C y el
  de la mezcla favorece I, como en 4.8.9. Evaluar también la inversión
  en las dos frecuencias originales fijas, aunque desaparezcan los polos.
- Resumir por réplica, cohorte original y trama. No tratar ventanas ni
  métodos como muestras independientes. No extrapolar a voz real ni ajustar
  parámetros. Dos ejecuciones a directorios nuevos y comparación byte a byte.

Nota de ejecución antes de publicar resultados: el primer intento se detuvo
por una comprobación de pico PCM. La calibración de las 960 mezclas encontró
50 picos >1 (máximo 1,1571 redondeando hacia arriba). Se elimina ese límite
de salida PCM para el diagnóstico en coma flotante. Se registra el pico y
se mantienen todas las semillas, muestras, ganancias y métricas previstas.
No reproducir ni convertir a PCM estas mezclas sin acondicionarlas.
