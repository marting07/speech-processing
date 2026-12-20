# Lectura visual independiente

Revisar las 25 láminas privadas, cuatro casos anónimos por lámina. Sólo
usar estas imágenes, la plantilla y esta guía, sin escuchar audio, sin
otras anotaciones, sin predicciones ni cálculos automáticos.

Arriba: onda. Abajo: espectrograma de banda ancha, cuadrícula en Hz y ms
del archivo original, escala horizontal variable. Buscar la vocal del
título: la última /a/ de ciudad, la primera vocal en los demás casos.
No confundir la nasal con /u/, ni la segunda vocal con la primera.
La palabra es un objetivo, no una garantía de contenido o integridad.

Marcar el núcleo periódico estable con resonancias sostenidas, excluyendo
transiciones evidentes, fricación y consonantes. Inicio inclusivo, fin
exclusivo en ms enteros entre 0 y 1000, duración mínima 50 ms. Si no
se distingue el intervalo usar unclear o, si claramente falta, absent,
con las cinco medidas vacías. No alargar para completar 50 ms.

Para marked, leer el centro representativo de cada banda de resonancia
en Hz enteros (por ejemplo, pasos de 50 Hz), no cada armónico ni F0.
Dejar vacía cualquier frecuencia dudosa; no reasignar F3 a F2 por faltar
una banda. No deducir valores típicos de las vocales. Se permite marcar
sólo el intervalo. No inventar valores. Preservar el orden F1 < F2 < F3.

Entregar una fila por código en CSV UTF-8. Ejemplos ficticios:

```csv
case,start_ms,end_ms,f1,f2,f3,status
X01,210,305,500,1750,,marked
X02,,,,,,unclear
X03,,,,,,absent
```
