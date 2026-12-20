# Lectura individual a ciegas: núcleos y formantes

Recibe solo esta guía, las diez láminas y una plantilla en blanco. Trabaja sin
consultar otras marcas, tablas de resultados, detectores de actividad ni salidas
LPC. No modifiques los códigos ni compartas la hoja completada con la otra
persona. Los espectrogramas son material privado derivado de voz.

1. Revisa los cinco casos de cada lámina. Arriba está la onda; abajo, el
   espectrograma de banda ancha con preénfasis. Horizontal: 0–1000 ms (marcas
   cada 50 ms). Vertical: 0–4000 Hz (marcas cada 500 Hz). Más claro implica
   mayor energía local, no mayor certeza.
2. Busca la primera vocal de «uno» (/u/) o «vida» (/i/), la última de
   «ciudad» (/a/) o la vocal de «tres» (/e/) o «dos» (/o/). Son objetivos
   léxicos, no garantías de contenido. En «uno» evita confundir la nasal
   o la vocal final con el primer núcleo. No elijas solo por amplitud.
3. Marca la parte estable, periódica, de bandas sostenidas, sin incluir
   transiciones evidentes ni fricación. Inicio inclusivo y final exclusivo
   en ms enteros del archivo original, al menos 50 ms. Si no es posible,
   indica `absent` si está ausente o `unclear` si la identificación, los
   límites o la duración son dudosos. Deja las cinco medidas vacías.
4. Si hay núcleo, usa `marked`. Lee las frecuencias centrales representativas
   de las bandas de resonancia a lo largo del intervalo en Hz enteros. Evita
   contar cada armónico o confundir la periodicidad de la fuente con F1.
   Usa valores aproximados, por ejemplo a pasos de 50 Hz. Si no distingues
   una banda o no sabes su número, deja su casilla vacía. No desplaces F3
   a F2 por faltar una banda. No completes a partir de valores típicos
   de una vocal. Se permite marcar solo el intervalo.
5. Devuelve las 50 filas en UTF-8, separadas por comas, sin columnas extra.
   Ejemplos inventados, sin relación con las láminas:

```csv
case,start_ms,end_ms,f1,f2,f3,status
X01,230,310,550,1700,,marked
X02,,,,,,unclear
X03,,,,,,absent
```

La lectura es visual. El espaciado de la cuadrícula no representa la resolución
acústica ni garantiza que todas las resonancias sean observables.
