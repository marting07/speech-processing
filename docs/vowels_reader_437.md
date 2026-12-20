# Lectura individual de núcleos iniciales

Revisa las 15 láminas privadas (cuatro casos por lámina). No consultes
resultados, otras lecturas ni detectores. Trabaja solo con esta guía, las
imágenes y la plantilla. No publiques las láminas ni las marcas individuales.

Cada caso muestra la onda y el espectrograma de banda ancha en la misma
escala temporal ampliada. Los números horizontales son ms del archivo
original, no del recorte; la escala cambia por caso. El eje vertical inferior
está en Hz. Busca el núcleo estable de la **primera vocal indicada** en el
título, no el pico más fuerte de la palabra. No supongas que se conserva.
No fuerces límites al incluir una nasal, fricación o vocal posterior.

Una fila por código, CSV UTF-8 con cabecera exacta de la plantilla.
Si distingues una región vocálica periódica con bandas sostenidas, marca
«marked» con inicio inclusivo y fin exclusivo en ms enteros de 0 a 1000,
sin duración mínima. Si es dudosa o no puedes localizar ambos extremos,
usa «unclear». Si la vocal está claramente ausente, usa «absent». En estos
dos casos deja ambos tiempos vacíos. No inventes marcas. Ejemplos ficticios:

```csv
case,start_ms,end_ms,status
X01,315,352,marked
X02,,,unclear
X03,,,absent
```
