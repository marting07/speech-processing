# 4.3.3: protocolo de desarrollo previo a la comparación

Sin ajuste de umbrales ni selección de ganador. Los 30 «uno» y las dos
lecturas congeladas son los de 4.3.2, no una réplica independiente. No usar
LPC, frecuencias de referencia, duración anotada o identidad en la búsqueda.

## Reglas

Misma entrada mono de 8 kHz, tramas de 30 ms, paso 10 ms, energía E tras
quitar la media, periodicidad p máxima en retardos 16–100. Requerir el
mismo piso de energía pico (1e-8), E ≥ 1 % del máximo y p ≥ 0,5 en todas
las tramas. El centro de la ventana no debe superar el punto medio entre
los centros de la primera y la última trama activas. Empates: primero en
el tiempo. Solo cambia una regla por variante.

- Original: S = media(E·p), cinco tramas (70 ms); comprobar paridad exacta.
- A, compresión: media(log(1 + E / (0,01·Emax)) · p), 70 ms.
- B, prioridad inicial: S · 2^(-d/100), con d en ms desde el primer centro
  admisible de 70 ms; una semivida de 100 ms.
- C, estabilidad: S · (1 − D), 70 ms. D es la media de las distancias
  de variación total entre distribuciones de potencia consecutivas.
  Hamming, FFT propia a 256 puntos, 16 bandas de 250 Hz en [0,4000).
- D, duración: calcular independientemente el máximo S para 3, 4 y 5 tramas
  (50/60/70 ms). Elegir la ventana más larga cuyo máximo conserve al menos
  el 95 % del mejor S disponible. Controles: 50 y 60 ms fijos con S.

Los parámetros son hipótesis exploratorias fijas, no valores óptimos.

## Medidas

Primaria: centro dentro de la intersección semiabierta del consenso 4.3.1
(al menos 50 ms e IoU ≥ 0,5), respecto del total de referencias, incluidas
omisiones. Comparar ganancias y pérdidas emparejadas con el original. Informar
cobertura sobre los 30, duración elegida y, donde ambos localicen, mediana del
error absoluto del centro, desplazamiento firmado y mediana de IoU. Repetir
por lector sin sumar las muestras. Sin marca no hay acierto ni fallo.

Si hay dos nuevas lecturas independientes de las láminas ampliadas, cerrarlas
por separado antes de analizarlas. Para este control secundario conservar
la intersección de intervalos de /u/ con IoU ≥ 0,5 sin imponer duración
mínima. Aplicar la misma regla a /n/ y /o/ para describir centros fuera
de /u/; no inferir la posición de un fonema ausente ni combinar estas
marcas con las anteriores. Informar separadamente los núcleos de menos de
50 ms. No son nuevas voces ni verdad fonética certificada.
