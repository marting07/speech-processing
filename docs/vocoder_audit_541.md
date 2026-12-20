# 5.4.1 | Picos y transiciones del vocoder

**Decisión: conservar [5.4](vocoder_54.md) sin cambios.** La interpolación
de ganancia explica cinco excesos sintéticos, pero quitarla introduce
dos casos reales adicionales. La anticipación de sonoridad y los máximos
de amplitud no se concentran en la misma región. No se han modificado
el codificador, el decodificador, los controles de escucha ni la interfaz.

[Protocolo previo](vocoder_protocol_541.md) · [Huellas](vocoder_controls_541.sha256)
· [Diagnósticos](../signal_lab/vocoder_audit.py) · [Evaluador](../scripts/audit_vocoder.py)

## 1. Picos de amplitud

[CSV de picos](vocoder_peaks_541.csv). Se evalúa la salida flotante antes
de la ganancia de reproducción, no una señal recortada. Los ocho casos
son **ocho clips**, con 34 muestras de valor absoluto superior a 1 en
13 rachas. La más larga dura 7 muestras (0,875 ms a 8 kHz). Los ocho
máximos están en bloques periódicos, pero sólo uno está a 10 ms o menos
de un cambio de periodicidad. En un caso real la entrada también excedía
la escala; esto no significa que coincidan los instantes del máximo.

| Panel | Clips afectados | Muestras | Rachas | Pico absoluto | Desaparecen / persisten / nuevos sin interpolación |
|---|---:|---:|---:|---:|---:|
| Limpio | 5/240 | 23 | 6 | 1,1212 | 5 / 0 / 0 |
| 20 dB | 0/240 | 0 | 0 | 0,9439 | 0 / 0 / 0 |
| 10 dB | 1/240 | 1 | 1 | 1,0158 | 0 / 1 / 0 |
| Desarrollo | 2/100 | 10 | 6 | 1,1720 | 0 / 2 / 2 |

Para cada muestra i del bloque j se conserva la misma síntesis cruda z
y se calcula la ganancia g[j] = RMS objetivo / max(RMS de z, 1e-8).
Se verifica igualdad exacta de z multiplicada por la interpolación lineal
de g entre centros con la salida de 5.4. El contraste usa z[i] g[j] en
cada muestra, sin realimentar el sintetizador ni cambiar la excitación.

En el primer máximo absoluto de cada clip afectado, el valor con ganancia
local se descompone en RMS objetivo por cresta local de z. La diferencia
de magnitud con la salida efectiva mide el aporte de la interpolación.
En los cinco limpios la mediana local fue 0,550 y el incremento mediano
+0,495; en los dos reales fueron 1,135 y −0,005. Las medianas se toman
por separado: no se suman para obtener el máximo de un panel.
El contraste escalonado es sólo diagnóstico, no una solución candidata
validada. No se probó si un pico es audible.

## 2. Activación anticipada

[CSV de ataques](vocoder_attacks_541.csv). Se consideran ocho bloques de
10 ms antes de la vocal sintética, incluidos cierres. Se marcaron como
periódicos **241/5.760** en 240 señales de 720. Todas las rachas fueron
de un bloque. Hubo 102 activaciones en fricación y 139 en explosión
(2.880 bloques por tipo). Tres activaciones cayeron en el segundo bloque
y 238 en el octavo, entre 70 y 80 ms.

| Panel | Activaciones | Desaparecen | Persisten | Nuevas | Omisión en 1.er / 2.º bloque vocálico |
|---|---:|---:|---:|---:|---:|
| Limpio | 92 | 88 | 4 | 2 | 0 / 0 |
| 20 dB | 89 | 89 | 0 | 0 | 12 / 0 |
| 10 dB | 60 | 60 | 0 | 0 | 51 / 33 |

Las ventanas de tono duran 40 ms. La centrada en el octavo bloque cubre
55–95 ms: incluye 15 ms de la vocal. La séptima incluye 5 ms y no dio
activaciones. A partir de 80 ms se resta la señal limpia emparejada,
con la misma escala que su variante ruidosa, y se repite el seguimiento
manteniendo la máscara de energía original. Los seis primeros bloques no
cambian. Desaparecen 237 de las 238 activaciones del octavo bloque, una
persiste y aparecen dos nuevas. Esto identifica sensibilidad al contexto
futuro; retirar la vocal también cambia la forma de la frontera.

A 10 dB ya se omite el primer bloque vocálico en 51/240 casos, 40 de
fricación y 11 de explosión. Retrasar todas las decisiones no distingue
anticipación de detección tardía. Estos resultados no son etiquetas
fonéticas de voz real.

## 3. Continuidad de energía

[CSV de transiciones](vocoder_transitions_541.csv). V: periódico, U:
sordo activo, S: silencio según 5.4. Cada pareja se lee de izquierda a
derecha. Hay 22.320 fronteras sintéticas y 9.900 reales, sin enlazar clips.
Para dos bloques activos consecutivos se calcula el cambio firmado de
20 log10(max(RMS, 1e-8)) y su diferencia absoluta frente al cambio de la
entrada. Se incluyen también parejas estables. Los percentiles se calculan
sobre fronteras, no sobre promedios de clips.

| Panel | Pareja | Fronteras | Mediana antes / después (dB) | P95 después (dB) |
|---|---|---:|---:|---:|
| Sintético | U→V | 723 | 9,74 / 1,40 | 6,58 |
| Sintético | V→U | 5 | 3,14 / 1,01 | 1,88 |
| Sintético | V→V | 16.673 | 0,63 / 0,19 | 0,88 |
| Sintético | U→U | 4.199 | 0,77 / 0,34 | 1,36 |
| Desarrollo | U→V | 171 | 3,81 / 1,22 | 5,13 |
| Desarrollo | V→U | 160 | 4,86 / 1,24 | 9,10 |
| Desarrollo | V→V | 2.561 | 1,75 / 0,42 | 2,16 |
| Desarrollo | U→U | 474 | 2,68 / 0,89 | 4,37 |

La corrección reduce la mediana en las cuatro parejas activas, pero en
desarrollo persisten errores grandes especialmente al pasar de V a U.
En las señales sintéticas apenas hay cinco fronteras V→U; no permiten
extrapolar ese comportamiento. El salto de una muestra en la frontera
es otra medida: en V→U real su P95 fue 0,0833 en entrada y 0,0480 en
salida. No equivale al error del cambio de RMS ni demuestra un clic.

Con silencio se publica sólo el salto entre muestras, sin razones de
energía. Tuvieron salida no nula 120/720 bloques S sintéticos y 200/6.534
reales. El fundido y el estado del filtro pueden extender señal hacia
esos bloques; un valor no nulo por sí solo no implica audibilidad.

## Reproducción

Desde la raíz y con destinos nuevos:

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_vocoder_audit.py'
.venv/bin/python scripts/audit_vocoder.py trained_models/audit541_synthetic
# Sólo con el panel local autorizado de 4.6.2 y los requisitos de 5.4:
.venv/bin/python scripts/audit_vocoder.py trained_models/audit541_full --include-dev
```

El evaluador verifica las huellas y exige reproducir 18 filas sintéticas
de 5.4 y, con desarrollo, las seis restantes. Repite el análisis sobre la
misma entrada sin alterar el benchmark. Dos ejecuciones completas dieron
tres CSV idénticos byte a byte. Los CSV omiten identificadores, audio y
paquetes. La fila «synthetic» agrega los tres niveles; no se debe sumar
de nuevo. Las filas «all» agrupan tipos o posiciones. Las celdas vacías
son métricas no aplicables. Los niveles de ruido están emparejados y las
fronteras y ventanas de una misma señal no son independientes.

**Siguiente prueba propuesta:** separar la protección de picos del control
RMS, comparando atenuación global mínima y reducción local suave frente a
5.4. Exigir ausencia de nuevos excesos y vigilar los errores en V→U, U→V
y la F0. Mantener la decisión de sonoridad intacta para aislar el efecto.
