# 4.8.13: nivel de entrada de /i/ con el mismo ruido

**Al pasar de una entrada de −12 a 0 dB, la disponibilidad de F3 aumentó
de 35,38 % a 45,14 % (+9,76 puntos porcentuales).** La disponibilidad
mejoró en las 24 configuraciones y en las 20 réplicas agregadas. La mejora
en aciertos finales de F3 fue menor: +4,86 puntos en 4.5 y +4,06 en D.
El nivel de entrada influye en este panel, pero no explica todos los
errores ni garantiza que se use el candidato correcto.

## Control experimental

[Protocolo previo](formant_entry_protocol_4813.md) · [Motivación](formant_pairs_4812.md).
Se reutilizaron las 24 fuentes sintéticas de /i/ de entrada 0 dB, las 20
semillas de cada fuente y las seis tramas de transición: 480 parejas de
señales, 2.880 comparaciones. Cada método recibe las mismas mezclas.
No se seleccionaron tramas por acierto, recurrencia ni disponibilidad.

La fuente de −12 dB se obtiene multiplicando la onda limpia de 0 dB por
10^(−12·(1−t/640)/20) para t entre 0 y 639 muestras desde el inicio
vocálico. La atenuación desaparece en 80 ms. En ambos niveles permanecen
idénticos la consonante, la zona estacionaria, los fundidos de base y el
vector de ruido sumado. No se reutiliza el antiguo brazo de −12 dB: sus
semillas, consonante y normalización también variaban. No es una prueba
de amplificación de una grabación ya ruidosa.

La calibración se hace **una vez** sobre la vocal a 0 dB (desde la muestra
640 hasta el final): SNR de 10 dB. Igualar también la SNR de la fuente
atenuada habría cambiado la potencia del ruido. En −12 dB la SNR global
resultante oscila entre 4,77 y 8,87 dB. Análisis en coma flotante sin
recorte, sin exportar audio. El control de 0 dB coincide muestra a muestra
con 4.8.10. Se contrastaron decisiones de 5.760 filas de 4.8.10, las 2.880
filas correspondientes de 4.8.11 y las correspondencias de 8.940 filas
de 4.8.12. Los parámetros de 4.5 y D no cambiaron.

## SNR y tiempo

SNR = 10 log10 de la razón de energías de señal limpia y ruido por separado.
La local usa las mismas ventanas Hamming de 30 ms, con media sustraída y
paso de 10 ms. La banda F3 abarca ±180 Hz de la referencia sintética tras
preénfasis 0,97. La referencia sólo se consulta para medir. Se indican
medianas, y en la última columna la mediana de las diferencias por pareja,
no la resta de medianas.

| SNR (dB) | −12 | 0 | Cambio pareado |
|---|---:|---:|---:|
| Global vocálica | 7,20 | 10,00 | +2,80 |
| Local antes de preénfasis | 4,90 | 10,87 | +6,07 |
| Local con preénfasis | −10,84 | −4,94 | +6,05 |
| Banda F3 con preénfasis | −16,98 | −11,01 | +5,85 |

La banda F3 sigue dominada por el ruido en la mediana a ambos niveles.
Las diferencias entre mediciones antes y después del preénfasis no
constituyen una prueba de reconocimiento con el filtro desactivado.

Cada posición tiene 480 parejas. Los milisegundos se refieren al inicio
de la ventana desde el comienzo vocálico. Las flechas van de −12 a 0 dB.

| Inicio (ms) | Cambio SNR F3 (dB) | F3 disponible | F3 final 4.5 | F3 final D |
|---|---:|---:|---:|---:|
| 0 | +9,65 | 153 → 211 | 61 → 87 | 60 → 89 |
| 10 | +8,16 | 172 → 236 | 70 → 98 | 68 → 91 |
| 20 | +6,64 | 164 → 209 | 77 → 113 | 82 → 104 |
| 30 | +5,11 | 173 → 214 | 98 → 121 | 95 → 115 |
| 40 | +3,61 | 184 → 227 | 118 → 133 | 109 → 129 |
| 50 | +2,14 | 173 → 203 | 132 → 144 | 132 → 135 |

## Disponibilidad y seguimiento

Tolerancia inclusiva ±100 Hz. La disponibilidad requiere que al menos una
terna pueda colocar F3 correctamente. La viabilidad conjunta exige que
los tres formantes sean correctos en la misma terna. Los huecos no dan
aciertos. Una ganancia indica pasar de 0 a 1 en el indicador, una pérdida
de 1 a 0; no son comparaciones de D contra 4.5.

| Indicador sobre 2.880 | −12 | 0 | Ganancias | Pérdidas | Neto |
|---|---:|---:|---:|---:|---:|
| F3 disponible | 1.019 | 1.300 | 372 | 91 | +281 |
| Terna viable | 486 | 971 | 532 | 47 | +485 |
| F3 local 4.5 | 421 | 553 | 196 | 64 | +132 |
| F3 por programación dinámica 4.5 | 467 | 622 | 258 | 103 | +155 |
| F3 final 4.5 | 556 | 696 | 300 | 160 | +140 |
| F3 local D | 427 | 556 | 192 | 63 | +129 |
| F3 por programación dinámica D | 455 | 608 | 267 | 114 | +153 |
| F3 final D | 546 | 663 | 291 | 174 | +117 |
| Terna final 4.5 | 179 | 303 | 190 | 66 | +124 |
| Terna final D | 170 | 276 | 167 | 61 | +106 |

Las 281 disponibilidades netas adicionales se descomponen en 178 ausencias
menos de raíz estable cercana (1.113 → 935), 29 rechazos menos por ancho
(659 → 630), 22 bloqueos menos (25 → 3) y 52 huecos menos (64 → 12).
Los huecos se clasifican aparte, antes de mirar la barrera de F3.

**Recuperación dentro de cada nivel.** De selección local a salida final,
4.5 recuperó 329 y perdió 194 en −12; recuperó 381 y perdió 238 en 0.
D recuperó 336 y perdió 217 en −12; recuperó 377 y perdió 270 en 0.
El suavizado puede acertar incluso sin F3 disponible: 159 → 183 en 4.5
y 162 → 178 en D. Por eso la diferencia de aciertos finales no se deriva
simplemente de la diferencia en disponibilidad.

De las 372 parejas que pasan de no tener F3 a tenerla, en 0 dB 4.5
acierta 81 localmente, 128 tras DP y 126 al final. D acierta 78, 131 y
121. Dentro de esas mismas parejas, 4.5 logra 90 ganancias y 8 pérdidas
finales frente a −12, y D 88 y 10. Los demás cambios de acierto ocurren
fuera de ese subconjunto. En las 24 configuraciones, los aciertos finales
de F3 mejoran/empatan/empeoran en 17/1/6 para 4.5 y 16/2/6 para D.

## Geometría de Burg

Para cada nivel, se empareja el polo limpio admitido más cercano a F3
con un polo estable de su mezcla por vecinos únicos recíprocos en Hz
dentro del mismo orden. Sólo se comparan movimientos si hay pareja en
ambos niveles. No se fuerza una identidad entre raíces distintas. En
las columnas de cambio, un valor negativo de magnitud indica menor
desplazamiento a 0 dB. El radio es adimensional; Δθ = 360·Δf/8000.

| Orden | Parejas en ambos / 2.880 | Mediana de magnitud Δf (Hz), −12 → 0 | Cambio pareado de magnitud Δf (Hz) | Cambio de magnitud Δθ | Cambio de magnitud Δradio | Cambio de Δancho (Hz) |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 2.489 | 229,34 → 233,82 | +7,24 | +0,326° | +0,00650 | +24,11 |
| 8 | 2.553 | 202,29 → 174,32 | −12,52 | −0,563° | −0,01486 | −46,78 |
| 10 | 2.137 | 160,88 → 139,40 | −10,00 | −0,450° | −0,00867 | −26,28 |
| 12 | 2.007 | 132,26 → 123,61 | −4,94 | −0,222° | −0,00083 | −1,72 |

En los cuatro órdenes quedaron sin pareja común 391, 327, 743 y 873
observaciones respectivamente, por falta de reciprocidad en al menos un
nivel. No se imputan desplazamientos. Al exigir que la distancia compleja
también confirme ambas correspondencias, quedan 2.416, 2.390, 1.988 y
1.810 parejas; los cambios de magnitud de Δf son +6,89, −11,61, −9,92 y
−4,72 Hz. El orden 6 no sigue el patrón de los demás. Los subconjuntos
difieren entre órdenes; no es un ensayo de cuatro seguidores independientes.

## Reproducción

Desde la raíz, con directorios nuevos:

```sh
set -eu
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -q
for n in 6 5; do
  dir="trained_models/replay4813_$n"
  .venv/bin/python -B scripts/audit_f3_entry.py "$dir" --workers "$n"
  for f in frames poles outcomes snr movement; do
    cmp "$dir/$f.csv" "docs/formant_entry_${f}_4813.csv"
  done
done
```

[Tramas](formant_entry_frames_4813.csv) · [Polos](formant_entry_poles_4813.csv)
· [Resultados pareados](formant_entry_outcomes_4813.csv) · [SNR](formant_entry_snr_4813.csv)
· [Movimiento](formant_entry_movement_4813.csv). En las tablas, weak y zero
son −12 y 0 dB; base y d identifican 4.5 y D. Las filas globales de SNR
vocálica repiten el mismo valor en las seis tramas de cada mezcla. Los
campos de movimiento vacíos no representan ceros.

**Límite y siguiente paso.** Las ventanas se solapan y las réplicas
reutilizan fuentes. Es un efecto de cambiar la envolvente limpia antes
de sumar ruido, no evidencia de que subir el volumen de audio ya mezclado
mejore la SNR. No son resultados de voz real ni de reconocimiento de
palabras. Para ensayar LPC robusto, conviene comparar un banco experimental
separado con el congelado en ambas entradas, midiendo disponibilidad,
falsas selecciones y acierto final sin usar la referencia ni el ruido
conocido para estimar los polos.
