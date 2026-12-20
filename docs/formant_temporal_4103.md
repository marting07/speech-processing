# 4.10.3: qué anchos de F3 influyen en el suavizado

**La ventaja que aparece en la pasada inversa no se debe principalmente a
los anchos futuros.** En los inicios explosivos de /i/ con entrada débil,
ruido al 3,125 % y tramas 8–10, la mayor contribución a los aciertos
finales viene de los anchos anteriores a la trama medida, seguida del
ancho central. El futuro aporta poco en el saldo conjunto de esas tres
tramas, pero su efecto cambia de signo según la posición. En el panel
completo con ese ruido domina el centro. No se cambian 4.5, D ni los
estimadores; no se propone descartar las observaciones futuras.

[Protocolo](formant_temporal_protocol_4103.md) · [Punto de partida](formant_kalman_4102.md) ·
[Hoja de ruta](../ROADMAP.md) · [Tablas y reproducción](#reproducción)

## Pregunta y control

El seguimiento tiene dos pasadas. La directa estima posición y velocidad
hasta el centro; la inversa incorpora el resto de la trayectoria. Cambiar
el ancho de un polo altera la varianza R y con ella el peso de la medición.
También cambia el estado de incertidumbre que la pasada inversa recibe.
Por eso **dónde aparece la mejora** y **de qué tramas procede el cambio
de anchos** son preguntas diferentes.

Se regeneraron las 2.928 señales de desarrollo de 4.10.2. Se comprobaron
70.272 registros de los dos bancos y los dos selectores. De 35.136 pares,
34.730 tienen medición en ambos bancos; los otros 406 no se intercambian
ni se imputan. Se evaluaron 34.730 × 2 receptores × 8 máscaras = 555.680
resultados, no muestras independientes. Las señales, particiones y focos
se conocían antes de este diagnóstico.

Para cada centro se usa la intersección de los dos tramos originales.
Se conservan las frecuencias elegidas por programación dinámica (DP),
los anchos de F1 y F2 y la protección de la terna del receptor. No se
cambia la segmentación, ni se unen tramos. Se vuelven a calcular las
pasadas dentro de la intersección con la misma inicialización, Q y
R = clip((ancho/5)², 100, 14.400). Se emplean anchos de Burg excepto
en los bloques marcados, donde se emplean los de LPC-E. Esta orientación
es la misma incluso para el receptor LPC-E. La referencia sirve sólo
para medir el error, no para elegir anchos.

## Ocho combinaciones

Contraste interno, entrada −12 dB, explosión, 3,125 % de la amplitud de
ruido, tramas 8–10. Aciertos finales de F3 a ±100 Hz inclusive sobre
239 pares. La columna de receptor indica qué trayectoria de frecuencias
queda fija. No comparar estos conteos directamente con los 240 centros
sin recortar de 4.10.2.

| Máscara | Bloques con ancho de E | 4.5 Burg | 4.5 LPC-E | D Burg | D LPC-E |
|---:|---|---:|---:|---:|---:|
| 0 | Ninguno | 42 | 66 | 50 | 71 |
| 1 | Pasado | 121 | 131 | 124 | 137 |
| 2 | Centro | 100 | 135 | 101 | 133 |
| 3 | Pasado y centro | 147 | 169 | 146 | 173 |
| 4 | Futuro | 38 | 65 | 44 | 73 |
| 5 | Pasado y futuro | 118 | 142 | 122 | 144 |
| 6 | Centro y futuro | 86 | 128 | 87 | 127 |
| 7 | Todos | 146 | 173 | 149 | 179 |

Con 4.5 y receptor Burg, sustituir sólo el pasado gana 79 aciertos y
sólo el centro gana 58. Juntos ganan 105, no 137: los efectos interactúan.
Al pasar de máscara 0 a 7, Burg gana 104 y pierde 0; el receptor LPC-E
gana 109 y pierde 2. El MAE final baja de 228,03 a 127,53 Hz y de
181,94 a 86,85 Hz, respectivamente. No todo cambio en Hz cruza el umbral:
sólo el futuro en Burg baja el MAE a 204,90 Hz, aunque pierde cuatro
aciertos netos.

## Descomposición

Para cada receptor sea v(m) el número de aciertos con máscara m. Para
cada bloque se promedia su incremento al incorporarlo en los seis órdenes
posibles. Es la atribución de Shapley para tres bloques: al conjunto vacío
y al que contiene los otros dos les corresponde peso 1/3 cada uno, y a
cada conjunto de un solo bloque, 1/6. La suma es v(7)−v(0). Para coincidir
con el componente de anchos de 4.10.2 se promedian **los efectos de los dos
receptores**, no los dos selectores. Las fracciones son contribuciones
aritméticas, no conteos de tramas individuales. Puede haber redondeo.

### Explosión al 3,125 %, tramas 8–10

| Selector | Paso | Pasado | Centro | Futuro | Total |
|---|---|---:|---:|---:|---:|
| 4.5 | Directa | −25,75 | +43,25 | 0 | +17,50 |
| 4.5 | Cambio al pasar a inversa | +87,08 | +2,33 | −1,42 | +88,00 |
| 4.5 | Final | +61,33 | +45,58 | −1,42 | +105,50 |
| D | Directa | −23,75 | +36,75 | 0 | +13,00 |
| D | Cambio al pasar a inversa | +85,58 | +5,33 | −0,42 | +90,50 |
| D | Final | +61,83 | +42,08 | −0,42 | +103,50 |

El pasado perjudica el saldo de la directa pero favorece el de la inversa.
Los anchos futuros no alteran la directa en ninguna combinación. No hubo
restauraciones por protección conjunta en las 555.680 evaluaciones. En
exploración (469 pares), el pasado también domina: +102,17 y +96,83
con 4.5 y D, frente a +68,17 y +56,33 del centro y −10,33 y −13,67 del futuro.

### La posición cambia la interpretación

Misma entrada y ruido, selector 4.5, contraste. El pasado y el futuro se
definen en relación con **cada** centro, no con el inicio o fin de la región.

| Inicio y posición | Pares | Pasado | Centro | Futuro | Total |
|---|---:|---:|---:|---:|---:|
| Explosión 8 | 80 | +2,50 | +17,25 | +9,25 | +29 |
| Explosión 9 | 79 | +21,08 | +18,08 | −3,17 | +36 |
| Explosión 10 | 80 | +37,75 | +10,25 | −7,50 | +40,50 |
| Explosión 11–13 | 240 | −29,92 | +22,08 | +26,33 | +18,50 |
| Fricación 8–13 | 479 | −8,58 | +3,17 | +12,42 | +7 |
| Total | 958 | +22,83 | +70,83 | +37,33 | +131 |

Con D también se invierte el efecto del pasado en explosión 11–13
(−34,25). En el total de D se obtienen +21, +70 y +39. El resultado
temprano no justifica modificar todos los anchos pasados por igual.

### Fricación con ruido completo

Entrada débil, tramas 8–13, contraste (464 pares). Con 4.5 el reparto
pasado, centro, futuro es −2,25, −1,50 y −4,25 (total −8). Con D es −2,
−3 y −4 (total −9). El futuro tiene la contribución más negativa aquí,
pero en exploración (932 pares) los totales son +0,50 y −2. No se
identifica una regla general. Los anchos son sólo una parte de la pérdida
de F3: la diferencia en la trayectoria DP y el contexto exterior no se
atribuye a estos tres bloques.

## Controles de nivel

Contribuciones finales en contraste, todos los inicios y tramas. Cada
celda indica 4.5 / D. Los porcentajes son de amplitud del ruido respecto
de la mezcla calibrada sobre la vocal a 0 dB, no de potencia ni de SNR.

| Entrada | Ruido | Pares | Pasado | Centro | Futuro | Total |
|---|---:|---:|---:|---:|---:|---:|
| −12 dB | 0 % | 48 | −0,50 / −1,67 | +4,50 / +3,33 | +3,50 / +2,83 | +7,50 / +4,50 |
| −12 dB | 3,125 % | 958 | +22,83 / +21 | +70,83 / +70 | +37,33 / +39 | +131 / +130 |
| −12 dB | 6,25 % | 947 | +5,33 / +6,50 | +33,58 / +29,25 | +9,08 / +13,25 | +48 / +49 |
| −12 dB | 9,375 % | 952 | −4,17 / −3,75 | +13,83 / +10,25 | +6,33 / +3,50 | +16 / +10 |
| −12 dB | 12,5 % | 957 | −15 / −12,75 | +4,50 / +3,25 | +1,50 / +1 | −9 / −8,50 |
| −12 dB | 100 % | 934 | −3,33 / −2,92 | −2,58 / −5,67 | −5,08 / −4,92 | −11 / −13,50 |
| 0 dB | 0 % | 48 | 0 / +1,67 | +3,25 / +2,67 | +1,75 / +2,17 | +5 / +6,50 |
| 0 dB | 100 % | 953 | −7 / −9,58 | −0,50 / −0,83 | −2,50 / −3,58 | −10 / −14 |

**Decisión:** cerrar este diagnóstico sin alterar el seguimiento. En 4.11
comparar adaptación de R, Q y ambas por innovaciones con criterios previos.
Los intercambios entre bancos son controles explicativos, no una política
de inferencia. No extrapolar a otras vocales, hablantes o reconocimiento.

## Reproducción

Desde la raíz y con directorios inexistentes:

```sh
set -eu
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -q
for n in 6 5; do
  d="trained_models/replay4103_$n"
  .venv/bin/python -B scripts/audit_f3_temporal.py "$d" --workers "$n"
  .venv/bin/python -B scripts/summarize_f3_temporal.py "$d"
  for f in frames masks effects paired; do
    cmp "$d/$f.csv" "docs/formant_temporal_${f}_4103.csv"
  done
done
```

[Motor](../signal_lab/f3_temporal.py) · [Repetición](../scripts/audit_f3_temporal.py) ·
[Agregación](../scripts/summarize_f3_temporal.py) · [Pruebas](../tests/test_f3_temporal.py)

- [Tramas](formant_temporal_frames_4103.csv): una fila por receptor compartido,
  errores firmados en Hz y protecciones por máscara. Clave del panel original.
  `step` es el numerador de la amplitud sobre 32.
- [Máscaras](formant_temporal_masks_4103.csv): aciertos, sesgo medio y MAE.
  [Efectos](formant_temporal_effects_4103.csv): contribuciones por receptor,
  paso y métrica. `gain/loss` siempre comparan 7 con 0.
- [Pares](formant_temporal_paired_4103.csv): contribuciones medias en aciertos.
  `reverse_change` resta la directa de la inversa. Se recuperaron los 1.391
  grupos de 4.10.2, incluidos los extremos de cada receptor. Seleccionar
  `subset=all` para el análisis principal; los subconjuntos por desenlace son
  descriptivos. No sumar las regiones anidadas ni las particiones.
