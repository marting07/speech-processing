# 4.7.3: energía espectral y movimiento de los polos LPC

**El preénfasis apenas cambia la SNR local de F2 de /u/, pero sí cambia
el equilibrio de energía del espectro completo.** A 10 dB, las tramas
que pierden el candidato tienen menor contraste del pico. En las parejas
de polos, el contraste se relaciona más con el desplazamiento absoluto
que la SNR local. No se probó otro filtro en el seguidor, por lo que no
se puede atribuir el fallo al preénfasis ni recomendar retirarlo.

## F2 de /u/ en LPC 12

Se analizaron 48 configuraciones × 20 tramas (6 de transición y 14
estables). Las 960 tenían un candidato limpio admitido a ±100 Hz de F2.
«Conserva» significa que aún hay algún candidato en esa banda, no que el
seguidor lo elija. En la tabla, SNR y contraste se miden después del
preénfasis sobre **todas** las tramas de cada fila. La geometría usa sólo
los vecinos mutuos únicos de [4.7.2](formant_motion_472.md).

| SNR nominal | Candidato | Tramas | SNR local dB | Contraste dB | Parejas | Δf medio Hz | Media de abs(Δf) Hz | Δancho Hz |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 20 dB | Conserva | 847 | 14,59 | 8,38 | 804 | −22,32 | 37,11 | +106,29 |
| 20 dB | Pierde | 113 | −0,41 | 4,40 | 78 | +82,10 | 167,37 | +361,31 |
| 10 dB | Conserva | 188 | 4,27 | 8,61 | 179 | +45,18 | 51,31 | +230,52 |
| 10 dB | Pierde | 772 | 2,47 | 5,82 | 587 | +196,77 | 205,12 | +421,34 |

A 20 dB, 102 de las 113 pérdidas ocurren durante la transición. A 10 dB,
535 de las 772 ocurren en la parte estable. En esta última región, aun
con SNR local media positiva de 5,98 dB en las pérdidas, el desplazamiento
medio es +192,35 Hz en las 434 parejas. El contraste es 6,52 dB frente
a 9,45 dB en las conservadas. Parte de la diferencia ya existe en limpio
(8,32 frente a 10,50 dB); comparar sólo las medias de mezcla confundiría
condiciones de partida y ruido.

### Misma trama, de 20 a 10 dB

Cada diferencia es el valor a 10 dB menos el de 20 dB. La asimetría
mide la energía del flanco superior respecto del inferior. Un incremento
no implica que el superior pase a dominar. La última columna resta
los desplazamientos absolutos respecto de limpio, no es la distancia
entre los dos polos ruidosos.

| 20 → 10 dB | Tramas | Δcontraste dB | Δasimetría dB | Pareja en ambos | Cambio de Δf Hz | Cambio de abs(Δf) Hz |
|---|---:|---:|---:|---:|---:|---:|
| Conserva → conserva | 182 | −1,06 | +4,19 | 170 | +89,24 | +6,41 |
| Conserva → pierde | 665 | −1,67 | +5,42 | 530 | +216,68 | +167,60 |
| Pierde → conserva | 6 | −0,11 | +1,31 | 3 | +50,31 | −50,31 |
| Pierde → pierde | 107 | −1,64 | +2,34 | 34 | +119,16 | +129,36 |

De las 665 pérdidas al aumentar el ruido, 141 son de transición y 524
estables. En estas 524, el contraste cambia −1,50 dB y la asimetría
+5,58 dB. Para las 422 parejas dobles el desplazamiento firmado aumenta
217,21 Hz. El pequeño grupo que recupera el candidato no permite una
interpretación estable.

## Preénfasis y SNR

Ganancias de energía con preénfasis 0,97 frente a la misma señal sin
filtrar. Medias de dB de las 960 tramas de /u/ a 10 dB nominales.

| Banda | SNR antes | SNR después | Cambio SNR | Ganancia señal | Ganancia ruido |
|---|---:|---:|---:|---:|---:|
| 0 a 4 kHz | 8,89 | −6,50 | −15,40 | −12,52 | +2,87 |
| 2 a 4 kHz | −31,21 | −34,56 | −3,35 | +1,66 | +5,01 |
| F1 ±100 Hz | 19,50 | 19,18 | −0,32 | −12,25 | −11,93 |
| F2 ±100 Hz | 2,89 | 2,82 | −0,07 | −3,48 | −3,42 |
| F3 ±100 Hz | −24,93 | −25,71 | −0,78 | +3,21 | +3,99 |

En F2 el filtro atenúa señal y ruido casi por igual. En 2 a 4 kHz
amplifica el ruido más que la señal. El cálculo de Burg utiliza la trama
completa, por lo que una SNR local casi invariable no descarta un efecto
del espectro exterior sobre los polos. El cambio de SNR es igual a 20 dB
porque se escaló el mismo ruido. La SNR nominal se calibra en los 240 ms
sonoros completos, no como media de SNR por ventana.

### Correlaciones descriptivas

Pearson en parejas de F2 de /u/, sin mezclar niveles. Δf y ΔB se miden
respecto al polo limpio. El cambio de asimetría es mezcla menos limpio.

| Nivel | Parejas | SNR vs abs(Δf) | Contraste vs abs(Δf) | Cambio asimetría vs Δf | SNR vs ΔB |
|---|---:|---:|---:|---:|---:|
| 20 dB | 882 | −0,509 | −0,456 | +0,459 | −0,329 |
| 10 dB | 766 | −0,048 | −0,325 | +0,320 | +0,192 |

En las 737 parejas dobles, la correlación entre cambios de contraste
y de desplazamiento absoluto es −0,252. Entre cambios de asimetría y
desplazamiento firmado es +0,312. No se correlaciona el cambio de SNR,
constante por construcción. La asociación no es determinista.

Como control, a 10 dB la correlación entre contraste y desplazamiento
absoluto de F2 es −0,527 en /a/, −0,461 en /e/, −0,449 en /i/ y −0,443
en /o/. Para F3 de /u/ es −0,354. Estos resultados no establecen
independencia entre ventanas ni generalización a hablantes reales.

## Método y reproducción

1. [Protocolo previo](formant_energy_protocol_473.md). Usar los 720
   estímulos de 4.7 sin alterar 4.5, su máscara ni la selección de polos.
   El [evaluador](../scripts/audit_formant_energy.py) ejecuta la inferencia
   antes de consultar referencias y contrasta las 342 filas de 4.7.1 y
   las 1.296 de 4.7.2. Se verifican las [huellas](formant_motion_472.sha256)
   antes y después. No se utiliza audio de personas.
2. [Medición espectral](../signal_lab/formant_energy.py): dos ramas,
   sin filtro y con y[n] = x[n] − 0,97 x[n−1] sobre la onda completa
   (y[0] = x[0]). Tramas de 240 muestras cada 80 a 8 kHz, quitar media,
   Hamming y FFT propia de 240 puntos. Sumar |X[k]|²/240 duplicando
   sólo las frecuencias interiores del semiespectro. Con ganancia común,
   N = FFT(mezcla) − FFT(limpio); verificar contra FFT(mezcla − limpio).
   No restar potencias, pues existe un término cruzado.
3. Usar centros instantáneos del generador en el centro de la trama,
   nunca los polos predichos. SNR = 10 log10(E limpia / E ruido) sobre
   los bins de cada banda. Contraste = 10 log10(máximo de potencia en
   ±100 Hz / media de potencia a distancias >100 y ≤300 Hz).
   Asimetría = 10 log10(media superior / media inferior) en esos flancos.
   La resolución de bin es 33,33 Hz. Armónicos y resonancias vecinas
   también influyen sobre los flancos.
4. En los CSV de grupos y cambios sólo entran tramas con ancla limpia
   en LPC 12. Las columnas geométricas y correlaciones usan pairs; las
   espectrales, frames. Se omiten grupos sin tramas. Las celdas vacías
   no son ceros. Las correlaciones requieren tres parejas y varianza
   no nula. No sumar los totales con sus desgloses.

Desde la raíz, en directorios nuevos:

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -B -m unittest discover -s tests
.venv/bin/python -B scripts/audit_formant_energy.py trained_models/replay473
.venv/bin/python -B scripts/audit_formant_energy.py trained_models/repeat473
diff -qr trained_models/replay473 trained_models/repeat473
for f in bands groups changes; do
  cmp "trained_models/replay473/$f.csv" "docs/formant_energy_${f}_473.csv"
done
```

[Bandas](formant_energy_bands_473.csv) · [Grupos](formant_energy_groups_473.csv)
· [Cambios pareados](formant_energy_changes_473.csv) ·
[Pruebas](../tests/test_formant_energy.py).

**Siguiente ensayo:** conservar la misma realización de ruido en F2 y
variar sólo el ruido de 2 a 4 kHz en la parte estable de /u/. Validar
la energía local después del filtrado y comparar los polos de LPC 12
con el seguimiento congelado. Así se probaría si el ruido exterior a
F2 contribuye al desplazamiento sin cambiar el preénfasis.
