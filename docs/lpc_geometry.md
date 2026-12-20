# Geometría de los polos LPC y margen MDL

**Resultado:** en transiciones sintéticas a 20 dB, reducir el error global de
predicción de la trama no garantizó un polo cerca de F3. La pérdida se repitió
incluso cuando MDL favoreció ampliamente al orden 10. En vocales sostenidas
el orden 10 produjo más aciertos finales de F3 que el 8 a ese mismo SNR.
No se cambió la elección de orden, el laboratorio ni el reconocedor.

![Frecuencia relativa y radio de los polos; pérdidas y recuperaciones por margen](lpc_geometry.png)

## Qué se comparó

- **Reproducción** del panel *challenge* de la [auditoría anterior](lpc_order.md).
  Se verificaron las ocho condiciones de señal y SNR contra su CSV, tanto en
  todas las tramas como donde se eligió 10 y donde solo el 8 acertó frente a MDL
  habiéndose elegido 10. No se cuenta como evidencia nueva.
- **Réplica sintética**: seis objetivos nuevos (F1, F2, F3) en Hz, en orden:
  (724,1380,2630), (342,2140,3060), (496,964,2490), (452,1790,2825),
  (374,908,2330), (568,1590,2920). Se mantienen o se interpolan al siguiente,
  incluido el retorno al primero. F0 de 109, 163 y 219 Hz, anchos de 77, 115
  y 148 Hz, 500 ms. Una señal limpia y cuatro realizaciones gaussianas por SNR
  (30, 20 y 10 dB); cada ruido se reutiliza a los tres niveles. Semillas en
  [replication](../scripts/audit_pole_geometry.py). 36 señales base, 468 versiones
  y 22 464 tramas. No se usaron datos de participantes ni reservas de evaluación.
- Se fijaron Burg, asociación temporal y Kalman adaptativo de [4.1](formants41.md).
  Se calculan en paralelo conceptual tres ramas con historias separadas: orden
  fijo 8, fijo 10 y MDL entre 6, 8, 10 y 12. Incluso cuando MDL elige 10,
  el estado anterior puede diferir del de la rama fija. Los objetivos solo se
  consultan después del análisis. Los resultados son descriptivos: las tramas
  se solapan y los paneles comparten el modelo de producción.

## Puntuación y geometría

En la misma trama Hamming de 240 muestras a 8 kHz (salto 80 y preénfasis 0,97),
se usan los mismos n = 228 residuos desde t = 12 para todos los órdenes p:

```text
e_p[t]   = x[t] + suma_j a_p[j] x[t-j]
E_p      = max(media(e_p²), 1e-30)
MDL_p    = n ln(E_p) + p ln(n)
delta    = MDL_10 - MDL_8 = n ln(E_10 / E_8) + 2 ln(n)
ventaja  = -delta
```

El CSV guarda **delta**; la figura y las tablas de ventaja cambian el signo.
Un delta negativo significa que 10 vence a 8, no necesariamente que vence a 6
y 12. Necesita reducir E en más del 4,651 % para vencer a 8. En el panel nuevo a
20 dB, 10 venció a 8 en 1376 de 3456 tramas de transición y fue elegido en 1335.
La magnitud de la diferencia no es una probabilidad de acierto de F3.

Para cada raíz z con Im(z) > 1e-7 y radio r = |z| < 1 se calculan frecuencia
f = 8000 arg(z)/(2 pi) y ancho B = -8000 ln(r)/pi. Se toma el polo más próximo
en frecuencia a la F3 sintética del centro de la trama, antes de umbrales de
ancho, respaldo espectral, asociación y filtrado. No se asigna identidad física
entre raíces de polinomios distintos. Si falla la resolución numérica de un
polinomio analizado, se interrumpe la ejecución. El orden ausente no es pérdida.

- **Pérdida entre órdenes**: en la misma trama existe polo a ±100 Hz con 8
  pero no con 10. Recuperación es lo inverso. No implica desaparición física de F3.
- **Caída temporal**: la rama MDL tenía polo cercano en la trama anterior y
  ahora eligió 10 sin polo cercano. Se usa la F3 de cada instante. No se cruzan
  señales ni huecos.
- **Acierto final**: F3 filtrada a ±100 Hz. Una tripleta ausente cuenta como
  fallo. Kalman puede acertar aun sin un polo cercano en la trama actual.

## Transiciones a 20 dB

Solo donde MDL eligió 10:

| Geometría | Reproducción | Réplica |
|---|---:|---:|
| Tramas | 1495 | 1335 |
| Solo 8 tiene polo cercano | 760 | 673 |
| Solo 10 tiene polo cercano | 107 | 102 |
| Ambos | 137 | 161 |
| Ninguno | 491 | 399 |
| Pérdidas con tolerancia alternativa ±50 Hz | 440 | 418 |
| Pérdidas con tolerancia alternativa ±150 Hz | 867 | 770 |

Las tolerancias alternativas se aplican a **ambos** órdenes recalculando el
evento en todas las tramas elegidas; no son subconjuntos de las 673 pérdidas.

En las 673 pérdidas de la réplica (52 de 72 señales), la distancia mediana del
polo más próximo pasó de 43,6 a 255,2 Hz. El radio mediano pasó de 0,837 a
0,810 y el ancho mediano de 454 a 538 Hz. Que las distancias caigan a lados
opuestos de 100 Hz forma parte de la definición; las magnitudes y los radios
aportan información adicional. Con 10, el polo más cercano quedó por debajo
en 362 tramas y por encima en 311. En 377 hubo polos a ambos lados de F3
dentro de ±500 Hz; en 391 hubo más pares complejos estables que con 8. Son
conteos que pueden solaparse, no evidencia de que una raíz se haya dividido.

En esas 673 tramas, 584 polos cercanos del orden 8 pasaron los filtros de
candidatos, 511 veces la medición de F3 acertó y 466 veces acertó la estimación
filtrada. Con orden fijo 10 hubo 0 aciertos antes de Kalman y 26 después;
con la historia MDL hubo 54 después. El problema ya se observa en las raíces,
antes de seleccionar tripletas.

### ¿Se trata de empates?

En las pérdidas, la ventaja mediana de 10 fue de **10,45 puntos** (cuartiles
5,11 y 17,15), con una reducción mediana de 8,92 % de E. En la reproducción
fue de 11,40 puntos y 9,30 %. Cuando ambos órdenes retuvieron un polo cercano
la ventaja mediana en la réplica fue 3,41 puntos.

| Ventaja de 10 frente a 8 | Pérdidas, reproducción | Pérdidas, réplica | Recuperaciones, réplica |
|---|---:|---:|---:|
| Hasta 2 | 67/154 | 60/167 (35,9 %) | 19/167 |
| Más de 2 a 10 | 271/585 | 270/570 (47,4 %) | 57/570 |
| Más de 10 | 422/756 | 343/598 (57,4 %) | 26/598 |

Son intervalos descriptivos, no umbrales optimizados. El margen no aísla la
causa: las trayectorias tienen dificultades distintas. Por ejemplo, las pérdidas
varían entre 1/53 para el primer recorrido y 162/236 para el tercero. Una regla
que solo interviniera hasta 2 puntos cubriría apenas 60/673 pérdidas.

### ¿Ocurre solo al cambiar el orden?

En la réplica, tras tener un polo cercano con 8, se perdió en 122/182 pasos
a 10. En 90 de esos 122 casos, usar 8 en la trama actual todavía daba un polo
cercano. Manteniendo 10 hubo 83/148 caídas; en 46 de esas 83 el 8 sí tenía
polo cercano. Los denominadores exigen polo cercano en la trama previa y no
representan todas las transiciones. En la reproducción hubo 107/162 y 84/137,
respectivamente. No basta con estudiar los instantes de cambio.

## Aciertos finales de F3 en la réplica

Porcentaje de todas las tramas, 864 por fila limpia y 3456 por fila con ruido.
No es acierto conjunto de F1, F2 y F3 ni reconocimiento de palabras.

| Señal | SNR | Fijo 8 | Fijo 10 | MDL |
|---|---:|---:|---:|---:|
| Sostenida | Limpia | 100 | 100 | 100 |
| Sostenida | 30 | 82,58 | 76,10 | 82,18 |
| Sostenida | 20 | 55,70 | 61,14 | 60,47 |
| Sostenida | 10 | 17,16 | 18,08 | 17,07 |
| Transición | Limpia | 100 | 100 | 100 |
| Transición | 30 | 89,79 | 91,55 | 89,96 |
| Transición | 20 | 61,40 | 41,06 | 45,57 |
| Transición | 10 | 22,40 | 12,99 | 16,23 |

En sostenidas a 20 dB, el orden 10 tuvo menos tramas con polo cercano
(2033 frente a 2485), pero omitió muchas menos tripletas (127 frente a 1104).
Por eso no debe optimizarse la cercanía del polo de forma aislada.

**Próximo contraste:** descomponer la reducción de energía residual dentro y
fuera de la región de F3 y medir la estabilidad de los candidatos entre órdenes
sin usar la referencia como entrada al estimador. No derivar una regla de
producción del margen ni del SNR conocido del generador.

## Reproducción

[CSV anterior recalculado](lpc_geometry_replay.csv) · [CSV nuevo](lpc_geometry_replication.csv)
· [Pruebas](../tests/test_pole_geometry.py) · [Figura](../scripts/plot_pole_geometry.py).

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
.venv/bin/python -B scripts/audit_pole_geometry.py replay | cmp - docs/lpc_geometry_replay.csv
.venv/bin/python -B scripts/audit_pole_geometry.py replication | cmp - docs/lpc_geometry_replication.csv
.venv/bin/python -B scripts/plot_pole_geometry.py > /tmp/lpc_geometry_preview.png
.venv/bin/python -B -m unittest discover -s tests -p test_pole_geometry.py
```

Usar subset=all para los totales. Las demás filas se solapan. eligible exige
orden válido; pair_prefers10 indica delta negativo; chosen10 indica mínimo
global; target_i es el origen del recorrido desde índice cero. risk y drop
cuentan ocasiones y caídas temporales. Los sufijos near, supported, raw, hit
y miss cuentan cercanía, admisibilidad, medición correcta, acierto filtrado y
omisión. with_pair indica al menos un par complejo estable. Los campos continuos
son medianas sobre valores finitos salvo q25 y q75; offset es desviación firmada,
distance es absoluta, below y above son distancias no negativas al polo más
próximo en cada lado si existe. Un campo vacío no equivale a cero. Los CSV
incluyen las ramas fijas p8 y p10 y el seguimiento mdl.
