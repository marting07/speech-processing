# 4.8.7: raíces de Burg bajo ruido

**Mantener el banco multiorden y el límite de 600 Hz.** En las transiciones
de /i/ a 10 dB, el orden 12 aporta la mayor cobertura individual de F2 y
F3, pero combinar órdenes cubre más tramas. En los órdenes altos destaca
el desplazamiento de frecuencia, no sólo el ensanchamiento. De los 104
polos anchos estudiados, todos superan el umbral espectral y 95 tienen
más energía local de ruido que de señal limpia. No se evaluó admitirlos.

Se analizaron 720 señales sintéticas de desarrollo: 240 configuraciones
en limpio, 20 y 10 dB, con la misma señal fuente y realización de ruido
por configuración. Se compararon las mismas 6 tramas de transición y 14
estables de cada señal. Las referencias y componentes sólo intervienen al
medir. El banco es común a 4.5 y D; no se modificó ni recalibró ningún
método. Los conteos siguientes no son aciertos de reconocimiento de palabras.

## 1. Disponibilidad por orden

Tramas de transición de /i/ con **algún polo admitido** a ±100 Hz de la
referencia. Cada casilla es F2 / F3 sobre las mismas 288 tramas por nivel.
No exige una terna correcta ni que DP escoja ese polo.

| Orden | Limpio | 20 dB | 10 dB | Exclusivas de ese orden a 10 dB |
|---|---:|---:|---:|---:|
| 6 | 288 / 288 | 90 / 42 | 7 / 11 | 0 / 2 |
| 8 | 288 / 288 | 193 / 83 | 26 / 32 | 5 / 12 |
| 10 | 288 / 288 | 229 / 122 | 105 / 55 | 43 / 25 |
| 12 | 284 / 288 | 240 / 140 | 118 / 95 | 54 / 59 |
| Unión | 288 / 288 | 281 / 187 | 173 / 138 | 102 / 98 |

A 10 dB la unión añade 55 tramas de F2 y 43 de F3 respecto al orden 12.
En F2 faltan polos estables cercanos en 60 tramas y sólo hay polos
demasiado anchos en 55; en F3 son 92 y 58. Estos grupos por rol se
solapan. Entre los cinco tipos de vocal y ambas regiones a 10 dB, la
unión cubre 3.348/4.800 tramas de F2 y 2.264/4.800 de F3.

## 2. Desplazamiento angular y radial

Para cada raíz estable del semiplano superior, con frecuencia de muestreo
Fs = 8.000 Hz, se calcula f = Fs·arg(z)/(2π), r = |z| y B = −Fs·ln(r)/π.
Un radio menor implica mayor ancho. Por rol y orden se parte del candidato
limpio admitido más cercano a la referencia dentro de ±100 Hz. Se acepta
correspondencia sólo si ambos polos son vecinos únicos recíprocos por
frecuencia dentro del mismo orden, sin usar el ancho para emparejar.

La tabla se limita a **pérdidas de cobertura** de /i/ en transición a
10 dB. Los promedios se calculan sólo sobre las correspondencias, no
sobre todas las pérdidas. Δ significa ruidoso menos limpio. Ángulo indica
que el destino queda fuera de ±100 Hz de la referencia, no que se moviera
más de 100 Hz desde el ancla. Ancho indica que cruza B > 600 Hz.

| Rol | Orden | Emparejadas / pérdidas | Media abs. Δf (Hz) | Media abs. Δθ (°) | Media Δr | Media ΔB (Hz) | Sólo ángulo | Sólo ancho | Ambos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F2 | 6 | 234 / 281 | 211,8 | 9,53 | −0,255 | +832,8 | 14 | 66 | 154 |
| F2 | 8 | 176 / 262 | 188,1 | 8,47 | −0,182 | +575,8 | 59 | 45 | 72 |
| F2 | 10 | 126 / 183 | 190,6 | 8,58 | −0,135 | +405,2 | 80 | 18 | 28 |
| F2 | 12 | 100 / 168 | 164,7 | 7,41 | −0,080 | +238,6 | 83 | 9 | 8 |
| F3 | 6 | 250 / 277 | 286,5 | 12,89 | −0,247 | +820,5 | 13 | 41 | 196 |
| F3 | 8 | 242 / 256 | 228,5 | 10,28 | −0,171 | +550,0 | 83 | 39 | 120 |
| F3 | 10 | 173 / 233 | 204,0 | 9,18 | −0,118 | +360,4 | 111 | 28 | 34 |
| F3 | 12 | 133 / 193 | 190,2 | 8,56 | −0,096 | +293,9 | 97 | 13 | 23 |

En orden 12 hay 68 pérdidas de F2 y 60 de F3 sin pareja fiable. No se
les asigna un desplazamiento ni se las clasifica como desapariciones.
En las emparejadas, el cambio exclusivamente angular domina en 10 y 12.
En orden 6 es más común salir del margen y superar 600 Hz simultáneamente.
Las poblaciones emparejadas son distintas por orden y ruido; no se deduce
que aumentar el orden por sí solo recupere una resonancia física.

## 3. ¿Desaparecen pares conjugados?

Se cuentan todos los pares complejos resueltos antes de filtrar, no sólo
los polos útiles. Se exige |Im| > 1e−7 y pareja conjugada a 1e−6. Las raíces
restantes se cuentan como reales a esa precisión. En las 288 tramas de
transición de /i/ por nivel no hubo rechazos de periodicidad ni problemas
de resolución. Cada celda cuenta **polinomios**, no pares individuales.

| Orden | Menos / igual / más pares a 20 dB | Menos / igual / más a 10 dB | Dentro de las 130 sin cobertura estable a 10 dB |
|---|---:|---:|---:|
| 6 | 137 / 151 / 0 | 252 / 36 / 0 | 120 / 10 / 0 |
| 8 | 58 / 228 / 2 | 130 / 154 / 4 | 64 / 63 / 3 |
| 10 | 60 / 184 / 44 | 65 / 167 / 56 | 31 / 72 / 27 |
| 12 | 130 / 136 / 22 | 83 / 174 / 31 | 37 / 76 / 17 |

Sólo 8 de esas 130 tramas tienen menos pares en los cuatro órdenes.
En orden 12 hay 93/130 con igual o mayor número. Concretamente, en
66 de las 92 ausencias de F3 en la unión, el orden 12 no pierde pares.
La cantidad de pares no basta para explicar la cobertura. Tampoco prueba
la continuidad o identidad de ninguna raíz individual. En el panel entero
se excluyeron por máscara 2/4.800 tramas a 20 dB y 59/4.800 a 10 dB,
sin contabilizarlas como desapariciones ni como fallos numéricos.

## 4. ¿Qué representan los polos anchos?

Se reprodujo el reparto de [4.8.6](formant_bottlenecks_486.md): 130 sin
cobertura estable, 75 excluidas por ancho y 83 viables. Para cada rol que
pierde cobertura en las 75, se midieron todos los polos estables dentro
de ±100 Hz y del rango 100–3750 Hz con B > 600. Hay 104 polos para 87
combinaciones de trama y rol: 2 de F1, 40 de F2 y 45 de F3 al tomar un
representante por combinación. El control son polos admitidos próximos
en las 83 viables. El representante es el más cercano a la referencia
entre los cuatro órdenes, desempatando por menor ancho y menor orden.
Esta selección es diagnóstica y no se usa en el seguimiento.

| Grupo | Rol | N | Mediana B (Hz) | Soporte (dB) | Contraste (dB) | SNR local (dB) | Predomina ruido | Vecinos cubiertos |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ancho | F2 | 40 | 778,5 | −5,60 | −0,37 | −4,05 | 35/40 | 20/70 |
| Admitido | F2 | 83 | 354,2 | −4,68 | +1,88 | −1,93 | 55/83 | 75/138 |
| Ancho | F3 | 45 | 764,4 | −4,57 | −0,57 | −13,12 | 45/45 | 26/74 |
| Admitido | F3 | 83 | 423,3 | −2,56 | +1,64 | −12,46 | 80/83 | 63/138 |

Las columnas en dB son medianas por grupo. Soporte: pico a ±180 Hz
respecto del máximo de trama. Los 104 polos anchos superan −45 dB.
Contraste: 10 log10 de la razón de potencia media a ±100 frente a ±500 Hz.
SNR local: razón en dB de energías limpia y de ruido a ±180 Hz con
preénfasis 0,97, ventana Hamming de 30 ms y paso de 10 ms. Se resta
el espectro complejo limpio al de la mezcla antes de calcular potencia.
No confundir el SNR global del estímulo con el de la banda en una trama.

Continuidad: fracción de vecinos inmediatos dentro de la transición que
tienen un polo estable del mismo orden cerca de la referencia de ese
vecino. No exige admisión ni identidad del polo. Los grupos no son
pareados ni idénticos en composición. La energía de ruido también domina
en 80 de 83 controles de F3: **el SNR local por sí solo no separa los
grupos**. Las diferencias de contraste y continuidad justifican investigar
estas señales, no cambiar automáticamente el límite de ancho.

## Reproducción

[Protocolo](formant_burg_protocol_487.md) · [Huellas de 4.8.6](formant_bottlenecks_486.sha256) ·
[Módulo](../signal_lab/burg_geometry.py) · [Evaluador](../scripts/audit_burg_geometry.py) ·
[Pruebas](../tests/test_burg_geometry.py).

Desde la raíz con carpetas inexistentes:

```sh
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests
for dir in trained_models/replay487 trained_models/repeat487; do
  .venv/bin/python -B scripts/audit_burg_geometry.py "$dir"
  for f in topology availability motion absent focus poles acoustics; do
    cmp "$dir/$f.csv" "docs/formant_burg_${f}_487.csv"
  done
done
diff -qr trained_models/replay487 trained_models/repeat487
```

Dos corridas idénticas, 526 pruebas aprobadas. Cotejo de 360 filas de
disponibilidad y 576 de movimiento de 4.7.2 y de las 288 claves y valores
de límites de 4.8.6. Los órdenes y ventanas no son muestras independientes.

- [Topología](formant_burg_topology_487.csv): 144 filas. Fewer cuenta
  polinomios y removed suma las disminuciones de pares.
- [Disponibilidad](formant_burg_availability_487.csv) y [movimiento](formant_burg_motion_487.csv):
  540 y 864 filas. Lost y retained se definen por cobertura, no por
  identidad de la pareja. Medias vacías si no hay correspondencias.
- [Ausencias](formant_burg_absent_487.csv): 432 filas. Ausencia de polo
  estable cercano en la unión condicionada a ancla limpia admitida en el
  orden correspondiente. Puede cambiar el denominador entre órdenes.
- [Foco](formant_burg_focus_487.csv): 288 tramas con conteos por orden.
  [Polos](formant_burg_poles_487.csv): 516 observaciones. [Acústica](formant_burg_acoustics_487.csv):
  37 grupos no vacíos; union usa sólo representantes.

**Siguiente paso recomendado:** auditar las 83 tramas viables de /i/
a 10 dB. Comparar el coste local de la mejor terna correcta con la elegida
y descomponer la diferencia en ancho, contraste, respaldo entre órdenes,
MDL y rango, antes de modificar la generación de candidatos. Esto separa
un problema de selección medible del problema de disponibilidad.
