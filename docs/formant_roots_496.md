# 4.9.6: raíces LPC de F3 en limpio y con ruido

**La unión de los cuatro órdenes sí ofrecía un candidato correcto en limpio
en todos los centros. Con ruido conserva el 46,7 % en LPC-B y el 44,0 % en
LPC-C en el contraste interno.** En cerca del 78 % de las pérdidas no queda
una raíz estable dentro de ±100 Hz. En el resto sí la hay, pero es demasiado
ancha. Cambiar sólo el umbral de ancho no resolvería el primer problema.
La cobertura mide disponibilidad, no acierto del seguidor ni de palabras.

## Panel congelado

[Protocolo previo](formant_roots_protocol_496.md) · [Auditoría anterior](formant_paths_495.md).
Mismas 24 fuentes de /i/ sintética, 20 realizaciones de ruido por fuente,
tramas de transición 8 a 13. En ambos lados se aplica la misma rampa de
entrada desde −12 dB. Se verificó muestra a muestra que limpia + ruido
reproduce la mezcla débil de 4.9.5. El ruido se calibró a 10 dB sobre la
fuente de 0 dB, no en cada trama ni sobre la entrada atenuada.

Cada grabación completa se procesa por separado a 8 kHz con ventanas
Hamming de 30 ms, salto de 10 ms y preénfasis 0,97. LPC-B y LPC-C conservan
su propia estimación de ruido incluso en limpio. La referencia entra sólo
al puntuar. La comparación mide el cambio del banco completo al añadir
ruido, no el efecto aislado del polinomio ni de un filtro particular.

- Exploración: 16 configuraciones de longitud relativa 0,9 y 1,1; 96 centros
  limpios distintos por banco, 1.920 comparaciones.
- Contraste interno: 8 configuraciones de longitud relativa 1,0; 48 centros
  limpios por banco, 960 comparaciones. Ya se usaron en estudios previos.

Las repeticiones de la misma fuente limpia, las rutas y las ventanas
solapadas no son observaciones independientes. Cada banco se cuenta una
sola vez antes de separar por selector.

## Cobertura y pérdidas

Polo estable: raíz con parte imaginaria >1e−7 y radio <1. Candidato:
además de estar a ±100 Hz de la referencia, pasa los filtros congelados
de frecuencia (100–3.750 Hz), ancho (10–600 Hz) y soporte espectral.
No se exige que forme una terna ni que DP lo elija. La unión cuenta cada
centro una vez si cualquier orden ofrece un candidato.

| Banco | Orden | Limpio / 48 | Con ruido / 960 | Se conserva | Se pierde | Aparece |
|---|---:|---:|---:|---:|---:|---:|
| B | 6 | 48 | 71 | 71 | 889 | 0 |
| B | 8 | 48 | 149 | 149 | 811 | 0 |
| B | 10 | 48 | 241 | 241 | 719 | 0 |
| B | 12 | 45 | 291 | 278 | 622 | 13 |
| B | Unión | 48 | 448 | 448 | 512 | 0 |
| C | 6 | 41 | 77 | 67 | 753 | 10 |
| C | 8 | 43 | 142 | 133 | 727 | 9 |
| C | 10 | 48 | 241 | 241 | 719 | 0 |
| C | 12 | 46 | 284 | 279 | 641 | 5 |
| C | Unión | 48 | 422 | 422 | 538 | 0 |

Las tres últimas columnas cuentan pares, no identidades de raíces:
conservadas + pérdidas = 20 × centros limpios con candidato. En limpio,
B/12 carecía de raíz cercana en 3 centros; C/6, C/8 y C/12 en 5, 3 y 2.
En C/6 y C/8 hubo además 2 centros por orden con raíces ya anchas.
Los otros órdenes cubrían todos esos huecos.

| Partición | Banco | Admitido con ruido | Sin raíz cercana | Sólo raíces demasiado anchas |
|---|---|---:|---:|---:|
| Exploración | B | 788/1.920 | 894 | 238 |
| Exploración | C | 776/1.920 | 909 | 235 |
| Contraste | B | 448/960 | 399 | 113 |
| Contraste | C | 422/960 | 422 | 116 |

En contraste, B/12 es el único orden que aporta un candidato en 112
centros; C/12 en 105. Los órdenes 6, 8 y 10 aportan en conjunto 157 y 138
centros adicionales a los del orden 12, respectivamente. No se justifica
reducir el banco a un único orden.

## Correspondencia geométrica

Por orden, se elige el candidato limpio admitido más cercano a F3 y se
busca su vecino por frecuencia entre **todos** los polos estables con
ruido. Sólo se acepta la pareja si el vecino inverso es el original y no
hay empates. Un polo que se aleja de la referencia puede seguir siendo
el vecino más próximo. No se impone radio de búsqueda ni se identifica
una raíz física por proximidad. La ausencia de pareja no es desaparición.

Frecuencia = Fs × argumento(z)/(2π); ancho = −Fs × ln(|z|)/π. Las medianas
siguientes usan sólo parejas recíprocas. Se calcula el desplazamiento
absoluto entre las dos frecuencias, no el error respecto a la referencia.

| Banco/orden | Pares | Ambiguas | Fuera de ±100 Hz | También >600 Hz | Cerca pero >600 Hz | Mediana de desplazamiento Hz | Mediana Δancho Hz |
|---|---:|---:|---:|---:|---:|---:|---:|
| B/6 | 870 | 90 | 699 | 399 | 100 | 260,3 | +444,2 |
| B/8 | 881 | 79 | 672 | 169 | 60 | 219,3 | +255,2 |
| B/10 | 852 | 108 | 579 | 83 | 38 | 164,7 | +176,6 |
| B/12 | 711 | 189 | 427 | 41 | 26 | 135,0 | +84,2 |
| C/6 | 733 | 87 | 603 | 334 | 63 | 272,7 | +420,1 |
| C/8 | 792 | 68 | 614 | 157 | 45 | 228,8 | +229,0 |
| C/10 | 848 | 112 | 566 | 85 | 49 | 156,0 | +173,0 |
| C/12 | 743 | 177 | 442 | 47 | 29 | 128,0 | +92,3 |

«También >600 Hz» es subconjunto de «Fuera», no se suma. Pares + ambiguas
es el número de anclas limpias. No hubo puertas cerradas, órdenes sin
resolver ni casos sin ningún polo estable en el contraste. En B/12 hubo
además un emparejamiento cercano con ancho inferior a 10 Hz. En 1, 3, 1 y
2 pares de B/10, B/12, C/10 y C/12, respectivamente, otra raíz conservó
el candidato pese a perderse el emparejado. No se atribuye sustitución
cuando la correspondencia es ambigua.

**Control posterior sobre los mismos centros:** exigir pareja recíproca
en los cuatro órdenes deja 574 centros en B y 485 en C. Para 6/8/10/12,
las medianas del desplazamiento absoluto son 226,3/193,7/141,4/126,8 Hz
en B y 233,1/206,3/124,4/114,5 Hz en C. El orden 12 sigue mostrando el
menor desplazamiento, aunque los órdenes altos ofrecen más polos entre
los cuales buscar vecinos. Esto no prueba mayor estabilidad física.

## Relación con 4.9.5

Se conservan los centros con dos vecinos y discrepancia respecto a su
media ≤100 Hz. En contraste, todos los fallos sin candidato en 4.9.5
tenían candidato en limpio en algún orden. Para no sumar órdenes, cada
cociente cuenta centros con al menos una pareja que muestra el fenómeno.

| Ruta | Desplazamiento entre casos sin raíz | Ensanchamiento cercano entre descartes | Δf absoluto mediano orden 12: errores / aciertos |
|---|---:|---:|---:|
| 4.5/B | 140/142 | 47/48 | 158,6 / 57,0 Hz |
| 4.5/C | 159/161 | 32/37 | 175,8 / 65,0 Hz |
| D/B | 149/153 | 52/52 | 151,7 / 61,1 Hz |
| D/C | 176/178 | 38/43 | 174,9 / 62,6 Hz |

Las medianas de la última columna usan 208/74, 209/72, 226/79 y 232/86
pares entre errores/aciertos de DP. No presuponen que DP eligiera el orden
12. Los casos sin pareja concluyente quedan dentro del denominador de las
primeras dos columnas. La diferencia con los aciertos es descriptiva: las
cohortes se definen por el resultado de la propia señal ruidosa.

## Archivos y reproducción

- [Pares](formant_roots_frames_496.csv): 23.040 comparaciones por orden
  y 5.760 de unión. Clave: configuración, réplica, banco, trama y orden.
  `base` y `variant_d` conservan la categoría de 4.9.5; vacío = fuera de
  los centros coherentes. Sin pareja no se imputan deltas. La unión no
  empareja raíces entre órdenes.
- [Cobertura](formant_roots_summary_496.csv) y [transiciones](formant_roots_transitions_496.csv):
  `selector=both, cohort=panel` para el panel completo. `errors` incluye
  las causas individuales, no sumar ambos niveles. `accepted` en estas
  tablas se refiere al candidato, no a la decisión de DP.
- [Movimiento](formant_roots_motion_496.csv): eventos por ancla,
  solapamiento, dirección y medianas, siempre ruido menos limpio.

Para reproducir el control posterior agrupar las filas de contraste por
configuración, réplica, banco y trama, omitir la unión y exigir cuatro
valores no vacíos de `delta_hz`. Para las dos primeras columnas de 4.9.5,
filtrar por causa `absent` o `filtered` y contar los grupos con algún
`event=shift` o `event=wide`, respectivamente.

Se verificaron las 11.520 decisiones con ruido de 4.9.1 (2.880 por ruta) y los
5.028 registros de 4.9.5, incluidas geometría y selección original. Dos
ejecuciones coincidieron byte a byte. Usar directorios nuevos:

```sh
set -eu
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -q
for n in 6 5; do
  dir="trained_models/replay496_$n"
  .venv/bin/python -B scripts/audit_f3_roots.py "$dir" --workers "$n"
  for f in frames summary motion transitions; do
    cmp "$dir/$f.csv" "docs/formant_roots_${f}_496.csv"
  done
done
```

**Próximo control:** variar sólo la amplitud del mismo ruido desde limpio
hasta la mezcla observada en pasos prefijados. Comparar el emparejamiento
directo con el seguimiento por pasos, registrar ambigüedades y separar qué
ocurre primero: salida de ±100 Hz o cruce de 600 Hz. Mantener los cuatro
órdenes y no cambiar el umbral del banco a partir de esta auditoría.
