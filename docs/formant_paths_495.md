# 4.9.5: por qué una trayectoria continua puede equivocarse en F3

**La primera limitación es la disponibilidad de candidatos.** En el
contraste interno, entre el 61,2 % y el 68,0 % de los errores coherentes
de F3 no tenían ninguna terna con F3 correcta. Esto ocurrió en más de la
mitad de los errores en cada una de las ocho configuraciones de cada ruta.
Cuando sí había alternativa, la selección local ya fallaba en la mayoría
de los casos. No hay motivo para debilitar globalmente la continuidad de
DP ni para modificar Kalman con estos resultados.

## Diseño y denominadores

[Protocolo previo](formant_paths_protocol_495.md) · [Criterio de 4.9.4](formant_reliability_494.md).
Las mismas 480 mezclas de /i/ sintética con rampa desde −12 dB y ruido
calibrado a 10 dB sobre la fuente de 0 dB. Cada configuración tiene 20
realizaciones y seis centros de transición (8 a 13). Exploración: 16
configuraciones de longitud relativa 0,9 y 1,1; contraste: 8 de longitud
1,0. Ambas particiones son de desarrollo y se habían observado antes.
Los cuatro contrastes reutilizan señales y no deben sumarse como réplicas.

Se estudia la medición **antes** de suavizar. Sea y la F3 seleccionada por
programación dinámica (DP). Un centro coherente tiene dos vecinos en el
intervalo original de Kalman y |y(t) − (y(t−1)+y(t+1))/2| ≤100 Hz. Un error
tiene |y(t) − referencia(t)| >100 Hz. Se preservan los aciertos en el
denominador. El control estricto exige además ambos saltos individuales
≤100 Hz. La referencia nunca modifica el banco ni las trayectorias originales.

## Dónde se pierde F3

Contraste interno. Las cuatro últimas columnas son mutuamente excluyentes
y suman los errores. B y C representan LPC-B y LPC-C. «Sin raíz» significa
sin polo complejo estable de frecuencia positiva a ±100 Hz en los órdenes
6, 8, 10 y 12. «Filtrada» significa que existía algún polo así, pero ninguno
pasó los filtros. «Local falla» y «DP pierde» requieren al menos una terna
admisible con F3 correcta, sin exigir aciertos en F1/F2.

| Ruta | Errores / coherentes | Sin raíz | Filtrada | Local falla y DP también | Local acierta y DP pierde |
|---|---:|---:|---:|---:|---:|
| 4.5/B | 307/387 | 142 | 48 | 110 | 7 |
| 4.5/C | 293/368 | 161 | 37 | 85 | 10 |
| D/B | 335/420 | 153 | 52 | 117 | 13 |
| D/C | 325/415 | 178 | 43 | 92 | 12 |

No hubo ausencias indeterminadas por órdenes sin resolver ni candidatos
bloqueados por la posición F3 de la terna en contraste. En exploración sí
hubo un bloqueo por ruta. El porcentaje sin alternativa admisible allí fue
68,8 %, 70,9 %, 70,1 % y 70,5 %, respectivamente. La mera ausencia de una
alternativa impide acertar en DP en ese centro, no necesariamente después
del suavizado.

**Inspección posterior de los rechazos.** Se añadieron las columnas
`min_bw` y `max_bw` y se verificó que no cambiara ningún otro campo.
En ambas particiones, todos los descartes de polos cercanos que dejaron
al centro sin candidato fueron por ancho: incluso el menor ancho entre
las raíces cercanas dentro de banda superó los 600 Hz. Las medianas de
ese mínimo en contraste fueron 759,1; 771,6; 754,4 y 787,9 Hz. No se
modificaron los límites de 10 a 600 Hz. Una raíz ancha cercana por
frecuencia no necesariamente representa una resonancia útil.

## Alternativas y coste temporal

Para cada fallo con alternativa se fuerza **sólo** una F3 correcta en el
centro y se reoptimiza la trayectoria completa entre huecos. A diferencia
de Kalman, DP no se reinicia ante un salto de 350 Hz. Se reconstruyeron
los costes propios de D y se verificaron las decisiones originales de ambos
selectores. El exceso de coste combina el cambio de coste local en el centro,
el de todas las demás tramas y las diferencias de transición en F1, F2 y F3.
Cada transición por formante cuesta min(|salto|/150, 3). No se sustituyó
la salida del sistema por la alternativa calculada con la referencia.

| Ruta | DP recupera / pierde frente a local | Mediana de coste extra si ambos fallan | Mediana si DP pierde | DP pierde y la alternativa mejora la suma local | DP pierde y aumenta el coste temporal F3 |
|---|---:|---:|---:|---:|---:|
| 4.5/B | 32/7 | 2,06 | 0,37 | 6/7 | 4/7 |
| 4.5/C | 27/10 | 2,01 | 0,61 | 7/10 | 10/10 |
| D/B | 37/13 | 1,80 | 0,78 | 10/13 | 13/13 |
| D/C | 42/12 | 1,80 | 0,83 | 10/12 | 12/12 |

Las recuperaciones comparan los aciertos DP con fallo local en todos los
centros coherentes. Las pérdidas corresponden a la última columna de la
primera tabla. No hubo empates de coste global a tolerancia 1e−8. Si la
alternativa mejora la suma local pero pierde globalmente, las transiciones
compensan esa mejora. No siempre se debe sólo a F3: las otras dos frecuencias
también pueden cambiar. Las medianas por componente no son aditivas.
El criterio de coherencia depende de la propia ruta DP; el balance no
estima el efecto causal de añadir o quitar DP en todas las tramas.

## Persistencia y dirección

Una racha agrupa errores consecutivos del mismo signo, sin cruzar huecos,
aciertos ni reinicios de Kalman. Incluye tramas vecinas aunque no sean
centros coherentes. Sólo se cuenta si contiene algún centro coherente
erróneo. Se limita a las tramas 8–13 y su longitud no mide la duración
completa del fenómeno. Las dos últimas columnas clasifican únicamente
las rachas de tres tramas o más.

| Ruta | Error por debajo / encima | Rachas | ≥3 tramas | Sin alternativa en toda la racha | Con alternativa en cada trama |
|---|---:|---:|---:|---:|---:|
| 4.5/B | 104/203 | 177 | 100 | 26 | 6 |
| 4.5/C | 118/175 | 174 | 109 | 32 | 6 |
| D/B | 125/210 | 183 | 111 | 26 | 6 |
| D/C | 132/193 | 175 | 106 | 32 | 6 |

En la mayoría de las rachas persistentes la disponibilidad es intermitente:
hay tramas con alternativa y otras sin ella. Persistir en el mismo lado de
la referencia no implica que sea el mismo polo físico ni el mismo orden LPC.

| Ruta | Errores con control estricto | Errores >350 Hz | Rachas con algún error grande que duran ≥3 tramas | Recuperados al suavizar, todos los errores |
|---|---:|---:|---:|---:|
| 4.5/B | 151/191 | 150 | 72/90 | 35/307 |
| 4.5/C | 153/193 | 161 | 79/99 | 19/293 |
| D/B | 169/214 | 170 | 75/99 | 30/335 |
| D/C | 173/227 | 181 | 79/98 | 19/325 |

La duración de la tercera columna de resultados se refiere a la racha de
errores del mismo signo, no a tres errores grandes consecutivos. En el
contraste, **ningún error coherente mayor de 350 Hz se recuperó** en la
salida suavizada. En exploración se recuperó uno en cada ruta de LPC-C.

## Reproducción

- [Centros](formant_paths_frames_495.csv): 5.028 registros coherentes.
  `offset` es DP menos referencia; `stable`, `in_band`, `width`, `accepted`
  y `eligible` cuentan órdenes distintos. `local_gap` es la diferencia
  entre el mínimo coste local correcto y el mínimo libre. `gap` incluye
  reoptimización. Vacío no equivale a coste cero.
- [Rachas](formant_paths_runs_495.csv): 2.145 registros. Unir por ruta,
  configuración, réplica y `run_start=start`; `stop` es exclusivo.
  `available` cuenta tramas con alternativa, incluidas las no coherentes.
- [Resumen](formant_paths_summary_495.csv): `config=all` o configuración
  individual. Los subconjuntos `large` y `strict` se solapan. El denominador
  estricto es `strict_centers`; `no_alternative` y `always_available` incluyen
  rachas de cualquier longitud. Para la tabla de persistencia filtrar la
  tabla de rachas por `length>=3` antes de comparar `available` con 0 y length.
- [Costes](formant_paths_costs_495.csv): conteos y medianas por causa y
  subconjunto. `local_ties` cuenta brecha local cero, no necesariamente
  dos ternas distintas empatadas.

Se cotejaron las 11.496 detecciones con 4.9.4, la disponibilidad y selección
local con 4.9.1 y los costes con enumeración exhaustiva en ejemplos pequeños.
Desde la raíz, usando el entorno existente y directorios nuevos:

```sh
set -eu
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -q
for n in 6 5; do
  dir="trained_models/replay495_$n"
  .venv/bin/python -B scripts/audit_f3_paths.py "$dir" --workers "$n"
  for f in frames runs summary costs; do
    cmp "$dir/$f.csv" "docs/formant_paths_${f}_495.csv"
  done
done
```

**Próximo control:** con la misma señal y realización de ruido, comparar
la raíz estable más cercana por orden con la de la fuente limpia. Distinguir
si ya faltaba en limpio, si el ruido desplazó su frecuencia o si aumentó
su ancho. Incluir los aciertos como controles antes de ensayar otro banco.
La proximidad de dos raíces no demuestra identidad física.
