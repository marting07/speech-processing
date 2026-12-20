# 4.9.8: sensibilidad de F3 al primer cuarto de la amplitud de ruido

**La caída más pronunciada se concentra entre el 3,125 % y el 9,375 %
en el contraste interno.** El máximo de pérdida neta ocurre un paso
antes en LPC-B que en LPC-C. El desplazamiento fuera de la banda de F3
precede al exceso de ancho con más frecuencia que el orden inverso. Reducir
el paso aclara parte de la secuencia, pero también revela interrupciones
que no se observaban con pasos de 12,5 %.

## Qué se mantuvo fijo

[Protocolo previo](formant_zoom_protocol_498.md) · [Barrido anterior](formant_ramp_497.md).
Se analizaron las mismas 24 señales sintéticas de /i/ y sus 20 realizaciones
de ruido. Para k de 0 a 8 se usó limpia + (k/32) × ruido. La limpia conserva
la rampa de entrada desde −12 dB; el ruido de referencia es el calibrado
sobre la fuente de 0 dB en 4.9.6, sin reajustarlo. Estos porcentajes miden
amplitud, no potencia, SNR ni tiempo. Cada nivel se analiza de nuevo sobre
la señal completa. LPC-B, LPC-C, 4.5 y D siguen congelados.

Se conservaron las seis tramas 8–13 y las particiones por configuración:
16 de exploración (longitudes relativas 0,9 y 1,1; 1.920 observaciones por
banco) y 8 de contraste (1,0; 960 por banco). Son datos de desarrollo ya
examinados. Los 960 casos provienen de 48 centros limpios repetidos con
20 realizaciones. Los pasos comparten ruido y las ventanas se solapan.
No se midió precisión de reconocimiento en voz real.

## Cobertura multiorden

Un centro está cubierto si hay al menos un candidato admitido a ±100 Hz
de la F3 de referencia en los órdenes 6, 8, 10 o 12. No tiene que ser el
mismo polo de un nivel al siguiente. P/G son pérdidas y ganancias respecto
del nivel anterior. La pérdida neta es P menos G.

| Amplitud | B: cubiertos / 960 | B: P/G | B: neta | C: cubiertos / 960 | C: P/G | C: neta |
|---|---:|---:|---:|---:|---:|---:|
| 0 % | 960 | 0/0 | 0 | 960 | 0/0 | 0 |
| 3,125 % | 933 | 27/0 | 27 | 937 | 23/0 | 23 |
| 6,25 % | 836 | 103/6 | **97** | 839 | 99/1 | 98 |
| 9,375 % | 750 | 100/14 | 86 | 733 | 109/3 | **106** |
| 12,5 % | 662 | 101/13 | 88 | 647 | 96/10 | 86 |
| 15,625 % | 596 | 76/10 | 66 | 588 | 71/12 | 59 |
| 18,75 % | 557 | 60/21 | 39 | 537 | 69/18 | 51 |
| 21,875 % | 527 | 49/19 | 30 | 500 | 51/14 | 37 |
| 25 % | 504 | 41/18 | 23 | 486 | 37/23 | 14 |

En exploración el máximo fue de 3,125 % a 6,25 % en los dos bancos:
235 y 234 pérdidas netas de 1.920. En contraste el intervalo de máximo
agregado de B fue también máximo en 5/8 configuraciones (dos empates);
el de C en 3/8. No hay un umbral único por configuración. A 25 %, de
los 504 y 486 centros cubiertos sólo 436 y 425, respectivamente, tuvieron
cobertura en todos los niveles. El resto la recuperó después de perderla.

## Primer cruce

Se siguió el candidato limpio admitido más próximo al objetivo sin empates.
Cada enlace exige vecindad recíproca única en frecuencia entre todos los
polos complejos estables consecutivos del mismo orden, sin usar el objetivo
para elegir destino. No se reconecta una ruta rota. «Frecuencia» es salir
de ±100 Hz del objetivo; «ancho» es exceder 600 Hz. «Mismo paso» no implica
simultaneidad física. «Censura» indica interrupción sin cruce observado,
y «ninguno» requiere llegar al 25 %. Las cinco categorías suman las anclas.

| Banco/orden | Anclas | Frecuencia primero | Ancho primero | Mismo paso | Ninguno | Censura |
|---|---:|---:|---:|---:|---:|---:|
| B/6 | 960 | 569 | 13 | 265 | 37 | 76 |
| B/8 | 960 | 437 | 185 | 147 | 183 | 8 |
| B/10 | 960 | 543 | 68 | 50 | 283 | 16 |
| B/12 | 900 | 502 | 48 | 16 | 248 | 86 |
| C/6 | 820 | 498 | 26 | 212 | 45 | 39 |
| C/8 | 860 | 307 | 195 | 172 | 175 | 11 |
| C/10 | 960 | 451 | 105 | 107 | 266 | 31 |
| C/12 | 920 | 444 | 72 | 50 | 299 | 55 |

Ya al 3,125 % hay 68 salidas de banda en B/12 y 30 en C/12. En cambio,
los movimientos mayores de 100 Hz respecto del **polo limpio** son 43
de 858 enlaces y 32 de 903. El punto de partida no tiene por qué coincidir
con el objetivo. No se puede fechar el inicio exacto dentro del intervalo
0–3,125 %. La primera pérdida de admisión tampoco equivale necesariamente
a uno de estos cruces: siguen vigentes los demás filtros del banco.

## Comparación justa por orden

Sólo centros con ancla en los cuatro órdenes de cada banco. Se indica el
número de polos seguidos válidos en el nivel final y el que nunca dejó de
ser válido durante el barrido fino. Una ruta interrumpida no aporta un
éxito, pero tampoco se atribuye automáticamente a un error de frecuencia.

| Orden | B válidos al final / 900 | B continuos / 900 | C válidos al final / 780 | C continuos / 780 |
|---|---:|---:|---:|---:|
| 6 | 41 | 37 | 46 | 45 |
| 8 | 237 | 180 | 225 | 173 |
| 10 | 325 | **281** | 294 | 258 |
| 12 | 312 | 202 | 309 | **288** |

En exploración también destaca 10 en B (563/1.820 continuos frente a
501 de orden 12) y 12 en C (608/1.540 frente a 586 de orden 10). No es
una recomendación de eliminar órdenes. Por ejemplo, en el panel completo
B/10 ofrece 352 candidatos y B/12 ofrece 365 al 25 %, frente a 504 de la
unión. Disponibilidad de algún candidato y continuidad del polo de partida
son propiedades distintas.

## ¿Qué resolvió la cuadrícula fina?

Comparación contra la cuadrícula de 4.9.7 truncada al 25 %. «Recuperadas»
cuenta rutas que antes terminaban por ambigüedad y ahora llegan al nivel;
«nuevas» es la situación inversa. El cambio de primer cruce incluye cambios
entre las categorías frecuencia, ancho, mismo paso y ninguno, sólo donde
ambas rutas llegaron al 25 %. Los dos últimos cocientes comparan con pasos
de 12,5 % y 6,25 % respectivamente, con denominadores propios.

| Banco/orden | Ambiguas originales | Recuperadas | Nuevas | Cambios vs. 12,5 % | Cambios vs. 6,25 % |
|---|---:|---:|---:|---:|---:|
| B/6 | 172 | 27 | 53 | 165/735 | 84/738 |
| B/8 | 63 | 34 | 38 | 220/859 | 105/871 |
| B/10 | 75 | 53 | 44 | 108/841 | 41/857 |
| B/12 | 124 | 71 | 91 | 63/685 | 33/719 |
| C/6 | 135 | 37 | 12 | 153/673 | 86/679 |
| C/8 | 46 | 22 | 33 | 221/781 | 96/777 |
| C/10 | 84 | 57 | 40 | 150/836 | 58/859 |
| C/12 | 107 | 64 | 56 | 71/757 | 41/784 |

La sensibilidad disminuye al comparar pasos más próximos, pero no se
elimina. En B/12, por ejemplo, al 12,5 % se recuperan 59 de 91 rutas
antes ambiguas y se interrumpen 70 antes completas. Al 25 % quedan
144 ambiguas (124 − 71 + 91). De las 685 completas en ambas cuadrículas
extremas, 26 llegan a polos distintos. Incluso con el mismo destino, 54
de 659 cambian la categoría del primer cruce. No hay una etiqueta de
identidad física verificable para esas correspondencias.

## Reproducción

- [Trayectorias](formant_zoom_paths_498.csv): 23.040 filas, una por centro,
  realización, banco y orden. `fine`, `middle` y `original` son pasos 1, 2 y
  4 en unidades de 3,125 %. Campos de cruce y ruptura expresados en k.
  `state` es cobertura del orden, `hz`, `bw` y `valid` describen el polo del
  barrido fino. Un valor ausente no es cero.
- [Curvas](formant_zoom_curves_498.csv) y [configuraciones](formant_zoom_configs_498.csv):
  `always_available` cuenta cobertura continua por cualquier candidato;
  `continuous` exige mantener el enlace y la admisión de la misma raíz.
- [Cruces](formant_zoom_summary_498.csv) y [concordancia](formant_zoom_agreement_498.csv):
  `panel` incluye todos los centros, `common` sólo los de cuatro anclas.
  `step=4` evalúa el prefijo al 12,5 %, sin penalizar rupturas posteriores;
  `step=8` evalúa el extremo al 25 %.

Se verificó el prefijo de cada trayectoria archivada y la cobertura de las
tres amplitudes comunes de 4.9.7. Se recalcularon los primeros cruces y
los recuentos multiorden desde las filas individuales. Dos ejecuciones
con distinto número de procesos produjeron archivos idénticos byte a byte.
Desde la raíz, con el entorno existente y directorios nuevos:

```sh
set -eu
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -q
for n in 6 5; do
  dir="trained_models/replay498_$n"
  .venv/bin/python -B scripts/audit_f3_zoom.py "$dir" --workers "$n"
  for f in paths curves summary agreement configs; do
    cmp "$dir/$f.csv" "docs/formant_zoom_${f}_498.csv"
  done
done
```

**Decisión sugerida:** cerrar el barrido diagnóstico. Para evaluar nuevos
estimadores robustos, priorizar disponibilidad de F3 y acierto final en
los mismos centros, incluyendo controles limpios y los niveles de 3,125 %
a 12,5 %. Mantener la continuidad geométrica como diagnóstico secundario,
no como sustituto de la exactitud ni como criterio para cambiar Kalman.
