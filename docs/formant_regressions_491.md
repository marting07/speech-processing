# 4.9.1: por qué retrocede F3 con entradas de −12 dB

**Las cuatro variantes de banco y selector superan a su control Burg en
aciertos de F3 después de la programación dinámica (DP), pero terminan
por debajo tras el suavizado.** El suavizado mejora cada trayectoria en
términos netos. Lo que cambia es cuánto recupera y cuánto pierde. El caso
más claro es LPC-B con D: llega a DP con 43 aciertos adicionales, pero
recupera 43 menos y pierde 40 más que Burg al suavizar. Termina con 40
aciertos menos. No se cambió ningún parámetro.

## Panel

[Protocolo previo](formant_regressions_protocol_491.md) · [Resultados originales](formant_robust_49.md).
Sólo la entrada débil de /i/ sintética: 24 configuraciones × 20 réplicas
de ruido × 6 ventanas de transición = 2.880 observaciones por comparación.
El ruido es el de 4.8.13, calibrado a 10 dB en la fuente de 0 dB, no
reajustado a −12. Se analiza la mezcla completa, sin referencia en la
inferencia. No se evalúa la rama 0 dB. Se cotejaron los 17.280 registros
de Burg, LPC-B y LPC-C bajo 4.5 y D con 4.9, incluidas decisiones y semillas.

La unidad es configuración, réplica y trama. Se compara cada banco nuevo
contra Burg con el mismo selector. Los cuatro contrastes reutilizan las
mismas señales; no se suman como muestras independientes. Se conserva la
tolerancia de ±100 Hz inclusive. Los huecos no aciertan. Los resultados
son de F3, no del acierto simultáneo de los tres formantes ni de palabras.

## Dónde cambia el saldo

A = existe una terna admisible con F3 correcta, sin exigir acierto en F1
o F2. L = selección local de Consensus, P = selección de DP, F = estimación
final. Δ es la diferencia de aciertos **variante menos Burg** en las mismas
observaciones. Cada columna de la primera tabla es un saldo acumulado, no
se suman las columnas.

| Selector | Banco | ΔA | ΔL | ΔP | Tras filtro hacia delante | ΔF | Ganancias / pérdidas finales |
|---|---|---:|---:|---:|---:|---:|---:|
| 4.5 | LPC-B | +212 | −4 | +18 | +17 | −26 | 234 / 260 |
| 4.5 | LPC-C | +170 | −8 | +8 | −8 | −37 | 223 / 260 |
| D | LPC-B | +212 | +6 | +43 | +8 | −40 | 229 / 269 |
| D | LPC-C | +170 | −12 | +29 | −18 | −36 | 242 / 278 |

Para obtener términos **aditivos** se calcula, por observación,
ΔF = ΔA + Δ(L−A) + Δ(P−L) + Δ(F−P). Por ejemplo, el término local de
−216 indica 216 oportunidades correctas más que no se seleccionaron,
no que se perdieran 216 aciertos finales. Es contabilidad, no una
intervención que mantenga fijos los otros pasos.

| Selector | Banco | Disponibilidad | Selección local | DP | Suavizado | Suma |
|---|---|---:|---:|---:|---:|---:|
| 4.5 | LPC-B | +212 | −216 | +22 | −44 | −26 |
| 4.5 | LPC-C | +170 | −178 | +16 | −45 | −37 |
| D | LPC-B | +212 | −206 | +37 | −83 | −40 |
| D | LPC-C | +170 | −182 | +41 | −65 | −36 |

## Recuperaciones y pérdidas

Cada celda de transición cuenta **fallo → acierto / acierto → fallo**
dentro de la misma trayectoria. La columna DP a final compara directamente
los extremos. Las dos siguientes desglosan la pasada hacia delante y la
corrección hacia atrás. Sus saldos se suman, sus conteos brutos no: una
trama puede cambiar dos veces. La protección final de la terna no se
activó en ninguna ventana evaluada.

| Selector | Banco | Local a DP | DP a final | DP a filtro | Filtro a suavizado | Aciertos finales |
|---|---|---:|---:|---:|---:|---:|
| 4.5 | Burg | 174 / 128 | 209 / 120 | 121 / 98 | 145 / 79 | 556 |
| 4.5 | LPC-B | 181 / 113 | 197 / 152 | 140 / 118 | 135 / 112 | 530 |
| 4.5 | LPC-C | 177 / 115 | 179 / 135 | 119 / 112 | 140 / 103 | 519 |
| D | Burg | 179 / 151 | 209 / 118 | 129 / 95 | 142 / 85 | 546 |
| D | LPC-B | 210 / 145 | 166 / 158 | 130 / 131 | 133 / 124 | 506 |
| D | LPC-C | 209 / 140 | 165 / 139 | 104 / 117 | 142 / 103 | 510 |

Una pérdida final implica que Burg acierta y la variante no. No significa
necesariamente que la variante acertara en DP y luego fallara. Cada
columna siguiente describe la pareja de aciertos DP (Burg, variante).

| Selector y banco | 00: sólo Burg recupera | 10: persiste ventaja de Burg | 11: sólo variante pierde | 01: se invierte la ventaja | Total |
|---|---:|---:|---:|---:|---:|
| 4.5 LPC-B | 115 | 103 | 37 | 5 | 260 |
| 4.5 LPC-C | 108 | 111 | 35 | 6 | 260 |
| D LPC-B | 120 | 107 | 39 | 3 | 269 |
| D LPC-C | 116 | 124 | 34 | 4 | 278 |

## Disponibilidad de candidatos

Ahora los bits indican **disponibilidad**, no acierto de DP. En cada
celda: saldo final (ganancias / pérdidas) por grupo. Los tamaños de
00, 01, 10 y 11 son 1.499, 362, 150 y 869 con LPC-B; 1.489, 372, 202
y 817 con LPC-C. Las decisiones de los selectores no cambian el banco.

| Selector y banco | 00: ninguno | 01: aparece | 10: desaparece | 11: ambos |
|---|---:|---:|---:|---:|
| 4.5 LPC-B | −24 (63/87) | +44 (54/10) | −30 (5/35) | −16 (112/128) |
| 4.5 LPC-C | −29 (49/78) | +48 (62/14) | −40 (7/47) | −16 (105/121) |
| D LPC-B | −49 (43/92) | +50 (61/11) | −31 (6/37) | −10 (119/129) |
| D LPC-C | −34 (46/80) | +55 (72/17) | −45 (10/55) | −12 (114/126) |

En 01, el acierto local de la variante es 56/362 y 70/362 para LPC-B
(4.5 y D); 68/372 y 80/372 para LPC-C. Hay más alternativas acertadas,
pero la selección local usa pocas de ellas. En 11, donde ambos tienen
alguna opción, el saldo local es −30, −32, −37 y −49 en el orden de la
tabla. DP reduce ese déficit a −8, −22, +2 y −11 respectivamente.

**En 00, por definición, ninguno puede acertar en local ni en DP.**
Los aciertos finales sólo pueden proceder del suavizado. En LPC-B con D
los dos filtros hacia delante consiguen 74 aciertos. Tras la corrección
hacia atrás Burg llega a 131 y LPC-B a 82. En este grupo todo el saldo
de −49 aparece en esa corrección; no implica que las trayectorias previas
sean iguales. En las otras tres comparaciones el saldo de la pasada hacia
delante en 00 es +7, −12 y −21 para 4.5/B, 4.5/C y D/C.

## Mediciones que recibe Kalman

Se reconstruyeron los anchos de los polos elegidos por DP, los intervalos
completos entre huecos o saltos de más de 350 Hz en cualquier formante,
la pasada hacia delante y la corrección hacia atrás. La salida protegida
coincide con la trayectoria original. Los intervalos pueden incluir
ventanas posteriores a la transición.

En 00, restringiendo sólo para este análisis continuo a los casos donde
ambos bancos producen una terna, las medianas son:

| Selector y banco | n | Error absoluto DP en Hz, Burg → nuevo | Ancho F3 en Hz, Burg → nuevo | Tramas futuras, Burg → nuevo |
|---|---:|---:|---:|---:|
| 4.5 LPC-B | 1.456 | 387,7 → 382,0 | 392,1 → 254,6 | 2 → 2 |
| 4.5 LPC-C | 1.445 | 387,0 → 383,5 | 393,6 → 247,2 | 2 → 2 |
| D LPC-B | 1.456 | 387,7 → 387,5 | 398,4 → 269,9 | 2 → 2 |
| D LPC-C | 1.445 | 386,4 → 381,0 | 399,3 → 266,3 | 2 → 2 |

Kalman usa R = limitar((ancho/5)², 100, 14.400). Un polo más estrecho
puede recibir más peso aun cuando esté lejos de la referencia. Estos datos
no aíslan el efecto de R: también cambiaron frecuencias, cortes y vecinos.

En las 92 pérdidas de D/LPC-B en 00, la variante llega a DP más lejos
de F3 en 76. La mediana del error pasa de 187,7 a 285,7 Hz y la de
ventanas futuras de 5 a 3. En las 41 ganancias con ambas ternas presentes
(de 43 ganancias), la dirección cambia: 282,9 a 172,3 Hz y 2 a 5 ventanas
futuras. Condicionar al resultado exagera diferencias; no generalizar esos
valores a todo 00. En las 20 réplicas agregadas el saldo final global de
D/LPC-B es negativo en 11, positivo en 8 y nulo en 1.

**Próximo control:** en 00 con detección común, mantener fijas las
frecuencias DP, los cortes, F1 y F2 de cada ruta. Intercambiar sólo los
anchos de F3 en las ventanas compartidas, en ambos sentidos, y comparar
el cambio de error y las recuperaciones hacia delante y hacia atrás.
Es una prueba diagnóstica propuesta, no un cambio del seguidor. Las
ventanas se solapan y los resultados no se extrapolan a habla real.

## Reproducción

Desde la raíz, con rutas de salida inexistentes:

```sh
set -eu
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -q
for n in 6 5; do
  dir="trained_models/replay491_$n"
  .venv/bin/python -B scripts/audit_f3_regressions.py "$dir" --workers "$n"
  for f in frames summary flows patterns; do
    cmp "$dir/$f.csv" "docs/formant_regressions_${f}_491.csv"
  done
done
```

- [Tramas](formant_regressions_frames_491.csv): 11.520 comparaciones.
  base = Burg, new = variante. group es el par de disponibilidad y
  dp_pair el de aciertos DP. Los campos continuos faltantes son vacíos.
  nearest_error se calcula entre polos elegibles para F3, no todas las raíces.
- [Resumen](formant_regressions_summary_491.csv): saldos y cambios por
  etapa, grupo, posición, configuración y réplica. Los factores se solapan.
- [Flujos](formant_regressions_flows_491.csv): cambios dentro de cada
  trayectoria. Las cuentas dp_00 a dp_11 son pareadas y se repiten en
  ambas filas de side; no sumarlas. En event, gain y loss se refieren
  al resultado final de la variante frente a Burg.
- [Patrones](formant_regressions_patterns_491.csv): frecuencias de las
  secuencias binarias A,L,P,F y P,filtro,corrección,final. Leer como texto
  para preservar los ceros iniciales.
