# 4.7.1: ¿dónde pierde 4.5 los aciertos de F2 y F3?

**En ruido, investigar primero la disponibilidad de polos LPC.** Para
F3, en el 62,21 % de las pérdidas nuevas a 20 dB y el 62,07 % a 10 dB
no queda un candidato admitido a ±100 Hz. Para F2 de /u/ a 10 dB
esta proporción llega al 84,68 %. En cambio, en limpio el problema
observado se limita al suavizado en transiciones. No se cambió 4.5.

## Comparación pareada

Se siguió el [protocolo previo](formant_origins_protocol_471.md) sobre
los mismos 720 estímulos de [4.7](formant_controlled_47.md). Las 240
configuraciones aportan 4.800 tramas por nivel, 960 por vocal. Cada
trama se compara con la misma trama de su versión limpia. Una **pérdida
nueva** es un acierto final en limpio que pasa a fallo con ruido, incluida
la omisión. Los fallos que ya existían en limpio no entran en esa cifra.

| SNR | Rol | Aciertos limpios | Nuevas pérdidas | Fallos persistentes | Recuperaciones | Fallos finales |
|---|---|---:|---:|---:|---:|---:|
| 20 dB | F2 | 4.603 | 410 | 123 | 74 | 533 |
| 20 dB | F3 | 4.710 | 2.178 | 74 | 16 | 2.252 |
| 10 dB | F2 | 4.603 | 1.936 | 159 | 38 | 2.095 |
| 10 dB | F3 | 4.710 | 3.480 | 76 | 14 | 3.556 |

### Primera barrera en las pérdidas nuevas

Cada fila reparte sus pérdidas en seis grupos excluyentes. Las columnas
«sin polo» y «filtrado» suman la falta de candidato admitido. La primera
significa que no hay polo estable cercano en los órdenes 6, 8, 10 ni 12;
la segunda, que sí lo hay pero ninguno pasa los filtros.

| SNR | Vocal | Rol | Pérdidas | Sin periodicidad | Sin polo | Filtrado | Sin terna o rol | Asignación | Suavizado |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 20 | Todas | F2 | 410 | 0 | 47 | 37 | 15 | 133 | 178 |
| 20 | Todas | F3 | 2.178 | 2 | 742 | 613 | 1 | 616 | 204 |
| 10 | Todas | F2 | 1.936 | 17 | 946 | 248 | 17 | 551 | 157 |
| 10 | Todas | F3 | 3.480 | 45 | 1.285 | 875 | 40 | 999 | 236 |
| 20 | /u/ | F2 | 152 | 0 | 31 | 26 | 0 | 75 | 20 |
| 20 | /u/ | F3 | 772 | 2 | 266 | 260 | 1 | 212 | 31 |
| 20 | /o/ | F2 | 63 | 0 | 5 | 4 | 1 | 17 | 36 |
| 20 | /o/ | F3 | 731 | 0 | 273 | 187 | 0 | 204 | 67 |
| 10 | /u/ | F2 | 816 | 12 | 623 | 68 | 3 | 88 | 22 |
| 10 | /u/ | F3 | 864 | 28 | 312 | 228 | 32 | 239 | 25 |
| 10 | /o/ | F2 | 303 | 5 | 118 | 27 | 0 | 133 | 20 |
| 10 | /o/ | F3 | 838 | 17 | 257 | 271 | 3 | 239 | 51 |

- **F2 de /u/ a 10 dB:** se pierden 216 de 231 aciertos de transición
  y 600 de 672 estables. En la parte estable, 484 pérdidas no tienen
  polo estable cercano y 36 más se quedan sin él al filtrar. No basta
  con corregir la entrada de la vocal.
- **F2 de /o/ a 10 dB:** se pierden 153 de 253 en transición y 150 de
  672 estables. En estas últimas, 80 pérdidas admitían una asignación
  correcta, frente a 68 sin candidato admitido y 2 por suavizado.
- **F3 a 10 dB:** en la parte estable se pierden 609 de 672 en /u/ y
  583 de 672 en /o/. En /o/ merece atención el filtro: 271 de 838
  pérdidas totales tienen polo cercano antes del filtro, pero no después.
- **F2 a 20 dB:** la barrera más frecuente del conjunto es el suavizado
  (178 de 410), no la falta de polos. En /u/ predomina la asignación
  (75 de 152); en /o/, el suavizado (36 de 63).

## Trayectoria completa

Aciertos sobre 4.800 tramas por fila. «Viable» sólo exige que exista una
terna que acierte el rol en esa trama. No es una predicción. El mínimo
local y la programación dinámica (DP) son dos elecciones sobre las mismas
ternas; el suavizador recibe DP, no el mínimo local.

| SNR | Rol | Viable | Local | DP | Suavizado | Ganadas / perdidas al suavizar |
|---|---|---:|---:|---:|---:|---:|
| Limpio | F2 | 4.800 | 4.800 | 4.800 | 4.603 | 0 / 197 |
| Limpio | F3 | 4.800 | 4.800 | 4.800 | 4.710 | 0 / 90 |
| 20 | F2 | 4.641 | 4.153 | 4.454 | 4.267 | 41 / 228 |
| 20 | F3 | 3.084 | 2.048 | 2.312 | 2.548 | 449 / 213 |
| 10 | F2 | 3.330 | 2.186 | 2.659 | 2.705 | 219 / 173 |
| 10 | F3 | 2.224 | 896 | 1.100 | 1.244 | 385 / 241 |

En limpio las 197 pérdidas de F2 y las 90 de F3 se solapan: son 208
tramas distintas, todas de transición. En ruido el suavizado aporta un
saldo positivo a F3 (+236 y +144). Retirarlo globalmente no se justifica.

Para F2 **y** F3 en la misma terna hubo 4.800, 3.038 y 1.726 tramas
viables en limpio, 20 y 10 dB. No hubo casos con ambos roles viables
por separado e incompatibles entre sí. Tras suavizar, acertaron ambos en
4.592, 2.431 y 993 tramas. Son los recuentos upper100 de 4.7, no el
criterio de tres formantes ni una tasa de reconocimiento.

## Cómo se atribuyó cada fallo

1. [Reconstruir](../signal_lab/formant_origins.py) el banco Burg y las
   ternas desde la onda completa, sin referencia. Verificar candidatos,
   mínimo local, ruta DP, órdenes, anchos y huecos respecto de 4.5.
2. Sólo después, evaluar contra los centros de los polos sintéticos.
   Si DP acertaba pero la salida final falla, contar smooth_loss.
   Si había una terna válida para el rol pero DP falló, separar
   local_and_dp (ambas elecciones fallan) de dp_loss (el mínimo local
   acertaba). «Asignación» suma esos dos casos.
3. Si no era viable, distinguir nonperiodic, no_pole (parte imaginaria
   >1e−7 y módulo <1 para ser admisible como polo estable), range_bw
   (100 a 3.750 Hz y ancho de 10 a 600 Hz), support (máximo en ±180 Hz
   al menos a −45 dB del máximo de la trama), no_triple y blocked
   (ninguna terna con el rol adecuado y separación mínima de 180 Hz).
   No hubo pérdidas por support. No imputar ausencia de polo si la
   máscara impidió calcular LPC.
4. [Agregar](../scripts/audit_formant_origins.py) por nivel, vocal,
   región y rol. Las tablas de [etapas](formant_origins_stages_471.csv),
   [fallos finales](formant_origins_failures_471.csv) y
   [pérdidas nuevas](formant_origins_paired_471.csv) usan recuentos,
   excepto mae_hz, calculado sólo en detecciones. voiced suma transition
   y steady. No sumar los marginales con sus componentes.

Esta descomposición describe obstáculos, no causas físicas únicas.
Los polos son estimaciones de ventana, no los centros instantáneos del
generador. Las tramas se solapan y los niveles comparten realizaciones
de ruido. No se infiere rendimiento sobre voces reales. Siguiente paso:
inspeccionar por orden el desplazamiento y ancho de los polos cercanos
entre limpio y ruido, antes de cambiar filtros o costes de seguimiento.

## Reproducción

Desde la raíz, con directorios nuevos:

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -B -m unittest discover -s tests
.venv/bin/python -B scripts/audit_formant_origins.py trained_models/replay471
.venv/bin/python -B scripts/audit_formant_origins.py trained_models/repeat471
diff -qr trained_models/replay471 trained_models/repeat471
for f in stages failures paired; do
  cmp "trained_models/replay471/$f.csv" "docs/formant_origins_${f}_471.csv"
done
```

Las dos ejecuciones reprodujeron las 100 filas de 4.5 de las tres tablas
de 4.7 y generaron 342 filas idénticas. La cadena de [huellas](formant_controlled_47.sha256)
se comprueba antes y después de medir. Las [pruebas](../tests/test_formant_origins.py)
cubren las nueve categorías, el límite inclusivo, la viabilidad simultánea,
la paridad, la contabilidad pareada y el rechazo de salidas existentes.
