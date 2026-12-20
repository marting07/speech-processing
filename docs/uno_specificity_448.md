# 4.4.8: ¿la caída de 500 a 1.000 Hz identifica /u/→/n/?

**No.** En el segundo panel la caída se repitió en 6 de 7 «uno», pero
también en los 12 «canción» y los 7 «dos» evaluables. Exigir además una
caída de la proporción de potencia no eliminó esos falsos positivos.
No se incorporó esta regla al selector ni se modificó E.

[Protocolo previo](vowels_protocol_448.md) · [Cobertura](uno_specificity_coverage_448.csv) ·
[Signos por clip, agregados](uno_specificity_signs_448.csv) ·
[Medianas y controles](uno_specificity_metrics_448.csv)

## Diseño y cobertura

Se reprodujo [4.4.7](uno_bands_447.md). Ese panel motivó la hipótesis y
no se considera una réplica. Para el segundo panel, dos agentes de IA
leyeron de forma independiente nueve láminas anónimas sin predicciones
ni marcas anteriores, siguiendo la [guía](vowels_reader_448.md).
Marcaron 26 y 27 de 36 consonantes; las demás quedaron dudosas. Las
lecturas se sellaron antes de medir. No son anotaciones humanas.

Se conservaron las vocales de 4.3.8. Cada región requiere intersección de
lectores con IoU ≥ 0,5. En «uno» hubo 8 vocales y 7 consonantes con
consenso; en «canción», 12 y 12; en «dos», 12 y 7. Quedaron 7, 12 y 7
pares completos, respectivamente. No hubo que resolver solapamientos.
Los casos restantes no cuentan como negativos. Las voces del segundo
panel son distintas de las del primero, pero ambos son de desarrollo y
el segundo ya se había estudiado con otros objetivos.

## Resultado principal

El [cálculo](../signal_lab/uno_specificity.py) compara la última ventana
completa del origen con la primera del destino. A 8 kHz se retira la media,
se aplica Hamming y se suman las potencias de los bins 16 a 31 de la FFT
de 256 puntos **antes** de calcular 10 log10(destino/origen).
La cuota divide la potencia de banda entre la suma de los bins 0 a 127.
La regla exige signo negativo en **las tres duraciones del mismo clip**.
Las medianas en dB usan la misma intersección de clips en cada fila.

| Panel y transición | 10 ms | 15 ms | 20 ms | Caída en dB en las tres | También en cuota |
|---|---:|---:|---:|---:|---:|
| Segundo: «uno», /u/→/n/ | −11,72 | −12,62 | −13,01 | 6/7 | 6/7 |
| Segundo: «canción», /a/→/n/ | −11,29 | −14,06 | −13,63 | 12/12 | 12/12 |
| Segundo: «dos», /o/→/s/ | −13,44 | −17,16 | −18,95 | 7/7 | 7/7 |
| Inicial: «uno», /u/→/n/ | −6,50 | −8,50 | −8,72 | 18/21 | 17/21 |
| Inicial: «uno», /n/→/o/ | +12,18 | +13,27 | +13,97 | 0/23 | 0/23 |

Si se usara la caída para identificar /u/→/n/, la especificidad observada
sería 0/12 frente a /a/→/n/ y 0/7 frente a /o/→/s/. No se deben combinar
esos denominadores con la transición de sentido contrario del primer panel.
Las lecturas individuales del segundo panel dieron 7/7 y 6/7 para «uno»,
12/12 y 11/12 para «canción», 7/7 y 7/7 para «dos». Las hojas no aportan
nuevos hablantes. La banda no distingue la vocal de origen ni demuestra
que el destino sea nasal. Las etiquetas delimitan los extremos; no se
está localizando automáticamente la frontera.

## Controles internos

En «uno» del segundo panel, la regla de las tres duraciones se cumple
también en 3/6 pares contiguos dentro de /u/ y 1/5 dentro de /n/. Frente a
la ventana contigua interior de /u/ del mismo clip, la diferencia de dB
de la transición fue más negativa en 7/7, 6/6 y 5/5 pares a 10, 15 y 20 ms.
No es una comparación con igual distancia temporal.

Al exigir la misma separación de centros que en la transición, solo
caben 3, 3 y 0 controles de /u/ y 3, 2 y 1 de /n/ respectivamente.
No se puede atribuir una diferencia a la frontera con estos controles
escasos. No hace falta ajustar otro umbral sobre los mismos datos para
concluir que el signo solo no es específico.

En los CSV, source y target corresponden a la primera y segunda región.
Los controles matched conservan el hueco y adjacent no lo incluyen.
available usa cada duración por separado y common la intersección de las
tres para ese modo. paired requiere además transición válida en el mismo
clip; delta_db es la mediana de transición menos control. Cero clips
indica falta de soporte, no ausencia de efecto.

## Reproducción

Requiere los cierres locales y las dos hojas privadas originales.
El [preparador](../scripts/prepare_uno_specificity.py) generó las láminas
con la función de 4.3.7 y selló las dos hojas mediante --seal-readers.
El [auditor](../scripts/audit_uno_specificity.py) exige las huellas exactas
de láminas, guía, protocolo y lecturas. No volver a anotar para reproducir
este resultado. Usar directorios nuevos bajo la carpeta ignorada.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
PY=.venv/bin/python
D=trained_models/private_vowels_448
export MPLCONFIGDIR="$PWD/$D/mpl"
shasum -a 256 -c docs/vowels_e_441.sha256 "$D/rules.sha256"
"$PY" -B scripts/audit_uno_bands.py "$D/replay447"
diff -qr trained_models/private_vowels_447/final "$D/replay447"
"$PY" -B scripts/audit_uno_specificity.py "$D/blind" "$D/check_counts" --coverage-only
"$PY" -B scripts/audit_uno_specificity.py "$D/blind" "$D/check"
for name in coverage metrics signs; do
  cmp "$D/check/$name.csv" "docs/uno_specificity_${name}_448.csv"
done
"$PY" -B -m unittest discover -s tests -p test_uno_specificity.py
```
