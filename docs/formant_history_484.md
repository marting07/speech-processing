# 4.8.4: cuándo ayuda conservar el historial de F2

**Mantener los reinicios compartidos.** En el panel completo, cuando
sólo se amplía el pasado, F2 suma 9 aciertos netos en 4.5 y 13 en D,
pero la terna pierde 2 y 1 respectivamente. Cuando sólo se amplía el
futuro, F2 pierde 52 y 38. En las transiciones de /i/ a 10 dB incluso
ampliar sólo el pasado da saldo negativo. No hay fundamento para
sustituir los cortes con un umbral sobre la innovación.

## Qué se midió

Se conservan 4.5 y D, sus polos, asignaciones DP, anchos de banda,
Kalman y umbral estricto de 350 Hz. Sólo se analiza la decisión de
reiniciar F2 cuando salta **exclusivamente F3**. Cada ruta se compara
con sus propios cortes compartidos. Ninguna usa la frecuencia verdadera
para inferir. Son resultados de formantes, no de reconocimiento de palabras.

- **Contraste simultáneo** de [4.8.3](formant_cuts_483.md): omitir todos
  esos reinicios de F2 (spare_f2). Cada trama se cuenta una sola vez por
  ruta. Se comparan inicio y fin del intervalo que alimenta al suavizador.
- **Contraste aislado**: omitir sólo un reinicio de F2 cada vez. Conservar
  los otros cortes y la guarda conjunta. La primera trama a la derecha es
  el borde. Tramas a su izquierda reciben futuro adicional; las de la derecha,
  incluido el borde, reciben pasado adicional. Una trama puede entrar en
  varias intervenciones; no se suman para estimar el contraste simultáneo.

El panel de 720 señales sintéticas incluye 240 configuraciones en limpio,
20 y 10 dB. Se puntúan 6 tramas de transición y 14 estables por onda.
Por ruta son 14.400 tramas, 14.292 detecciones y 108 omisiones comunes,
contadas como fallos sin MAE. Acierto: error absoluto ≤100 Hz en F2
o en los tres formantes simultáneamente, según la columna.

## 1. Cambiar todos los cortes exclusivos de F3

| Ruta | Contexto añadido | Tramas | F2 gana / pierde | Terna gana / pierde | Cambio MAE F2 (Hz) |
|---|---|---:|---:|---:|---:|
| 4.5 | Pasado | 3.734 | 45 / 36 | 9 / 11 | −1,13 |
| 4.5 | Futuro | 1.775 | 48 / 100 | 7 / 26 | +3,68 |
| 4.5 | Ambos | 1.264 | 37 / 21 | 14 / 3 | −1,12 |
| D | Pasado | 3.590 | 42 / 29 | 10 / 11 | −1,28 |
| D | Futuro | 1.733 | 47 / 85 | 6 / 25 | +3,59 |
| D | Ambos | 997 | 27 / 13 | 10 / 0 | +0,37 |

En las otras 7.519 detecciones de 4.5 y 7.972 de D no cambia el contexto
ni el acierto. En conjunto, F2 gana 130 y pierde 157 en 4.5; gana 116 y
pierde 127 en D. La terna pierde 10 netas por ruta. Los grupos corresponden
a señales y tramas distintas, no son alternativas intercambiables.

### Transiciones de /i/ a 10 dB

48 configuraciones, 288 tramas y 287 detecciones por ruta. No se excluyen
los casos estables en acierto o fallo. Cada pareja es ganancias / pérdidas.

| Ruta | Contexto | Tramas | F2 filtrado | F2 final | Terna final |
|---|---|---:|---:|---:|---:|
| 4.5 | Pasado | 49 | 1 / 4 | 2 / 4 | 0 / 1 |
| 4.5 | Futuro | 57 | 0 / 0 | 1 / 7 | 0 / 2 |
| 4.5 | Ambos | 19 | 0 / 1 | 3 / 1 | 1 / 0 |
| D | Pasado | 39 | 1 / 4 | 2 / 4 | 0 / 1 |
| D | Futuro | 61 | 0 / 0 | 3 / 6 | 0 / 4 |
| D | Ambos | 7 | 0 / 0 | 0 / 0 | 0 / 0 |

En 4.5, F2 pasa de 68 a 62 aciertos: 6 ganancias, 12 pérdidas,
56 aciertos y 213 fallos comunes entre detecciones. En D pasa de 60
a 55: 5 ganancias, 10 pérdidas, 50 aciertos y 222 fallos comunes.
La terna pasa de 15 a 13 y de 13 a 8, respectivamente.

**Antes del salto**, el filtrado es idéntico. La corrección hacia atrás
explica por completo 7 de las 12 pérdidas de F2 en 4.5 y 6 de 10 en D;
la guarda no aportó diferencias en este subconjunto. El MAE de F2 en las
287 detecciones, desde la medición DP hasta las salidas compartida y
con historial, es 392,59 → 405,44 → 407,58 Hz en 4.5 y
402,77 → 417,85 → 420,78 Hz en D. El error ya es grande en la medición;
un reinicio por sí solo no resuelve este problema.

## 2. Un solo corte a la vez

En el borde, si se reinicia, el estado filtrado es la medición DP y
la velocidad inicial es cero: no existe innovación. Si se conserva
el historial, la predicción p usa posición y velocidad previas. Con
medición m y ancho B:

- R = clip((B/5)², 100, 14400); S = P⁻[0,0] + R.
- Innovación ν = m − p; ganancia K = P⁻[0,0]/S; filtrado = p + Kν.
- z = |ν|/√S mide discrepancia normalizada, no probabilidad de acierto.
- F2 final = filtrado + corrección hacia atrás + ajuste de guarda.
  La diferencia de correcciones depende también del estado filtrado.
  Se verifican las sumas con tolerancia absoluta 1e−8 Hz.

| Ruta | Bordes puntuados | F2 filtrado gana / pierde | F2 final gana / pierde | Ambos aciertan / fallan al final |
|---|---:|---:|---:|---:|
| 4.5, panel | 654 | 27 / 54 | 48 / 18 | 409 / 179 |
| D, panel | 571 | 21 / 48 | 40 / 15 | 357 / 159 |
| 4.5, /i/ 10 dB transición | 25 | 1 / 1 | 2 / 2 | 2 / 19 |
| D, /i/ 10 dB transición | 17 | 1 / 1 | 2 / 2 | 0 / 13 |

En el panel, el saldo de F2 en la primera trama pasa de −27 al filtrar
en ambas rutas a +30 y +25 tras suavizar. Pero si se incluyen todas las
tramas puntuadas a la derecha el saldo baja a +10 en 4.998 pares
corte-trama y +9 en 4.587. A la izquierda es −61 en 3.039 y −38 en
2.730. Estos pares incluyen cortes fuera de la región si sus intervalos
llegan hasta ella. Evaluar sólo la primera trama daría una imagen parcial.

### ¿Se puede decidir con la innovación?

| z al cruzar el borde | 4.5: bordes | 4.5: F2 gana / pierde | D: bordes | D: F2 gana / pierde |
|---|---:|---:|---:|---:|
| ≤1 | 426 | 16 / 2 | 373 | 12 / 3 |
| >1 y ≤2 | 119 | 7 / 5 | 112 | 7 / 3 |
| >2 | 109 | 25 / 11 | 86 | 21 / 9 |

La tabla mide el resultado final en el borde, no el filtrado. Con z > 2,
el filtrado de 4.5 gana 7 y pierde 40; en D gana 6 y pierde 31. El
suavizado cambia el balance. En /i/ a 10 dB con z ≤ 1, ninguna de las
13 intervenciones de 4.5 ni de las 8 de D cambia el acierto en el borde:
11 y 8 son fallos comunes. Poca innovación puede significar que la
predicción y la medición concuerdan en una frecuencia equivocada.

### Dos ejemplos de /i/ a 10 dB, ruta 4.5

- **Configuración 103, trama 11.** F3 salta +418,17 Hz. F2 verdadera
  2298,17 Hz, medición 2348,69, predicción 2126,68, innovación +222,01,
  z = 2,86 y K = 0,390. Con historial se filtra a 2213,35 y se suaviza
  a 2298,68, frente a 2416,92 con reinicio. Se recupera F2 pero no la
  terna. En las tramas 8 y 9 la corrección adicional de +110,69 y
  +127,04 Hz rompe dos aciertos conjuntos.
- **Configuración 128, trama 13.** F2 verdadera 2377,30 Hz, medición
  2383,61, predicción 2576,47, innovación −192,87 y z = 2,16. El historial
  eleva la salida filtrada en 131,85 Hz. La corrección hacia atrás compensa
  94,88 Hz, insuficientes: la salida pasa de 2473,44 a 2510,41 Hz y se
  pierde la terna. Misma banda de z, resultado opuesto.

**Próximo contraste:** evaluar una política asimétrica experimental que
conserve la información anterior para estimar F2 desde el salto, sin
permitir que la pasada hacia atrás reescriba el segmento previo. Medir
todo el panel, incluyendo guardas, saltos y MAE. No se ha probado aquí;
el grupo con sólo pasado tampoco mejora la terna en saldo. No adoptar
una nueva política a partir de ventanas solapadas de desarrollo.

## Reproducción

[Protocolo](formant_history_protocol_484.md) · [Manifiesto 4.8.3](formant_cuts_483.sha256) ·
[Diagnóstico](../signal_lab/formant_history.py) · [Evaluador](../scripts/audit_formant_history.py) ·
[Resumen por banda](../scripts/summarize_history_edges.py) · [Pruebas](../tests/test_formant_history.py).

Desde la raíz, con rutas nuevas:

```sh
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests
for dir in trained_models/replay484 trained_models/repeat484; do
  .venv/bin/python -B scripts/audit_formant_history.py "$dir"
  .venv/bin/python -B scripts/summarize_history_edges.py "$dir/edges.csv" "$dir/bands.csv"
  (cd "$dir" && shasum -a 256 -c ../../docs/formant_history_outputs_484.sha256)
  for f in frames edges; do
    awk -F, 'NR==1 || ($3=="i" && $4==10 && $5=="transition")' "$dir/$f.csv" |
      cmp - "docs/formant_history_${f}_i10_484.csv"
  done
  for f in summary bands; do cmp "$dir/$f.csv" "docs/formant_history_${f}_484.csv"; done
done
diff -qr trained_models/replay484 trained_models/repeat484
```

Dos ejecuciones idénticas y 498 pruebas aprobadas. Se cotejaron las 1.840
filas de 4.8.3. [Huellas de las trazas completas](formant_history_outputs_484.sha256)
para verificar la regeneración sin versionar los archivos grandes.

- [Resumen](formant_history_summary_484.csv): 749 grupos no vacíos.
  Contexto all incluye none y missing; voiced agrupa transición y parte
  estable. Los campos mean_abs de DP y finales son MAE; los de diferencias
  son magnitudes medias, no sumandos.
- [Tramas de /i/](formant_history_frames_i10_484.csv): 232 filas con
  contexto ampliado de 13.093 en todo el panel. Intervalos [start, stop),
  índices desde cero. Los campos vacíos corresponden a reinicios.
- [Cortes de /i/](formant_history_edges_i10_484.csv): 97 filas de
  3.130 en el panel, una por corte, lado y región alcanzada. El historial
  mide edge − start tramas. Sólo hay resultado de borde en su propia región.
- [Bandas](formant_history_bands_484.csv): 32 grupos. cuts cuenta bordes
  distintos que alcanzan el lado, frame_pairs los pares corte-trama y
  border_n únicamente primeras tramas derechas puntuadas.
