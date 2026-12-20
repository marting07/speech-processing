# 4.8.2: misma terna central, distinto contexto de suavizado

**Mantener 4.5 como referencia y D congelada.** En 65 de los 108 cambios
investigados varía la longitud del contexto. En 43 los límites son idénticos
y cambian observaciones del interior. Al restringir ambos métodos a su
intervalo común desaparecen 29 pérdidas y 18 ganancias, pero sólo en 18
de esas 29 pérdidas D recupera el acierto. No se justifica recortar todas
las trayectorias.

## Qué se comparó

De los 275 cambios conjuntos de [4.8.1](formant_tradeoffs_481.md), se
seleccionaron los 108 con los mismos índices DP, órdenes, frecuencias y
anchos de banda en la trama central. No son los 108 huecos comunes del
panel. En 51 de estas tramas la terna sin suavizar acertaba en ambos
métodos y en 57 fallaba en ambos. El resultado final exige los tres
formantes simultáneamente a no más de 100 Hz de su referencia.

| Resultado final de D frente a 4.5 | Sólo cambia inicio | Sólo fin | Ambos | Ninguno | Total |
|---|---:|---:|---:|---:|---:|
| Pérdida | 16 | 16 | 7 | 31 | 70 |
| Ganancia | 15 | 9 | 2 | 12 | 38 |

Los segmentos se reconstruyen en la trayectoria completa, no sólo en las
tramas puntuadas. Un hueco o un salto **mayor** que 350 Hz en *cualquier*
formante separa los tres recorridos. En cada extremo distinto, al mirar
el corte más próximo al centro, F3 interviene en 45 de 46 extremos de
pérdidas y 25 de 28 de ganancias. Una trama puede aportar dos extremos.
En el intervalo compartido, 46 tramas tienen una diferencia de frecuencia
o ancho a un salto temporal (10 ms), 25 a dos saltos, 21 más lejos y
16 ninguna. En estas últimas sólo difieren las extensiones.

## Dos contrastes de diagnóstico

| Salida examinada | Evento final | Persiste | Se invierte | Ambos aciertan | Ambos fallan |
|---|---|---:|---:|---:|---:|
| Filtrado hasta el centro | Pérdida | 5 | 2 | 32 | 31 |
| Filtrado hasta el centro | Ganancia | 12 | 1 | 11 | 14 |
| Suavizado en la intersección | Pérdida | 41 | 0 | 18 | 11 |
| Suavizado en la intersección | Ganancia | 20 | 0 | 2 | 16 |

La primera comparación utiliza el estado filtrado, sin corrección hacia
atrás ni guarda. Sólo 17 de los 108 eventos finales ya tienen el mismo
sentido al filtrar. La segunda usa el suavizador con guarda sobre la
intersección de los intervalos originales, sin intercambiar observaciones.
De los 65 eventos con límites distintos, 10 pérdidas y 8 ganancias
persisten incluso entonces. La intersección necesita ambas trayectorias;
no es una nueva regla de inferencia.

## Cuánto aporta cada componente

Se estudian las tres frecuencias, pero para contar cada trama una vez se
toma el mayor error absoluto final del lado que falla. Es F3 en 56 pérdidas
y 33 ganancias, F2 en las 14 y 5 restantes. Se descompone el desplazamiento
**D menos 4.5 en Hz**, no el error absoluto ni el acierto binario.

| Bloque de contexto | Mayor magnitud en pérdidas | En ganancias | Media absoluta pérdidas (Hz) | Ganancias (Hz) |
|---|---:|---:|---:|---:|
| Frecuencias anteriores comunes | 9 | 10 | 4,75 | 13,37 |
| Varianzas anteriores comunes | 6 | 0 | 4,20 | 3,03 |
| Frecuencias posteriores comunes | 17 | 10 | 14,39 | 27,82 |
| Varianzas posteriores comunes | 3 | 0 | 2,27 | 2,59 |
| Extensión inicial | 17 | 13 | 23,94 | 35,38 |
| Extensión final | 18 | 5 | 25,15 | 11,06 |

Los anchos entran por R = clip((B/5)², 100, 14400), incluida la
inicialización. Su contribución en el intervalo común supera 1e−8 Hz en
al menos un lado en 55 pérdidas y 27 ganancias; domina sólo en 9 pérdidas.
Las extensiones incluyen tanto las frecuencias como sus anchos: no se
atribuye todo al umbral de corte. Para distribuir interacciones se
promedia el cambio marginal de cada bloque sobre todos los órdenes de
sustitución (Shapley, 64 combinaciones, reutilizando las idénticas).
Se fijan los límites de cada híbrido sin crear cortes nuevos.

Una segunda identidad independiente suma el cambio filtrado, el cambio
de corrección hacia atrás y la diferencia de guarda. La corrección hacia
atrás domina en 40 pérdidas y 19 ganancias; el filtrado en 30 y 19.
La corrección también depende del estado anterior, **no** es el efecto
aislado del futuro. La guarda no aporta diferencias en ninguna trama.
Ambas identidades reconstruyen por separado los 324 desplazamientos a
1e−8 Hz. No se suman las dos descomposiciones ni sus magnitudes absolutas.

## Dos mecanismos observables

- **/u/**: las 8 pérdidas son de F3 a 20 dB, en sólo 3 configuraciones.
  Ambos métodos aciertan al filtrar. En las ocho, 4.5 corta por F3 antes
  que D y domina la extensión posterior. Igualar el contexto recupera
  las 6 de las configuraciones 199 y 232, no las 2 de 221. En 199,
  trama 16, ambos filtros dan 2665,12 Hz para una referencia de 2611,11.
  Con final exclusivo 18, 4.5 da 2691,81; D llega hasta 27 y da 2729,50.
  Esos 37,69 Hz adicionales bastan para cruzar el margen. Las dos ganancias
  de /u/ persisten y domina la frecuencia anterior compartida.
- **/i/**: F2 es principal en 10 de las 16 pérdidas. En 5 de esas 10
  domina una extensión cuyo límite más próximo es un salto sólo de F3.
  En la configuración 124 a 10 dB, D reinicia en la trama 16 en vez de 7.
  F2 en la 16 pasa de 2414,15 a 2362,90 Hz frente a 2500 Hz. Al igualar
  el inicio ambos fallan en las tramas 16 a 18: se pierde el beneficio
  del historial de 4.5. En total persisten 10 de las 16 pérdidas de /i/
  y ninguna de las dos ganancias al igualar intervalos.

**Siguiente contraste:** medir cortes compartidos frente a cortes por
formante con el mismo umbral, primero sobre las 14.400 tramas del panel
completo. Contar también aciertos que se rompen, ternas inválidas y
efectos cruzados F3 sobre F2. Separar esa hipótesis de limitar el contexto
futuro de F3: independizar los cortes no elimina los saltos propios de F3
en /u/. Estas ventanas se solapan y se seleccionaron por cambiar de
resultado; no estiman rendimiento de una variante nueva ni causalidad.

## Reproducción

[Protocolo](formant_context_protocol_482.md) · [Huellas de 4.8.1](formant_tradeoffs_481.sha256) ·
[Diagnóstico](../signal_lab/smoothing_context.py) · [Evaluador](../scripts/audit_smoothing_context.py) ·
[Pruebas](../tests/test_smoothing_context.py).

Desde la raíz, con directorios de salida inexistentes:

```sh
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests
.venv/bin/python -B scripts/audit_smoothing_context.py trained_models/replay482
.venv/bin/python -B scripts/audit_smoothing_context.py trained_models/repeat482
diff -qr trained_models/replay482 trained_models/repeat482
for f in summary frames roles; do
  cmp "trained_models/replay482/$f.csv" "docs/formant_context_${f}_482.csv"
done
```

Las dos ejecuciones de 720 señales sintéticas dieron archivos idénticos.
Se cotejaron las 1.444 filas de 4.8 y las 1.222 de 4.8.1. Las referencias
intervienen al puntuar, no al seleccionar polos ni al suavizar.

- [Resumen](formant_context_summary_482.csv): 95 cortes no vacíos por
  evento, vocal, nivel y región. Voiced agrupa transición y parte estable.
- [Tramas](formant_context_frames_482.csv): 108 claves config, snr, frame
  (desde cero). Intervalos [start, stop); distancia vacía si no hay
  diferencia en ese lado de la intersección. Base es 4.5.
- [Formantes](formant_context_roles_482.csv): 324 filas. primary marca
  el rol usado en las magnitudes del resumen; ref, obs y bw son la
  referencia, la frecuencia DP y el ancho central en Hz. Las contribuciones
  conservan el signo y las varianzas están en Hz².
