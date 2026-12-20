# 4.8.6: dónde se pierden los aciertos de formantes

**En las transiciones de /i/ a 10 dB, el principal límite está antes de
Consensus.** Sólo 83 de 288 tramas (28,82 %) contienen una terna válida
con F1, F2 y F3 simultáneamente a ±100 Hz. Pero mejorar el banco no basta:
de esas 83, la elección local acierta 18 en 4.5 y 19 en D, y sólo 10 por
ruta llegan a un acierto final. En limpio la situación es distinta: DP
acierta las 288 tramas y el suavizado pierde 80 en ambas rutas.

No se cambió el banco, el límite de ancho, los costes ni el seguimiento.
Se compararon 4.5 y D con sus cortes compartidos originales. No se aplicó
la variante asimétrica. Son frecuencias de formantes sintéticos, no tasas
de reconocimiento de palabras.

## 1. Disponibilidad en /i/ a 10 dB

48 configuraciones, 6 tramas de transición por configuración. El banco
es común a ambas rutas. Las 288 tramas pasaron periodicidad; 287 admitían
alguna terna y una no. **Tener alguna terna no significa tener una correcta.**

| Comprobación en orden | Tramas que pasan | Tramas que se pierden en ese paso |
|---|---:|---:|
| Polos estables cercanos para los tres roles | 158 | 130 |
| Frecuencias 100–3750 Hz y anchos 10–600 Hz | 83 | 75 |
| Soporte espectral | 83 | 0 |
| Una misma terna con separación ≥180 Hz | 83 | 0 |

En las 130 sin cobertura estable falta sólo F3 en 66, sólo F2 en 36,
F2 y F3 en 24, sólo F1 en 2 y F1 y F3 en 2. Son tramas, no polos.
En total falta F3 en 92 y F2 en 60; no sumar estos dos conteos.

**Comprobación exploratoria posterior al protocolo.** Se volvieron a
examinar las raíces de estas 288 tramas, sin introducir nuevos candidatos
en el reconocedor. De las 158 con cobertura estable, 158 la conservan
al aplicar sólo el rango de frecuencia, y también al añadir el mínimo de
10 Hz. Al aplicar el máximo de 600 Hz quedan 83, con o sin mínimo.
En las 75 exclusiones faltan sólo F3 en 34, sólo F2 en 28, ambos en 11,
sólo F1 en 1 y F1 y F2 en 1. No se ha demostrado que incorporar polos
más anchos ayude a la selección ni que sean resonancias fiables.

## 2. Decisiones y recuperaciones

| Etapa de /i/ a 10 dB | 4.5 | D |
|---|---:|---:|
| Tramas con terna correcta disponible | 83 | 83 |
| Consensus local acierta | 18 | 19 |
| Consensus local falla pese a disponibilidad | 65 | 64 |
| DP recupera / pierde respecto al local | 8 / 9 | 9 / 10 |
| DP acierta | 17 | 18 |
| Suavizado recupera / pierde respecto a DP | 8 / 10 | 3 / 8 |
| Aciertos finales | 15 | 13 |
| De ellos, sin terna correcta disponible | 5 | 3 |

DP optimiza la trayectoria entre todas las ternas; la elección local
es una comparación, no un descarte irreversible. El suavizador puede
acercarse a la referencia por continuidad aunque no exista una terna
correcta en la trama. Por eso 83 no es un techo del acierto final.

En las 83 viables, los fallos locales de 4.5 se reparten en sólo F2 (13),
sólo F3 (23) y ambos (29); en D son 13, 25 y 26. F1 no interviene en
ninguno. De las 73 viables que acaban fallando por ruta, los conjuntos
de tramas no son necesariamente los mismos.

### Partición de los fallos finales

Cada trama que termina en fallo se cuenta exactamente una vez. La
omisión ya está incluida en la primera barrera aplicable.

| Primera barrera o última pérdida | 4.5 | D |
|---|---:|---:|
| Sin cobertura de polos estables | 127 | 129 |
| Cobertura perdida por rango o ancho | 73 | 73 |
| Terna viable, local y DP fallan | 54 | 55 |
| Local acierta, DP pierde y no se recupera | 9 | 10 |
| DP acierta y el suavizado pierde | 10 | 8 |
| **Total** | **273** | **275** |

Sin una terna correcta disponible quedan 200/273 (73,26 %) y 202/275
(73,45 %) de los fallos finales. Las diferencias respecto a 130 y 75 de
la primera tabla corresponden a recuperaciones. El resto de categorías
del protocolo son cero en este corte.

## 3. Ruido y panel general

| Transición de /i/ | Viables | Local 4.5 / D | DP 4.5 / D | Final 4.5 / D |
|---|---:|---:|---:|---:|
| Limpio | 288 | 288 / 288 | 288 / 288 | 208 / 208 |
| 20 dB | 185 | 110 / 109 | 114 / 112 | 97 / 94 |
| 10 dB | 83 | 18 / 19 | 17 / 18 | 15 / 13 |

Las 720 señales del panel completo representan 240 configuraciones a
tres niveles. Se puntúan 6 tramas de transición y 14 estables por señal.
Las 108 omisiones de cada ruta cuentan como fallos; 61 no pasaron la
máscara de periodicidad. No se confunde una trama no analizada con
la ausencia de un polo tras ajustar LPC.

| Panel completo, 14.400 tramas | 4.5 | D |
|---|---:|---:|
| Cobertura estable | 11.136 | 11.136 |
| Terna correcta disponible | 9.553 | 9.553 |
| Local | 7.353 | 7.401 |
| DP: ganancias / pérdidas | 707 / 235 | 752 / 268 |
| DP | 7.825 | 7.885 |
| Suavizado: ganancias / pérdidas | 783 / 627 | 758 / 661 |
| Final | 7.981 | 7.982 |
| Aciertos sin terna viable | 538 | 539 |
| Fallos con terna viable | 2.110 | 2.110 |

En el panel completo tanto DP como el suavizado mejoran el saldo.
No conviene eliminarlos a partir del resultado de una vocal. Se reutilizan
datos de desarrollo y ventanas solapadas; no se infiere generalización.

**Siguiente paso recomendado:** comparar en las mismas tramas de /i/
las raíces de Burg de órdenes 6, 8, 10 y 12 en limpio, a 20 y a 10 dB.
Separar desplazamiento de frecuencia, ensanchamiento por encima de
600 Hz y desaparición de pares complejos. Comprobar antes de cambiar
el límite si los polos anchos mantienen soporte y continuidad. Por
separado, las 83 viables permiten investigar el coste de las alternativas
correctas sin confundirlo con la falta de candidatos.

## Reproducción y archivos

[Protocolo](formant_bottlenecks_protocol_486.md) · [Huellas de 4.8.5](formant_asymmetric_485.sha256) ·
[Diagnóstico](../signal_lab/formant_bottlenecks.py) · [Evaluador](../scripts/audit_formant_bottlenecks.py) ·
[Análisis adicional](../scripts/audit_formant_limits.py) · [Pruebas](../tests/test_formant_bottlenecks.py).

1. Inferir sólo desde audio a 8 kHz, ventana Hamming de 30 ms, salto de
   10 ms y preénfasis 0,97. Reconstruir las dos rutas y comprobar coincidencia
   exacta con 4.8. Recuperar también los bancos parciales sin terna.
2. Para cada raíz estable del semiplano superior (Im > 1e−7, módulo < 1)
   calcular f = Fs·arg(z)/(2π) y B = −Fs·ln|z|/π. Reutilizar soporte mínimo
   de −45 dB respecto al máximo en magnitud, con búsqueda a ±180 Hz.
3. Sólo después consultar referencias. Para cobertura, ordenar frecuencias
   y tomar la primera dentro de ±100 Hz para cada rol en orden creciente,
   sin reutilizar frecuencias. Para viabilidad exigir la coincidencia en
   las posiciones correspondientes dentro de una sola terna de la lista
   original. Los polos pueden venir de distintos órdenes. La disponibilidad
   individual de F2 y F3 no garantiza su compatibilidad.
4. Comparar elecciones locales, ruta DP y salida suavizada en la misma
   trama. Validar que los cambios de estado reconstruyan los totales y
   que las categorías de fallo sumen todos los errores finales.

Desde la raíz, con dos directorios nuevos:

```sh
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests
for dir in trained_models/replay486 trained_models/repeat486; do
  .venv/bin/python -B scripts/audit_formant_bottlenecks.py "$dir"
  .venv/bin/python -B scripts/audit_formant_limits.py "$dir/i10.csv" "$dir/limits.csv"
  for f in stages failures missing i10 limits; do
    cmp "$dir/$f.csv" "docs/formant_bottlenecks_${f}_486.csv"
  done
done
diff -qr trained_models/replay486 trained_models/repeat486
```

Dos corridas idénticas y 517 pruebas aprobadas. Cotejo de los conteos por
etapa de 4.7.1, de las 1.444 filas de 4.8 y de la cobertura y aciertos de
los controles compartidos de 4.8.5.

- [Etapas](formant_bottlenecks_stages_486.csv) y [fallos](formant_bottlenecks_failures_486.csv):
  720 filas cada uno. F23 es la pareja superior; joint son los tres roles.
  Voiced agrupa transición y región estable; no sumar con sus componentes.
  final_without_triple indica ausencia de terna **correcta**, no omisión.
- [Ausencias](formant_bottlenecks_missing_486.csv): 793 grupos no vacíos,
  sólo tramas periódicas, banco común a 4.5 y D.
- [Detalle de /i/](formant_bottlenecks_i10_486.csv): 576 filas, clave
  path, config y frame (índice desde cero). n_correct cuenta alternativas
  viables dentro de la trama, no aciertos del método.
- [Límites](formant_bottlenecks_limits_486.csv): 288 filas comunes;
  min_only y max_only incluyen siempre el rango de frecuencia.
