# 4.6.1: contexto dinámico, continuidad selectiva y consenso

**Mantener 4.5 como referencia.** F recuperó los dos núcleos problemáticos
y mejoró a A en acierto sintético y número de saltos. Sin embargo, su error
medio en esos formantes fue mayor que el de A y produjo 68 saltos más que
4.5. E recuperó un núcleo y fue la más estable de las nuevas variantes.
Ninguna cumplió la [regla previa de aceptación](formant_strategies_protocol_461.md).
No se cambiaron las versiones anteriores, los parámetros tras la evaluación
ni el comportamiento de la aplicación.

## Algoritmos

[Implementación](../signal_lab/formant_strategies.py). Sólo se pasan muestras
mono y tasa de muestreo. Se reutilizan la rejilla de 8 kHz y 30/10 ms,
preénfasis 0,97, Hamming, Burg de órdenes 6/8/10/12, las ternas separadas
180 Hz y el coste local Consensus de 4.5. Son algoritmos fuera de línea.
No usan marcas, etiquetas ni frecuencias objetivo. No interpolan huecos.

- **D, contexto dinámico.** Calcular el peso de [4.6](formant_adaptive_46.md)
  entre tramas consecutivas: w = 1 − (TV + Denergía)/2, donde TV es la mitad
  de la distancia L1 entre potencias normalizadas y Denergía el cambio
  absoluto de energía dividido por la suma. Con energía nula, w = 0. Si
  w ≤ 0,5 se inicia un bloque nuevo. Resolver la DP sin ponderar y suavizar
  cada bloque por separado. Ninguna trama se elimina al cortar.
- **E, continuidad por formante.** Mismo cálculo de pesos, pero sobre las
  bandas solapadas 150–1050, 500–2800 y 1700–3500 Hz. Poner a cero los bins
  externos sin cambiar la rejilla ni los factores de potencia. Las bandas
  no excluyen polos. Para pasar de la terna i a j, sumar a su coste local
  el mínimo de Dprev(i) + Σk wk min(|fk(i)−fk(j)|/150,3). Descartar sólo
  predecesores a más de 3 Σk wk del mejor coste. Reconstruir la trayectoria
  con los índices guardados, respetando el primer mínimo en los empates.
- **F, consenso.** Obtener ternas sin suavizar de A (ventana de hasta cinco
  tramas) y de la DP completa de 4.5. Para cada fuente sumar el coste
  Consensus de sus ternas en la trama central y sus dos vecinas inmediatas
  disponibles. Elegir la terna central completa de A si su suma es menor;
  si no, la global. No se combinan frecuencias de distintas ternas. El voto
  no añade otro coste de transición ni impone permanencia en una fuente.

E y F suavizan la secuencia seleccionada, no las dos fuentes por separado.
Todos usan el Kalman y retroceso de 4.5 con reinicio en huecos o cambios
mayores de 350 Hz. Las columnas con sufijo `_dp` corresponden a la salida
antes de suavizar, incluido el voto en F.

## Comparación

[Síntesis](formant_strategies_synthetic_461.csv): 210 señales, 10.080 tramas.
Se exige que F1, F2 y F3 estén simultáneamente a ±100 Hz. El denominador
incluye abstenciones. Todas las estrategias suavizadas de la tabla acertaron
las 1.440 tramas limpias. Hay 2.880 por nivel de ruido.

| Método | 30 dB | 20 dB | 10 dB | Total |
|---|---:|---:|---:|---:|
| 4.5 | 82,01 % | 62,78 % | 38,40 % | 6.716 (66,63 %) |
| A | 80,42 % | 61,94 % | 31,63 % | 6.451 (64,00 %) |
| D | 82,01 % | 62,78 % | 38,40 % | 6.716 (66,63 %) |
| E | 81,46 % | 62,71 % | 37,74 % | 6.679 (66,26 %) |
| F | 81,46 % | 62,74 % | 35,00 % | 6.601 (65,49 %) |

[Desarrollo](formant_strategies_development_461.csv): 50 clips españoles
de MSWC. Idéntica cobertura: 1.632 ternas en 4.900 tramas y 1.476 pares
adyacentes válidos. Un salto cuenta una vez si cualquier formante varía más
de 350 Hz. No todo salto es un error. Los [MAE en Hz](formant_strategies_nuclei_461.csv)
son discrepancias respecto al consenso visual de dos agentes, no mediciones
físicas. Se usan las medianas por núcleo con mayoría estricta y al menos tres
ternas completas, sobre 11/16, 12/18 y 8/12 referencias respectivamente.

| Método | MAE F1 | MAE F2 | MAE F3 | Saltos | Recuperados | Controles |
|---|---:|---:|---:|---:|---:|---:|
| 4.5 | 13,50 | 165,99 | 226,43 | 174 | 0/2 | 6/6 |
| A | 12,66 | 38,11 | 39,27 | 256 | 2/2 | 6/6 |
| D | 13,90 | 166,43 | 227,64 | 250 | 0/2 | 6/6 |
| E | 13,75 | 121,70 | 172,31 | 214 | 1/2 | 6/6 |
| F | 14,16 | 41,77 | 45,21 | 242 | 2/2 | 6/6 |

En el [panel pareado](formant_strategies_paired_461.csv), las dos pérdidas
y seis controles son los de 4.5.2, no casos nuevos. Para contar un acierto,
ambas medianas F2/F3 deben quedar dentro del margen. D, E y F ya recuperan
0, 1 y 2 núcleos antes del suavizado. Los saltos pasan de 245 a 250, 215
a 214 y 245 a 242, respectivamente. No extrapolar estos resultados a
otros hablantes ni a la precisión de reconocimiento de palabras.

[Diagnóstico](formant_strategies_diagnostics_461.csv): D no cortó ninguna
de las 210 señales principales, por lo que su empate en síntesis no indica
ventaja. En desarrollo realizó 252 cortes. En E, pesos medios sobre enlaces
válidos: 0,704, 0,662 y 0,645. En F hubo desacuerdo de índices de polos en
228 de las 1.632 ternas; ganó A en 143 y la global en 85. Son decisiones
del algoritmo, no etiquetas de corrección.

[40 cambios de vocal](formant_strategies_transitions_461.csv): se excluyen de
la puntuación las ventanas mixtas. En las dos tramas más próximas de cada
lado, 4.5/A/D/E/F acertaron 78/79/80/78/78 de 80 en limpio y 47/48/46/46/47
de 80 a 20 dB. Son un control sintético secundario, con fundidos del generador.

[Decisión](formant_strategies_decision_461.csv): ninguno superó los 6.716
aciertos de 4.5 ni mantuvo los saltos en 174 o menos. F superó a A en 150
aciertos y redujo 14 saltos, pero perdió 115 aciertos frente a 4.5. No se
eligió una variante a partir de un subconjunto favorable.

## Reproducción

Desde la raíz del proyecto, usar destinos nuevos. Se verifican los
[archivos de 4.6](formant_adaptive_46.sha256) y sus dependencias. La primera
orden reproduce los datos históricos por separado. La segunda incorpora
las filas históricas verificadas y calcula D/E/F comprobando la cobertura,
sin reentrenar. El modo `--synthetic-only` de la segunda no lee MSWC.

```sh
.venv/bin/python -B scripts/benchmark_formant_adaptive.py trained_models/recheck46
.venv/bin/python -B scripts/benchmark_formant_strategies.py trained_models/check461
QT_QPA_PLATFORM=offscreen .venv/bin/python -B -m unittest discover -s tests
```

[CLI y métricas](../scripts/benchmark_formant_strategies.py) ·
[Pruebas](../tests/test_formant_strategies.py). Sólo se exportan agregados.
Para consultar una trayectoria sin referencia:

```python
from signal_lab.formant_strategies import track

fit = track(samples, fs)
times = fit.times
formants_hz = fit.variants["F"].smoothed
```
