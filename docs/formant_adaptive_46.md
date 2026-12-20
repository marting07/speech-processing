# 4.6: tres variantes de seguimiento adaptativo

**Decisión: mantener 4.5.** A y C recuperaron las dos pérdidas conocidas de
F2/F3, pero aumentaron los saltos de trayectoria y perdieron aciertos en
síntesis. B quedó a cinco tramas de 4.5 en síntesis sin recuperar esos
núcleos. Ninguna superó el [criterio previo](formant_adaptive_protocol_46.md).
No se ajustaron pesos tras medir. El experimento es independiente de la UI,
el reconocimiento, la segmentación y la localización de vocales.

## Implementación

[Seguimiento](../signal_lab/formant_adaptive.py) y
[benchmark](../scripts/benchmark_formant_adaptive.py). No se usan librerías
de seguimiento. Se conservan la preparación y los candidatos de 4.5:
8 kHz, Hamming de 30 ms, salto de 10 ms, preénfasis 0,97, Burg 6/8/10/12,
coste local Consensus y ternas separadas al menos 180 Hz. Para la terna j:

```text
salto(i,j) = suma_k min(|f_k(i) - f_k(j)| / 150, 3)
D(t,j) = L(t,j) + min_i [D(t-1,i) + w(t-1,t) * salto(i,j)]
```

Se parte de D = L y se guardan predecesores para reconstruir la ruta
mínima al final. Cada enlace cuesta entre 0 y 9w: un predecesor a más
de 9w del mínimo no puede ganar. Los empates conservan el primer índice.
Las tramas sin terna separan tramos y permanecen vacías.

- **A, contexto limitado:** w = 1. Resolver cada ventana centrada de hasta
  cinco tramas y conservar sólo el centro. Acortar en huecos o extremos.
  Las ventanas suman 70 ms de soporte cuando están completas.
- **B, continuidad adaptativa:** optimizar todo el tramo. Para cada espectro
  unilateral, elevar magnitudes al cuadrado, duplicar bins interiores,
  sumar para obtener energía E y dividir por E para obtener la distribución p.
  Usar TV = ½ Σ|p₂−p₁| y D = |E₂−E₁|/(E₂+E₁). La penalización usa
  w = 1−(TV+D)/2; w = 0 si alguna energía es cero. La evidencia acústica
  es común a las tres posiciones. No es un detector de fonemas.
- **C, combinación:** las ventanas de A con los pesos de B.

Cada método entrega polos observados y estimaciones suavizadas con el
Kalman y retroceso de 4.5. En A y C también se suaviza **dentro** de
cada ventana antes de elegir el centro, sin una segunda pasada global.
Dos ventanas vecinas pueden elegir trayectorias incompatibles: el coste
de transición no se optimiza sobre la serie final concatenada. El método
es fuera de línea; la limitación se refiere a la rejilla de candidatos,
no a las muestras necesarias para remuestrear o preenfatizar.

## Resultados

[Síntesis](formant_adaptive_synthetic_46.csv): 210 señales de vocales fijas y
deslizamientos de 4.5, 10.080 tramas. Los tres errores deben ser ≤100 Hz
simultáneamente. Se suman aciertos antes de dividir e incluyen abstenciones
como fallos. Todos obtuvieron 1.440/1.440 en limpio. Cada SNR aporta 2.880
tramas. Los porcentajes no miden reconocimiento de palabras.

| Método | 30 dB | 20 dB | 10 dB | Total |
|---|---:|---:|---:|---:|
| Por trama | 74,27 % | 56,22 % | 19,44 % | 57,12 % |
| Fusion 4.2 | 79,69 % | 61,53 % | 28,72 % | 62,84 % |
| 4.5 DP + Kalman | 82,01 % | 62,78 % | 38,40 % | 66,63 % |
| A | 80,42 % | 61,94 % | 31,63 % | 64,00 % |
| B | 81,88 % | 62,67 % | 38,47 % | 66,58 % |
| C | 80,28 % | 62,15 % | 31,67 % | 64,03 % |

[Desarrollo](formant_adaptive_development_46.csv): 50 clips españoles
de MSWC de 4.3.1, 1.632 ternas en 4.900 tramas para todos los métodos.
Saltos: pares con cambio mayor de 350 Hz en cualquier posición, entre
1.476 pares consecutivos medibles. Los [MAE](formant_adaptive_nuclei_46.csv)
son discrepancias en Hz de medianas por núcleo frente al consenso visual
de dos agentes, no frente a frecuencias físicas conocidas. Se requieren
al menos tres ternas y mayoría estricta en tramas enteramente contenidas.
Hay 11/16, 12/18 y 8/12 referencias medibles, respectivamente.

| Método | MAE F1 | MAE F2 | MAE F3 | Saltos | Recuperados | Controles conservados |
|---|---:|---:|---:|---:|---:|---:|
| Por trama | 15,78 | 46,18 | 38,26 | 493 | 2/2 | 6/6 |
| Fusion 4.2 | 15,83 | 152,25 | 267,74 | 207 | 1/2 | 4/6 |
| 4.5 DP + Kalman | 13,50 | 165,99 | 226,43 | 174 | 0/2 | 6/6 |
| A | 12,66 | 38,11 | 39,27 | 256 | 2/2 | 6/6 |
| B | 13,82 | 164,86 | 226,87 | 206 | 0/2 | 6/6 |
| C | 12,87 | 38,68 | 39,27 | 267 | 2/2 | 6/6 |

[Comparación pareada](formant_adaptive_paired_46.csv): las pérdidas y los
controles se seleccionaron en 4.5.2 por el resultado local y DP. Para
recuperar o mantener un núcleo, ambas medianas F2 y F3 deben quedar a
±100 Hz. Los dos aciertos adicionales de A y C ya ocurren antes del
suavizado. El número de saltos antes → después es 259 → 256 para A,
207 → 206 para B, 271 → 267 para C y 174 → 174 para 4.5. El aumento
no se explica sólo por Kalman. Tampoco todos los saltos son errores:
no hay referencia temporal completa en voz real. Con tan pocos núcleos
reutilizados no se puede afirmar generalización.

[Transiciones adicionales](formant_adaptive_transitions_46.csv): 20 pares
dirigidos de vocales de 250 ms, limpios y a 20 dB. Se excluyen de la
puntuación las dos ventanas que mezclan vocales; no se corta el contexto
del estimador. En las cuatro tramas completas más próximas por par, 4.5,
A, B y C aciertan respectivamente 78, 79, 78 y 80 de 80 en limpio y
47, 48, 48 y 49 de 80 con ruido. En las restantes a 20 dB aciertan
578, 565, 578 y 567 de 840. Son señales concatenadas con fundidos del
generador, no fronteras fonéticas naturales. No se usaron para promoción.

[Decisión](formant_adaptive_decision_46.csv): las tres variantes incumplen
tanto la mejora sintética agregada como el límite de saltos. La leve ventaja
de B a 10 dB son dos tramas. No se escoge una variante por un subconjunto.

## Reproducción

Desde la raíz, con destinos nuevos. El modo sintético no lee el corpus.
El completo requiere el panel local de desarrollo y sus dos lecturas
selladas en `trained_models/private_vowels_431`.

```sh
.venv/bin/python -B scripts/benchmark_formant_adaptive.py trained_models/check46s --synthetic-only
.venv/bin/python -B scripts/benchmark_formant_adaptive.py trained_models/check46
QT_QPA_PLATFORM=offscreen .venv/bin/python -B -m unittest discover -s tests
```

El script verifica la cadena de manifiestos y compara las filas originales
con los CSV de 4.5 antes de escribir agregados. En los CSV, `measured` y
`smoothed` son DP y DP + Kalman de 4.5, `A_dp`/ `B_dp`/ `C_dp` son los polos
seleccionados y `A`/ `B`/ `C` las salidas suavizadas. [Pruebas](../tests/test_formant_adaptive.py)
de óptimo exhaustivo, paridad de costes, alcance del contexto, huecos,
tolerancias de cobertura y criterios de decisión.

Para usar el módulo sobre una señal mono, sin anotaciones:

```python
from signal_lab.formant_adaptive import track

result = track(samples, fs)
times = result.times
f1_f2_f3 = result.variants["A"].smoothed
```
