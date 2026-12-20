# 5.4.3 | Confirmación del inicio sonoro

[Protocolo previo](vocoder_protocol_543.md) · [Huellas](vocoder_controls_543.sha256)
· [Algoritmos](../signal_lab/voicing_onset.py) · [Evaluador](../scripts/benchmark_voicing_onset.py)

## Qué se cambia

Se genera el paquete del [vocoder 5.4](vocoder_54.md) a partir del audio
mono a 8 kHz. Se identifican los bloques de F0 positiva cuyo predecesor
tiene F0 cero, además del primer bloque si es periódico. Se revisan
**todas** esas propuestas, sin conocer la frontera experimental ni la
palabra. No se decide sólo en los primeros 80 ms.

Cada variante confirma o veta los mismos candidatos originales de 10 ms.
Un veto cambia sólo la frecuencia de ese bloque a cero: el decodificador
produce excitación sorda en lugar de periódica, con el fundido de 5.4.
No se vuelve a decidir sobre el bloque siguiente tras un veto. Se comprueba
que no cambien las demás frecuencias, las reflexiones, la energía ni la
longitud. No se aplica ningún limitador. Aunque cambie un solo campo, la
interpolación y la fase de excitación pueden afectar muestras posteriores.

## Reimplementación

Para un bloque que empieza en la muestra j se usan intervalos con extremo
derecho excluido y relleno de ceros. La frecuencia candidata es f en Hz.

- **A, ventana asimétrica.** Repetir el seguimiento de Kalman de 3.1
  sobre ventanas [j−200, j+120), desplazadas 80 muestras al pasado frente
  a [j−120, j+200) de 5.4. Requerir una estimación finita, conservando f.
- **B, confirmación corta.** En la ventana de 160 muestras [j−40, j+120),
  comparar los primeros 160−k valores con los últimos 160−k. Confirmar
  cuando la mejor correlación sea al menos 0,30.
- **C, decisión adaptativa.** Comparar [j, j+80) con [j+k, j+k+80).
  Si el RMS siguiente supera al actual, aumentar el umbral desde 0,15
  en 0,45 × (1 − RMS actual / RMS siguiente). En otro caso usar 0,15.
  Se usan los niveles ya codificados, sin división si el siguiente es cero.

En B y C se prueban k = redondeo(8000/f) y sus dos vecinos. A cada vector
se le resta su propia media; se divide el producto escalar por el producto
de las normas. Una norma nula da correlación cero. A y B aún ven 5 ms
futuros, y C puede consultar muestras del siguiente segmento. Son controles
fuera de línea, no detectores causales.

## Reproducción

Desde la raíz, con destinos nuevos:

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_voicing_onset.py'
.venv/bin/python scripts/benchmark_voicing_onset.py trained_models/onset543_synthetic
# Sólo con MSWC autorizado, FFmpeg y el panel local sellado de 4.6.2:
.venv/bin/python scripts/benchmark_voicing_onset.py trained_models/onset543_full --include-dev
```

- [Ataques](vocoder_attacks_543.csv): sólo sintéticos. b1 a b8 cuentan
  decisiones sonoras antes de los 80 ms. La demora se mide desde la
  frontera hasta el primer bloque periódico dentro de la vocal, aunque
  la racha haya comenzado antes. Si no existe se contabilizan 24 bloques
  y se marca ausencia. Para la demora media adicional en ms usar
  10 × added_blocks / clips. Una omisión en el segundo bloque también
  puede suceder después de un primer bloque correcto. No sumar ambos
  tipos de omisiones para contar clips retrasados.
- [Salida](vocoder_scores_543.csv): ventanas YIN de 40/10 ms, aciertos
  a ±5 % y cambios pareados respecto a 5.4. En desarrollo la referencia
  es YIN de entrada, no una anotación humana. No hay conteo de falsos
  inicios reales. Se indican clips nuevos y resueltos con amplitud mayor
  de uno y la mediana del error medio absoluto de nivel por clip.
- [Decisión](vocoder_decision_543.csv): uno significa que se cumple el
  criterio. En una corrida sólo sintética las salvaguardas de salida no
  incluyen desarrollo real. La fila synthetic agrupa los tres niveles
  de ruido emparejados. No se deben sumar otra vez ni tratar las ventanas
  solapadas como observaciones independientes.

## Resultados y decisión

**C cumple el criterio de inicio. Ninguna alternativa cumple todas las
salvaguardas de salida. Se conserva 5.4 sin cambios.** Dos ejecuciones
completas reprodujeron los tres CSV byte a byte y los controles históricos
de 5.4 (24 filas) y de ataques de 5.4.1 (por tipo, nivel y posición).

### Decisiones codificadas

720 señales sintéticas, ocho bloques de ataque y 24 vocálicos por señal.
Se evalúan 5.760 bloques de ataque y 17.280 vocálicos. Las dos últimas
columnas se refieren a la vocal, no al ataque. Las omisiones son totales;
los retrasos son adicionales frente a 5.4.

| Método | Anticipaciones | Clips retrasados | Omisiones bloque 1 / 2 | Aciertos F0 codificada |
|---|---:|---:|---:|---:|
| 5.4 | 241 | 0 | 63 / 33 | 17.143 |
| A, asimétrica | 0 | 482 | 482 / 63 | 16.664 |
| B, corta | 1 | 72 | 131 / 36 | 17.072 |
| C, adaptativa | 0 | 0 | 63 / 33 | 17.143 |

A vetó las 723 propuestas sintéticas, incluidas 482 ya dentro de la vocal.
No sustituye una ventana por otra para estimar el tono: exige que la
desplazada confirme inmediatamente el inicio original. En este panel eso
equivale a apagar siempre el primer bloque de cada racha. B conservó una
anticipación en una explosión limpia y añadió 50 retrasos en fricación y
22 en explosión. Cada retraso observado fue de 10 ms; ninguna señal quedó
sin detección durante toda la vocal.

| Panel | Anticipaciones 5.4 → C | Retrasos adicionales A / B / C |
|---|---:|---:|
| Limpio | 92 → 0 | 151 / 0 / 0 |
| 20 dB | 89 → 0 | 151 / 27 / 0 |
| 10 dB | 60 → 0 | 180 / 45 / 0 |

C suprimió las 102 activaciones en fricación y las 139 en explosión, en
240 clips. No cambió ningún bloque vocálico sintético. No recuperó las
omisiones existentes: los tres mecanismos sólo pueden vetar una propuesta.
El resultado no prueba que C detecte la frontera de palabras reales.

### Salida reconstruida

| Método | F0 sintética / 15.120 | Concordancia real / 2.515 | Clips nuevos > 1 (sintéticos / reales) | Mediana del error de nivel real |
|---|---:|---:|---:|---:|
| 5.4 | 14.726 | 2.133 | 0 / 0 | 0,620 dB |
| A | 14.493 | 2.089 | 20 / 0 | 0,591 dB |
| B | 14.694 | 2.136 | 1 / 0 | 0,612 dB |
| C | 14.709 | 2.131 | 1 / 1 | 0,602 dB |

Con C, YIN perdió 23 aciertos y ganó 6 en síntesis (neto −17).
Los cambios netos fueron −9, −7 y −1 en limpio, 20 y 10 dB. Se preservan
los Hz codificados de la vocal, pero no necesariamente la onda: el
decodificador interpola el balance y el tono, mantiene la fase y usa el
historial del filtro. Esos mecanismos son hipótesis a aislar, no una
atribución causal de las pérdidas.

En 100 grabaciones de desarrollo, C vetó 51 de 228 propuestas, en 44
clips. Hubo 14 pérdidas y 12 ganancias frente al tono estimado de entrada.
No se dispone de anotaciones para decidir si esos 51 vetos son correctos.
C resolvió un exceso sintético a 10 dB pero introdujo otro en limpio y uno
en desarrollo. El total pasó de ocho a nueve clips. El umbral se evalúa
antes de atenuación de escucha; no se aplicó la protección de 5.4.2.

**Siguiente diagnóstico:** congelar C y contrastar las ventanas con
pérdidas y ganancias de YIN, la fase, el fundido de excitación y el estado
del filtro en los dos clips con excesos nuevos. No ajustar umbrales sobre
estos resultados ni modificar el modo de la aplicación.
