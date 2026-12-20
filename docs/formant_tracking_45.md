# 4.5: seguimiento temporal de F1, F2 y F3

**Resultado:** la ruta temporal reduce los saltos, pero también puede
mantener un polo equivocado. En voz real la selección por trama tuvo menor
error medio en F2 y F3. La nueva vista es experimental y no sustituye a
Fusion, al localizador E ni a los reconocedores.

## Uso

1. Abrir `Mode > Signal Laboratory` y elegir `Formant tracking 4.5`.
2. Elegir `Start: a`, `Glide to: i` y pulsar `Synthesize vowel`, o importar
   una señal con `Import WAV...`. Para cambiar la región o las tramas,
   usar `Apply analysis`. El seguimiento se limita a la vista, de hasta 2 s.
3. Comparar los cuatro métodos en `Track`. Activar `Show LPC candidates`
   para ver los polos disponibles. Hacer clic en el espectrograma para
   consultar tiempo, frecuencias y, en DP, el orden LPC de cada observación.
   Los huecos indican ausencia de terna válida, no frecuencia cero.
4. En síntesis, las líneas blancas discontinuas representan la referencia.
   El ruido de `SNR (dB)` afecta al análisis, no modifica el audio original.

![Seguimiento sintético de a hacia i](formant_tracking_45.png)

## Cálculo

[Protocolo previo](formant_tracking_protocol_45.md) y
[código del estimador](../signal_lab/formant_tracking.py). No se usan
rutinas de seguimiento externas. NumPy opera sobre matrices; la solución
por mínimos cuadrados sólo sirve de contraste en las pruebas.

1. Preparar a 8 kHz, con tramas de 240 muestras y salto de 80. Usar la
   máscara periódica de 4.2, preénfasis 0,97, retirar media y aplicar
   Hamming. Reutilizar Burg de órdenes 6, 8, 10 y 12 y los polos de
   [4.2](../signal_lab/multiorder.py). Enumerar ternas crecientes con
   separación mínima de 180 Hz. El coste local L suma los costes Consensus
   de los tres polos: ancho, contraste, MDL, rango y apoyo entre órdenes.
2. **Frame only** minimiza L en cada trama. **DP only** inicia D = L y
   calcula para cada terna j:
   `D(t,j) = L(t,j) + min_i [D(t-1,i) + sum_k min(|f(t,j,k)-f(t-1,i,k)|/150, 3)]`.
   Guardar el predecesor mínimo y retroceder desde el mejor final.
   Se descartan predecesores a más de 9 del mínimo porque ninguna
   transición cuesta más de 9. Los huecos separan rutas independientes.
3. **DP + Kalman** usa por formante estado [Hz, Hz/s], paso h en segundos,
   F = [[1,h],[0,1]], H = [1,0], g = [h²/2,h], Q = 4e9 ggᵀ y
   R = clip((ancho/5)²,100,14400). Inicializar con la primera frecuencia,
   velocidad cero y covarianza diagonal (R, 1e6). Predecir con F, corregir
   con la innovación y guardar la ganancia de retroceso
   `G = P Fᵀ (F P Fᵀ + Q)⁻¹`. Hacia atrás, sumar al estado filtrado
   `G (estado siguiente suavizado - predicción siguiente)`. Reiniciar
   los tres filtros ante huecos o cambios observados mayores de 350 Hz.
   Volver a la terna medida si el resultado viola los límites o separación.
   Tanto DP como el suavizado usan contexto futuro, no son de tiempo real.
4. **Fusion 4.2** conserva su asignación causal y predictor originales.
   Se exige la misma máscara de ternas para los cuatro métodos. Las marcas y
   las frecuencias de referencia no intervienen en la estimación.

## Evaluación

En [síntesis](formant_tracking_synthetic_45.csv), 210 señales y 10.080
tramas. Porcentaje de **todas** las tramas con los tres errores a la vez
≤100 Hz. Se suman los aciertos de vocales fijas y transiciones antes de
dividir; una abstención cuenta como fallo. Los MAE del CSV, en cambio,
usan sólo las detecciones.

| SNR | Tramas | Por trama | DP | DP + Kalman | Fusion 4.2 |
|---|---:|---:|---:|---:|---:|
| Limpio | 1440 | 100 % | 100 % | 100 % | 100 % |
| 30 dB | 2880 | 74,27 % | 79,51 % | 82,01 % | 79,69 % |
| 20 dB | 2880 | 56,22 % | 60,31 % | 62,78 % | 61,53 % |
| 10 dB | 2880 | 19,44 % | 30,63 % | 38,40 % | 28,72 % |

En [50 clips de desarrollo](formant_tracking_development_45.csv) de MSWC
español, los cuatro métodos detectaron 1.632 de 4.900 tramas. El total
incluye silencios y consonantes. De 1.476 pares adyacentes con detección,
se cuenta un salto si al menos un formante cambia más de 350 Hz.

| Método (CSV) | Saltos | MAE F1 (11/16) | MAE F2 (12/18) | MAE F3 (8/12) |
|---|---:|---:|---:|---:|
| Por trama (local) | 493 | 15,8 | 46,2 | 38,3 |
| DP (measured) | 174 | 15,8 | 179,0 | 221,2 |
| DP + Kalman (smoothed) | 174 | 13,5 | 166,0 | 226,4 |
| Fusion (fusion) | 207 | 15,8 | 152,2 | 267,7 |

[Núcleos](formant_tracking_nuclei_45.csv): error absoluto medio en Hz
respecto al consenso visual de dos agentes de 4.3.1, no a una medición
humana ni a una trayectoria conocida. Los encabezados indican núcleos
medibles/referencias disponibles. Se toma la mediana de las ternas completas
en tramas enteramente contenidas en el núcleo, con al menos tres y mayoría
estricta. La rejilla se fija desde el inicio del clip, sin recortar primero
por la anotación. No comparar directamente con cifras de otra rejilla.

En el contraste pareado exploratorio a ±100 Hz, F2 pasa de 11/12 a 9/12
y F3 de 8/8 a 6/8 al pasar de selección local a DP. El suavizado no cambia
qué casos superan el umbral. Las medianas del error con DP + Kalman son
27,7 y 43,1 Hz respectivamente: pocos errores grandes afectan a la media.
No se puede inferir precisión fuera de estos núcleos ni generalización
a otros hablantes. El próximo diagnóstico es revisar qué polos elige la
ruta en esas discrepancias antes de cambiar pesos o parámetros.

## Reproducción

Desde la raíz, con el entorno del proyecto y un destino que no exista:

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests -p test_formant_tracking.py
.venv/bin/python scripts/benchmark_formant_tracking.py trained_models/track45_synthetic --synthetic-only
.venv/bin/python scripts/benchmark_formant_tracking.py trained_models/track45_full
```

La última orden requiere el panel local de desarrollo y las dos lecturas
de `trained_models/private_vowels_431`. Se verifican sus huellas antes de
usarlos. No se descargan datos. El benchmark escribe sólo CSV agregados en
un directorio nuevo. Dos ejecuciones completas dieron archivos idénticos.
