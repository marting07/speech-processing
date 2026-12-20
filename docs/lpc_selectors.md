# Selección adaptativa del orden LPC

Experimento separado de [Formants 4.1](formants41.md). Compara tres selectores
con MDL original, órdenes fijos y dos controles. No sustituye al estimador de
4.1 ni modifica la extracción de características del reconocedor.

## Probar en el laboratorio

1. Abrir **Mode > Signal Laboratory > LPC selectors**.
2. Sintetizar una vocal sostenida o elegir una transición con **Glide to**.
   También se puede importar un WAV sin etiquetas.
3. Elegir **Spectral**, **Geometry** o **Hybrid** y una referencia de comparación.
   Para distinguir el efecto de la regla de selección del de descartar órdenes
   incompletos, comparar también con **Feasible MDL**.
4. Cambiar la pista entre F1, F2 y F3. La gráfica inferior muestra el orden usado
   por cada rama. Los huecos no se interpolan. La vista usa Hamming, Burg,
   asociación temporal y Kalman adaptativo. El ruido opcional solo modifica la
   copia analizada, no la reproducción ni la exportación.
5. En señales sintéticas se añade la referencia discontinua y se calculan
   porcentajes con tolerancia de 100 Hz. En WAV se informa solo de cobertura.

## Reglas

[Implementación DSP](../signal_lab/lpc_selection.py) y [vista](../signal_lab/lpc_selection_view.py).
La entrada de compare es audio mono, frecuencia de muestreo, tiempos y métodos.
No recibe objetivos, F0, SNR, identidad ni etiquetas. Las tablas de evaluación
se calculan **después** de obtener todas las trayectorias. La selección no
mira tramas futuras; el remuestreo y la trama completa requieren su propio
contexto. No es una implementación de audio en directo.

Se reutilizan el remuestreo a 8 kHz, preénfasis 0,97, periodicidad, Hamming,
Burg, FFT y Durand-Kerner propios. El banco contiene órdenes 6, 8, 10 y 12.
En cada trama se pide a la asociación de bandas de 4.1, sin memoria, una
tripleta admisible por orden. Se excluyen órdenes que no la ofrecen. Si no
queda ninguno, el orden es 0 (abstención) y se reinicia la memoria. Los
empates se resuelven por menor orden. Tras seleccionar, se aplica a las raíces
elegidas la misma asociación temporal y Kalman adaptativo que en MDL, con
historia separada para cada rama. La tripleta preliminar puede diferir de la
que elija esta asociación final.

### Spectral

1. Para cada frecuencia k de la FFT del residuo, estimar el contraste C de la
   **potencia de la trama observada**: media en ±100 Hz dividida por la media
   en ±500 Hz. Cada media usa los bins disponibles en la FFT de la trama.
   El denominador tiene piso de 1e-12 del máximo y mínimo absoluto de 1e-30.
2. Peso w = 1 + 0,75 clip(C − 1, 0, 2). Se favorecen picos locales en todo el
   espectro sin indicar dónde se espera F3. También pueden realzarse armónicos y
   ruido. Los pesos son comunes a los cuatro órdenes.
3. Con n = longitud de trama − 12, formar los mismos n residuos predictivos que
   MDL desde la muestra 12 (228 residuos para 30 ms). Calcular la FFT sin ventana
   adicional. Duplicar los pesos unilaterales salvo DC y Nyquist y normalizarlos
   para que sumen uno. E = media ponderada de |FFT(residuo)|²/n. Minimizar
   S = n ln(max(E,1e-30)) + p ln(n). Con pesos uniformes se recupera MDL.
   Es una heurística de ponderación, no un nuevo modelo probabilístico.

### Geometry

Por cada polo de la tripleta preliminar, buscar en el orden adyacente (p±2)
el polo complejo estable de semiplano superior con menor distancia
|Δfrecuencia|/150 + |Δancho|/600 (Hz). Saturar a 2; si no hay polo, usar 2.
Los vecinos no necesitan una tripleta completa. Es una correspondencia local,
no una asignación biyectiva. Sumar las tres distancias y promediar entre
vecinos disponibles en la escala de órdenes. Añadir la suma de anchos/1200
y 0,5 por cada paso de orden desde 6. Minimizar ese coste G.

### Hybrid

Calcular D = 0,8 MDL + 0,2 S. El coste local es (D − mínimo admisible de D)/5
+ 0,25 G. Por cada formante se añade min(|F actual − F anterior|/150, 2),
usando la tripleta preliminar elegida en la trama anterior. Añadir 0,5 si
cambia el orden. No aplicar esos dos términos tras un hueco o al inicio.

**Controles:** Feasible MDL minimiza el MDL original solo entre órdenes admisibles;
Hybrid local elimina los dos términos temporales de selección, no el seguimiento
posterior. Los controles MDL, 8 y 10 originales no se benefician del descarte.

## Protocolo

[Script](../scripts/benchmark_lpc_selectors.py) · [Pruebas](../tests/test_lpc_selection.py) ·
[Desarrollo](lpc_selectors_dev.csv) · [Evaluación nueva](lpc_selectors_fresh.csv)

El desarrollo reutiliza la réplica de [geometría](lpc_geometry.md) y comprueba
los aciertos F3 y detecciones de las tres referencias contra el CSV anterior.
La evaluación nueva cambia objetivos, sentido de recorrido, anchos, F0 y semillas.
Objetivos (F1,F2,F3) en Hz: (735,1430,2670), (307,2210,3140), (488,975,2470),
(478,1870,2720), (352,838,2310), (592,1630,2880). Cada objetivo se sostiene o
transita al anterior en la lista circular. Anchos 81/110/157 Hz y F0 103, 151
o 213 Hz. La semilla se comparte entre niveles de ruido de una misma réplica.

Cada panel incluye 36 señales base de 500 ms, una versión limpia y cuatro
realizaciones gaussianas por nivel de 30, 20 y 10 dB: 468 versiones, 22 464
tramas completas (30 ms, salto 10 ms). Se añaden 672 tramas de controles
compartidos de silencio, seno y ruido blanco o coloreado. No se usan grabaciones
humanas. El generador es compartido y las tramas se solapan.

En desarrollo la primera versión geométrica comparaba tripletas completas;
eligió 12 en 2720/3456 tramas de transición a 20 dB. Se revisó la distancia
polo a polo y el coste de complejidad, y se moderó la ponderación espectral.
La última iteración dio más peso al MDL original en Hybrid. Obtuvo 11 546
aciertos conjuntos con ruido frente a 11 544 de Feasible MDL, con 4292 frente
a 6416 cambios de orden. Se fijaron las reglas antes del panel nuevo.

Desde la raíz, sin sobrescribir resultados:

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
.venv/bin/python -B scripts/benchmark_lpc_selectors.py dev | cmp - docs/lpc_selectors_dev.csv
.venv/bin/python -B scripts/benchmark_lpc_selectors.py fresh | cmp - docs/lpc_selectors_fresh.csv
.venv/bin/python -B -m unittest discover -s tests -p test_lpc_selection.py
```

## Resultados nuevos

Panel nuevo, 20 736 tramas con ruido, igual número por nivel y tipo de señal.
Acierto conjunto = F1, F2 y F3 simultáneamente dentro de ±100 Hz; F3 = solo
la tercera. Ambos usan las trayectorias filtradas y cuentan omisiones como
fallos. Cobertura = tripletas detectadas / tramas. Cambios = cambios de orden
entre pares adyacentes con orden asignado en ambas tramas, sin cruzar huecos
ni señales. Las referencias fijas y MDL asignan orden antes de exigir tripleta;
sus denominadores de cambios pueden diferir. Todos los valores son porcentajes.

| Método | Conjunto | F3 | Cobertura | Cambios |
|---|---:|---:|---:|---:|
| MDL original | 49,84 | 51,10 | 84,31 | 22,99 |
| Fijo 8 | 49,59 | 52,35 | 74,76 | 0 |
| Fijo 10 | 47,56 | 48,61 | 89,85 | 0 |
| Spectral | 53,82 | 55,84 | 99,60 | 34,25 |
| Geometry | 50,78 | 52,58 | 99,60 | 32,14 |
| Hybrid | 54,48 | 56,49 | 99,60 | 20,31 |
| Feasible MDL | 54,13 | 55,90 | 99,60 | 29,52 |
| Hybrid local | 53,61 | 55,48 | 99,60 | 31,28 |

Las ocho ramas acertaron las 1728 tramas limpias y no detectaron tripletas
en las 672 de control. Los controles son los mismos del desarrollo; no son una
segunda prueba independiente. La cobertura por sí sola no mide precisión.

**Qué aporta cada paso:** Hybrid acertó 11 296 tramas con ruido; ganó 1496 y
perdió 534 frente al MDL original. Por señal ganó en 233 de 432, perdió en 67
y empató en 132. Descartar órdenes sin tripleta ya elevó los aciertos de
10 334 a 11 225. El híbrido sumó solo 71 netos sobre ese control. Frente a
Hybrid local sumó 180 y redujo cambios de orden de 6309 a 4096 sobre 20 170
pares. No hay evidencia de que cada término mejore por separado ni de que
la pequeña ventaja sobre Feasible MDL sea estadísticamente concluyente.

**Transiciones a 20 dB**, 3456 tramas de 72 señales:

| Método | Conjunto (%) | F3 (%) | Tripletas |
|---|---:|---:|---:|
| MDL original | 46,24 | 46,79 | 3000 |
| Fijo 8 | 55,30 | 59,66 | 2960 |
| Fijo 10 | 42,71 | 43,11 | 3010 |
| Spectral | 50,55 | 51,01 | 3452 |
| Geometry | 46,64 | 47,14 | 3452 |
| Hybrid | 53,56 | 54,23 | 3452 |
| Feasible MDL | 54,60 | 55,12 | 3452 |
| Hybrid local | 52,29 | 52,75 | 3452 |

En las 3000 tramas detectadas por Hybrid y MDL, el error absoluto medio de
F3 fue 214,53 y 213,08 Hz respectivamente. El mayor número de aciertos no
significa una mejora del error medio en las mismas detecciones. En sostenidas
a 20 dB el mejor acierto conjunto fue de Spectral (65,08 %); a 10 dB ninguna
rama superó 21 % conjunto en sostenidas ni 15 % en transiciones. Conservar
los métodos como opciones experimentales y no sustituir automáticamente 4.1.

En los CSV, joint y f3 son conteos; los sufijos gain y loss indican cambios
de acierto respecto a MDL en la misma trama; win_clips y loss_clips comparan
el número de aciertos por señal. common es el número de detecciones comunes
con MDL; error_hz y base_error_hz son los errores absolutos medios de F3 en
esas mismas tramas para el método y MDL. Los campos sin referencia quedan
vacíos. Las tasas agregadas se obtienen sumando numeradores y denominadores,
no promediando filas ya redondeadas.
