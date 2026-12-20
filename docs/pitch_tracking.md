# Etapa 3.1: robustez y seguimiento de F0

**Mode > Signal Laboratory > Pitch tracking**. La vista anterior, Pitch comparison,
sigue utilizando los cuatro estimadores originales. No se usan diccionarios, modelos
ni grabaciones anteriores. [Motor](../signal_lab/robust_pitch.py) y
[vistas](../signal_lab/tracking_view.py).

## Uso

1. Generar un Chirp de 110 a 360 Hz, 8 kHz, 1 s, ruido 5 dB, semilla 13.
   La línea discontinua es la referencia, nunca una entrada al detector. No hay
   referencia en WAV. Sin datos suficientes para una trama completa no se estima F0.
2. Elegir **YIN diagnostics**. Arriba se comparan YIN original y YIN+.
   Abajo se indica si fue necesario buscar un mínimo alternativo. Un sí no es un error.
3. **Voicing + fusion** muestra F0 combinada antes y después de rechazar tramas.
   Abajo: tamaño del grupo coincidente, de 0 a 4. No es una probabilidad.
   **Spectral rescue** reconsidera tramas dudosas y está desactivado inicialmente.
4. **F0 + velocity** muestra F0 aceptada y filtrada, con velocidad en Hz/s.
   Q / 1e8 = 1 y R = 9 de inicio. Aumentar Q permite responder a cambios más rápidos;
   aumentar R reduce el peso de la medición. Los cambios se aplican a la vista actual.
5. **Pitch frame** selecciona 20, 30, 40 o 60 ms, independientemente de la ventana
   del espectrograma. El salto y el inicio vienen del último **Apply analysis**.
   Cada vista recalcula desde cero. No es seguimiento continuo de micrófono.

## Qué se calcula

Los [cuatro detectores originales](pitch.md) se reproducen con los mismos núcleos
y se verifican contra la etapa 3 para 20, 30 y 40 ms. En 60 ms se extiende el mismo
procedimiento a tramas más largas sin modificar el módulo original.

- YIN+: si existe el primer mínimo normalizado ≤ 0,15, no cambia. Si no, el original
  selecciona el mínimo global localmente válido ≤ 0,50. La variante elige el primero
  ≤ 0,50 que esté a ≤ 0,09 del mejor valor, antes de interpolar. Es una preferencia
  por períodos más cortos cuando varios son comparables, no una regla por tono real.
- Fusion: autocorrelación, AMDF, cepstrum e YIN+ aportan a lo sumo un voto cada uno.
  Buscar el candidato con más vecinos a ±100 cents, incluido él mismo. Desempatar
  por menor suma de distancias y luego frecuencia mayor. Mediana del grupo en log2 Hz.
  Una sola detección todavía es candidata. Sin detecciones, no hay F0.
- Voiced: exigir autocorrelación normalizada en el retardo propuesto ±1 muestra
  de al menos 0,22 con dos o más votos y 0,36 con uno. Esto estima periodicidad,
  no es una clasificación fonética validada. La recuperación opcional requiere
  autocorrelación ≥ 0,10 y 2|sum x[n] exp(−2πifn/Fs)|² / (N sum x[n]²) ≥ 0,10,
  con f obtenida de la fusión, en tramas sin componente continua.
- Kalman causal con estado [F0, velocidad], transición [[1,dt],[0,1]], H=[1,0].
  dt es el salto real en segundos. La covarianza de proceso es Q ggᵀ con
  g=[dt²/2,dt] y Q=10⁸ Hz²/s⁴. Varianza de medición R=9 Hz². Inicializar con
  [observación,0] y diag(R,250000). Predecir, calcular la ganancia P Hᵀ/(H P Hᵀ+R)
  y actualizar con la innovación. Covarianza en forma de Joseph. Reiniciar al
  perder la observación o ante una innovación absoluta > max(25 Hz, 18 % de la
  medición). No se inventa tono en pausas. Causalidad entre tramas, no latencia cero:
  se necesita la trama completa. El eje temporal representa su centro.

## Reproducción

Desde la raíz, sin acceso a corpus:

```sh
.venv/bin/python scripts/benchmark_pitch.py | cmp - docs/pitch_results.csv
.venv/bin/python scripts/benchmark_pitch_tracking.py | cmp - docs/pitch_tracking_results.csv
.venv/bin/python scripts/check_pitch_rescue.py | cmp - docs/pitch_rescue_results.csv
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests
```

[Comparación de ventanas](../scripts/benchmark_pitch_tracking.py) y [CSV](pitch_tracking_results.csv).
Las filas ALL agregan las filas de detalle dentro de cada grupo; no sumarlas otra vez.
Acierto = diferencia relativa ≤ 5 % **sobre todas las tramas con F0**, incluso las
omitidas en el denominador. Octava: ±100 cents alrededor del doble o la mitad.
MAE en Hz, MAPE y tasa de octavas solo sobre detecciones correctas de sonoridad,
aunque el tono esté equivocado. Falsas alarmas sobre tramas sin F0. change_mae_hz
es el error absoluto medio del cambio de frecuencia entre tramas consecutivas con
F0 válida en ambas, en Hz por salto; no es error de velocidad. En diagnosis no cruza
cambios de rama de YIN. Las tramas solapadas no son observaciones independientes.

## Hallazgos

**Diagnóstico histórico, no validación nueva.** Sobre las 3.600 tramas sintéticas
originales a 5 dB, 3.594 requirieron el mínimo alternativo. Este grupo sumó 782
de los 783 errores de octava originales y 5 de los 6 de YIN+. El primer mínimo
dio el otro error en ambos casos. Acierto: 63,64 % frente a 90,94 %.

**Panel nuevo.** 8 kHz, 560 ms, salto 10 ms, 51 centros comunes por señal:
se recorta simétricamente lo necesario antes de cada método para igualar centros
y estado inicial. Nueve señales principales: cuatro complejos armónicos, un seno,
un complejo sin fundamental, dos barridos y vibrato. Aparte: salto 159→307 Hz,
ráfagas con pausas y tono de 87 Hz. Limpio una vez; 20, 10, 5, 0 y −5 dB con tres
realizaciones gaussianas por señal y nivel, escaladas desde las mismas semillas.
Controles: silencio, ruido blanco, ruido con altas y con bajas frecuencias reforzadas.
Se usa F0 en el centro incluso para tramas que cruzan una transición.

| Trama | Kalman limpio | 10 dB | 5 dB | 0 dB | −5 dB | Falsas alarmas en pausas a 5 dB |
|---|---:|---:|---:|---:|---:|---:|
| 20 ms | 100 % | 99,49 % | 95,35 % | 81,63 % | 8,50 % | 5/69 |
| 30 ms | 100 % | 99,64 % | 98,91 % | 87,51 % | 4,94 % | 6/69 |
| 40 ms | 100 % | 99,85 % | 99,49 % | 89,40 % | 3,12 % | 13/69 |
| 60 ms | 100 % | 100 % | 99,85 % | 90,27 % | 0,73 % | 19/69 |

Las cinco columnas de acierto corresponden al grupo main con puerta estricta
(459 tramas limpias, 1.377 por SNR y ventana); la última es del grupo mixed.
A 5 dB y 30 ms, YIN pasó de 49,60 % y 516 errores de octava a 96,51 % y 5 errores
con YIN+. La fusión dio 98,62 % y Kalman 98,91 %. El error de cambio bajó de 3,94
a 3,25 Hz/salto, pero el MAE de F0 subió de 2,97 a 3,02 Hz. En el salto abrupto,
el acierto bajó de 141 a 140 de 153 tramas con Kalman. A 0 dB el cepstrum solo
logró 96,59 % en main contra 87,51 % con Kalman. Los métodos no dominan en todo.

En 510 controles de 30 ms, la fusión sin puerta dio 104 falsas alarmas y la puerta
estricta ninguna. A −5 dB esa puerta omitió 1.307/1.377 tramas principales.
A 20 ms el límite de dos períodos es 100 Hz, por lo que 87 Hz queda fuera del
rango; no mezclar ese control con main. A 5 dB en 87 Hz, Kalman obtuvo 41,83 %
a 30 ms frente a 86,93 % a 60 ms. No adoptar una única ventana para todos los casos.

**Recuperación espectral, panel separado.** [Script](../scripts/check_pitch_rescue.py)
y [CSV](pitch_rescue_results.csv). Hipótesis posterior al panel principal. Se comparan
ambas puertas a 30 ms con 4 complejos modulados (139, 191, 257 y 347 Hz), 800 ms,
5 semillas nuevas por nivel y controles con filtros distintos. A −5 dB, Kalman
pasó de 115/1.560 a 971/1.560 aciertos (7,37 % a 62,24 %). A 0 dB: 89,42 % a
89,55 %; a 5 dB: 99,68 % ambos. La recuperación añadió 4/390 falsas alarmas en
ruido grave y ninguna en 390 tramas de ruido blanco ni en 390 de ruido agudo.
No extrapolar este resultado a los otros paneles, a hablantes o a fricativas reales.
