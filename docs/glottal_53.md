# 5.3 | Excitación glotal controlada

Se cambia la fuente sin volver a estimar el tracto vocal. La referencia
es el residual completo de [5.2](lpc_synthesis_52.md), no una medición
directa de la glotis. Se conservan las reflexiones LPC y el desénfasis.
El banco de filtros varía en el tiempo, pero es idéntico entre alternativas.

## Uso

En **Mode > Glottal Excitation** se genera una /a/ a 120 Hz sin micrófono.
Se puede elegir otra vocal, abrir un WAV PCM o tomar una copia de la
grabación actual. Se analizan hasta los primeros 2 s, mínimo 40 ms.

1. Mantener 120 Hz y observar 50 ms. La columna izquierda muestra las
   excitaciones y la derecha las señales filtradas. Cada columna comparte
   escala vertical. La primera fila conserva la señal de referencia.
2. Seleccionar **Rosenberg** y comparar **Play excitation** con **Play LPC
   output**. Cambiar a **Mixed**, poner el ruido a 0 % y pulsar **Apply to
   fixed LPC**: las dos fuentes coinciden. Probar 20 % y 100 %.
3. Cambiar **Target F0** (70 a 400 Hz) y aplicar. La referencia no cambia.
   **Start** y **Span** sólo desplazan la vista; no reinician la síntesis.
   Se escucha el fragmento completo. La interfaz impone una F0 constante
   en todo el fragmento, no detecta segmentos sonoros.
4. Los dB indican el cambio RMS de la salida completa frente a la referencia.
   El adaptador aplica una sola ganancia a las ocho pistas de la comparación,
   como máximo 0,95 de pico. Puede cambiar al recalcular; no afecta las
   métricas. Salir del modo detiene la reproducción.

## Matemática reproducible

[Fuentes](../signal_lab/glottal.py) y [vista](../signal_lab/glottal_view.py)
están separadas. No se usan sintetizadores, filtros o estimadores externos.

1. Calcular una sola vez el paquete LPC de 5.2 y conservar su residual e.
   Sobre la región a reemplazar de duración T, t = n/fs, integrar la F0
   lineal en ciclos: c(t) = f₀ t + (f₁ − f₀)t²/(2T). Usar fase fraccionaria
   u = c − floor(c). No redondear el período ni reiniciar la fase por salto.
2. **Impulsos:** iniciar con un impulso en t = 0. Si se cruza el ciclo m
   entre n y n+1, repartir el impulso en proporciones 1−d y d, con
   d = (m−c[n])/(c[n+1]−c[n]). Es interpolación lineal, no un generador
   ideal limitado en banda.
3. **Rosenberg:** flujo g(u) = (1−cos(πu/0,4))/2 durante la apertura
   (u < 0,4), cos(π(u−0,4)/0,4) durante el cierre (0,4 ≤ u < 0,6) y
   cero el resto del ciclo. Excitar con g[n]−g[n−1], partiendo de cero.
   Restar la media y normalizar a energía unitaria tanto este resultado
   como el tren de impulsos.
4. **Mixta:** generar ruido con el Park-Miller y Box-Muller del laboratorio.
   Restar media y proyección sobre el pulso normalizado p de Rosenberg,
   y normalizar el resultado z. Combinar √(1−b) p + √b z. Así b mide la
   fracción de energía del ruido **antes** de aplicar la envolvente.
5. Medir RMS de e por salto de 10 ms, incluido el bloque parcial. Interpolar
   linealmente entre centros, manteniendo los extremos. Multiplicar cada
   fuente por esta envolvente y ajustar su norma a la de e en la región.
   Si e es nula, mantener silencio. No se iguala la energía de cada trama
   ni la de salida. Decodificar desde el principio con el mismo historial
   inicial y el mismo prefijo sin cambiar los filtros.

## Evaluación

[Protocolo previo](glottal_protocol_53.md) · [Evaluador](../scripts/benchmark_glottal.py)
· [Agregados por vocal](glottal_53.csv) · [Huellas de controles](glottal_controls_53.sha256)

Desde la raíz, con el entorno del proyecto y destinos nuevos:

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests -p 'test_glottal.py'
.venv/bin/python scripts/benchmark_glottal.py trained_models/glottal53_synthetic
# Opcional: panel local autorizado de 4.6.2 y requisitos de 5.2.
.venv/bin/python scripts/benchmark_glottal.py trained_models/glottal53_full --include-dev
```

El segundo comando sólo genera las filas sintéticas. El tercero requiere el
panel sellado, MSWC español y FFmpeg para decodificar Opus. No escribe audios
ni identificadores. Se realizaron dos ejecuciones completas con CSV idénticos
en este entorno. Las 820 señales pasaron los controles numéricos, con 3.280
salidas incluyendo la referencia. El peor error relativo de energía en las
sustituciones fue 7,23 × 10⁻¹⁶.

### Periodicidad de salida

Porcentaje de ventanas en que YIN midió una F0 a ±5 % del objetivo.
Se cuentan como fallos las no detectadas. Cada condición sintética tiene
240 señales y 5.040 ventanas, conservando los 80 ms iniciales sin sustituir
y midiendo sólo los 240 ms siguientes. Se suministra la curva de F0 de
4.7, incluso con ruido. En desarrollo se impone 150 Hz y no se puntúa el
residual porque se desconoce la F0 original.

| Panel | Ventanas | Residual | Impulsos | Rosenberg | Mixta |
|---|---:|---:|---:|---:|---:|
| Limpio | 5.040 | 100,00 % | 96,85 % | 98,57 % | 97,70 % |
| 20 dB | 5.040 | 99,76 % | 97,26 % | 99,11 % | 98,02 % |
| 10 dB | 5.040 | 93,85 % | 98,49 % | 99,82 % | 98,41 % |
| Desarrollo | 3.569 | No aplica | 89,35 % | 91,34 % | 87,87 % |

### Nivel de salida

Cambio mediano RMS en dB en la región sustituida, frente al original.
Entre paréntesis, número de señales completas con pico absoluto mayor de 1
antes de la atenuación de escucha. El residual de referencia también supera
ese límite en una grabación de desarrollo.

| Panel | Impulsos | Rosenberg | Mixta |
|---|---:|---:|---:|
| Limpio | +1,75 (149) | +7,88 (224) | +7,16 (228) |
| 20 dB | +1,92 (137) | +8,13 (221) | +7,43 (226) |
| 10 dB | +1,71 (168) | +7,82 (223) | +7,21 (230) |
| Desarrollo | +0,78 (20) | +6,83 (39) | +6,27 (37) |

Rosenberg obtuvo más aciertos de F0 entre las tres sustituciones, pero con
mayor cambio mediano de nivel. Igual energía de excitación no implica igual
energía después de un filtro selectivo en frecuencia. No hay una evaluación
perceptual ni prueba de eliminación de ruido. El control de 150 Hz también
sonoriza consonantes: no mide conservación del tono natural, reconocimiento
ni inteligibilidad. Las pruebas de escucha se hicieron con el adaptador
simulado. No se cambia el sintetizador anterior ni se adopta una fuente
como predeterminada para reconocimiento.
