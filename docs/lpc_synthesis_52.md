# 5.1 y 5.2 | Filtro inverso y reconstrucción LPC

## Protocolo fijado antes de medir

Hipótesis: con el residual completo y los coeficientes de reflexión por
salto se puede reconstruir sin desfase, incluso al cambiar el filtro.
No se busca optimizar parámetros ni sustituir la síntesis anterior.

- 8 kHz, orden 12, Hamming simétrica de 30 ms, salto 10 ms, preénfasis
  0,97 y carga relativa 0,000001. Aritmética de doble precisión.
- Control de 4.7 sin cambiar semillas: 720 señales (5 vocales, 48 por
  vocal y condición: limpia, 20 y 10 dB). Además, las 100 grabaciones
  autorizadas de desarrollo de 4.6.2, 20 por vocal objetivo, completas.
  Sin anotaciones, entrenamiento, reservas ni selección de casos.
- Aprobar por señal: misma longitud, valores finitos, cada reflexión
  de módulo menor que uno, error absoluto máximo y error de salto en
  fronteras de bloque hasta 1e-8 en amplitud PCM normalizada, relación
  señal/error de al menos 140 dB en señales no silenciosas. En silencio
  exigir reconstrucción exacta. No promediar para ocultar fallos.
- Medir también ganancia de predicción sobre la entrada preenfatizada y
  un control con residual redondeado a 16 bits con escala de pico por
  señal. Son diagnósticos, sin umbral ni selección de ganadores. Contrastar
  con un filtro conocido, silencio, impulsos, cambios y colas parciales.

## Uso

En `Mode > LPC Analysis and Synthesis` se inicia un deslizamiento de /a/
a /i/ sin micrófono. Seleccionar una vocal y pulsar **Generate**, abrir
un WAV PCM entero de hasta 30 s (8 a 48 kHz, estéreo promediado) o usar
**Use current recording** para tomar una copia del audio de reconocimiento.
El laboratorio no modifica ni guarda esa grabación.

1. Escoger orden (1 a 24), inicio y duración (50 a 2.000 ms, limitada
   por el final disponible). **Apply settings** vuelve a analizar el
   fragmento desde reposo. No es un zoom de un cálculo previo. Los tiempos
   se muestran respecto al archivo; no hay remuestreo en la vista.
2. Probar 50 ms de /a/ para localizar los pulsos del residual. Comparar
   las tres curvas a la misma escala; el error se amplía por separado.
   Los botones de escucha usan la misma atenuación para las tres pistas,
   con pico máximo 0,95. No se usa esa ganancia en las métricas.
3. Activar **16-bit residual** y aplicar. Observar el cambio de escala del
   error y de la relación señal/error. La pista residual y su ganancia de
   predicción corresponden ahora a la versión cuantizada. **Stop** o salir
   del modo detiene la reproducción. No cambia el botón histórico de LPC.

## Reimplementación

En [el módulo DSP](../signal_lab/lpc_synthesis.py) sólo se emplean operaciones
elementales con vectores. Para una señal x y frecuencia fs:

1. Calcular u[n] = x[n] − α x[n−1], con historia inicial cero. Sin
   preénfasis, α = 0. Redondear L = 0,030 fs y H = 0,010 fs a muestras.
2. Para cada inicio jH menor que la longitud, tomar L muestras desde
   jH − floor((L−H)/2) con ceros fuera de rango. Multiplicar por
   0,54 − 0,46 cos(2πn/(L−1)). Dividir por el pico para estimar; no
   aplicar la ventana ni la escala a la señal que se va a filtrar.
3. Acumular r[k] = Σ w[n] w[n−k] sobre el solapamiento válido, desde
   k = 0 hasta p. Dividir todos los retardos por r[0]. Si la trama es
   silencio, usar p reflexiones nulas. Si no, iniciar E = 1 + 10⁻⁶ y
   el vector a vacío. Para i de 1 a p calcular por Levinson-Durbin:

   ```text
   k_i = -(r[i] + sum(a[m] r[i-m], m=1..i-1)) / E
   a   = concatenar(a + k_i invertir(a), k_i)
   E   = E (1 - k_i²)
   ```

4. **5.1.** En el bloque jH hasta el siguiente salto, truncando el último,
   obtener e[n] = u[n] + Σ a[m] u[n−m]. La historia sigue entre bloques.
   Guardar e, reflexiones, H y α. No se descartan bordes ni silencios.
5. **5.2.** Recuperar a desde las reflexiones con la misma actualización.
   Desde reposo, v[n] = e[n] − Σ a[m] v[n−m], después
   y[n] = v[n] + α y[n−1]. No se consulta x ni se reinician estados entre
   saltos. El análisis usa contexto futuro; no es un códec en tiempo real.
6. Control Q16: P = max |e|, códigos = redondear(32767 e/P), reconstruir
   con códigos × P/32767. Si P es cero no hay cambio. Se conserva la escala
   y no se cuantizan las reflexiones. No es una medida de tasa de bits.

Para d = y − x se publica el peor pico, RMS y salto |d[jH] − d[jH−1]|
de cada grupo. El último mide discontinuidad **añadida**, no penaliza
el salto natural de la voz. SER = 10 log10(Σx²/Σd²); ganancia de predicción
= 10 log10(Σu²/Σe²). Sin energía de referencia la razón no está definida;
con error cero y referencia no nula es infinita. Una reflexión de módulo
menor que uno verifica estabilidad del filtro de esa trama, no garantiza
estabilidad para toda secuencia arbitraria de filtros variables.

## Reproducción

Desde la raíz en el entorno del proyecto, usando destinos nuevos:

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests -p 'test_lpc_synthesis.py'
.venv/bin/python scripts/benchmark_lpc_synthesis.py trained_models/lpc52_synthetic
# Opcional, sólo con el panel de desarrollo autorizado y sellado:
.venv/bin/python scripts/benchmark_lpc_synthesis.py trained_models/lpc52_full --include-dev
```

El [evaluador](../scripts/benchmark_lpc_synthesis.py) verifica los controles
anteriores. La opción privada requiere MSWC español, FFmpeg para decodificar
Opus y los sellos locales de 4.3.7 y 4.6.2. Comprueba la firma de las 210
grabaciones previas y su disyunción, pero sólo evalúa las 100 de 4.6.2.
No usa marcas ni exporta identificadores. La unidad es la señal completa;
las tres versiones de ruido comparten fuente y no son réplicas independientes.

## Resultados

[CSV por vocal y condición](lpc_synthesis_52.csv). La fila «all» se calcula
sobre las señales, no sobre las medianas de las cinco vocales. En voz real
la vocal es la etiqueta objetivo de la palabra, no un recorte del núcleo.

| Panel | Cumplen | Pico de error máximo | SER mínima (dB) | Ganancia mediana (dB) | SER Q16 mediana (dB) |
|---|---:|---:|---:|---:|---:|
| Limpio | 240/240 | 3,05 × 10⁻¹⁴ | 273,29 | 10,97 | 78,76 |
| 20 dB | 240/240 | 8,88 × 10⁻¹⁶ | 302,59 | 4,44 | 84,54 |
| 10 dB | 240/240 | 6,66 × 10⁻¹⁶ | 305,20 | 2,11 | 85,92 |
| Desarrollo real | 100/100 | 1,60 × 10⁻¹⁴ | 279,98 | 8,34 | 68,89 |

Peor salto añadido: 4,03 × 10⁻¹⁵ o menos. Máximo |k| observado:
0,999834 (redondeado). Tres ejecuciones locales dieron CSV idénticos;
otros entornos pueden diferir en redondeo. La menor ganancia con ruido
indica que el predictor explica menos energía. La reconstrucción sigue
siendo precisa porque se transmite el residual completo, **incluido el
ruido**. No se demuestra eliminación de ruido, recuperación de la fuente
glotal física, inteligibilidad ni mejora del reconocimiento. Las pruebas
de reproducción usan un dispositivo simulado, no una evaluación de escucha.
