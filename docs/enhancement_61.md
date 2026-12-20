# 6.1 | Sustracción espectral de ruido estacionario

**Resultado:** con ruido de calibración independiente del mismo nivel y
tipo, la sustracción de magnitud redujo más ruido, pero deformó más la
componente vocal que la sustracción de potencia en las seis condiciones.
No se cambia el audio del reconocedor ni se elige un filtro universal.

[Protocolo previo](enhancement_protocol_61.md) · [CSV](enhancement_61.csv) ·
[Procesador](../signal_lab/spectral_subtraction.py) ·
[Demo](desktop.md#spectral-subtraction) · [Evaluador](../scripts/benchmark_enhancement.py)

## Reimplementar

1. Usar la mezcla y un fragmento de ruido solo, sin solapamiento, a
   8 kHz. La API admite de 1 muestra a 30 s de mezcla y de 400 muestras
   (50 ms) a 30 s de calibración. El panel y la vista usan 400 **ms**.
   Sin preénfasis. No pasar al filtro la voz limpia, etiquetas, SNR ni la
   realización de ruido añadida a la voz.
2. Con las [transformadas propias](../signal_lab/transforms.py), obtener
   la STFT de cada entrada. Multiplicar por Hamming simétrica de 240
   muestras, paso 80, centro en 0, 80, 160, etc. Completar extremos con
   ceros. Para estimar el fondo descartar tramas de calibración con
   relleno: exigir centro ≥ 120 y centro + 120 ≤ longitud. A 400 ms
   quedan 37 tramas. En la mezcla conservar todas, incluida la cola.
3. Para cada uno de los 121 bins no negativos calcular B[k] como la
   media temporal de |N[t,k]|^q. Para magnitud usar q=1; para potencia
   q=2. Sea A=|Y[t,k]|^q para la mezcla. Con A positivo usar
   G=max(0,10; (max(0,A−B[k])/A)^(1/q)). Si A=0 usar G=1: la salida de
   ese bin sigue siendo cero. El mínimo de amplitud equivale a −20 dB.
4. Reflejar las ganancias interiores sin duplicar DC ni Nyquist, multiplicar
   por los bins complejos de la mezcla y aplicar la inversa. Así se conserva
   la fase observada. Solapar con la misma ventana y dividir por la suma
   de ventanas al cuadrado. Recortar a la longitud exacta sin limitar picos.
   No es la sustracción interna de los estimadores de polos de fase 4.

## Medir sin confundir atenuación y distorsión

El [generador](../signal_lab/enhancement_panel.py) parte de los 240 diseños
de 4.7 y reproduce las semillas del protocolo. A cada señal limpia s
se añade ruido n con SNR calculada sobre toda la señal, incluido el inicio,
no solo la vocal. Los dos ruidos se generan por separado con el generador
propio. El coloreado usa realimentación 0,85. Se igualan los RMS del ruido
de mezcla y calibración antes de aplicar la misma escala al conjunto.
Cada diseño incluye un control limpio con calibración nula y seis mezclas.
No son 1.680 hablantes ni observaciones independientes.

Para cada mezcla y regla medir contra paso directo. Estimar **una** máscara
en la mezcla. Solo para el diagnóstico, aplicarla por separado a s y n
para obtener s' y n'. Con y = s' + n' y E suma de cuadrados:

- Mejora de SNR = 10 log10(E(n)/E(y−s)). No alinear ni reescalar.
- Reducción del ruido = 10 log10(E(n)/E(n')). No es la mejora anterior:
  esa también incluye el error vocal y su interacción con el ruido.
- Distorsión de voz = 100 sqrt(E(s'−s)/E(s)). Es un error relativo de
  onda, no una escala perceptiva.
- Sin ruido no se define una mejora en dB. Verificar identidad por error
  máximo. Las filas de paso directo sirven de control, no de candidato.

## Resultados sintéticos

Medianas de 240 diseños por fila. Cada par muestra **magnitud / potencia**.

| Ruido | SNR inicial | Mejora SNR (dB) | Reducción ruido (dB) | Error vocal (%) |
|---|---:|---:|---:|---:|
| Blanco | 0 | 6,90 / 4,16 | 8,66 / 4,51 | 25,65 / 14,59 |
| Blanco | 10 | 5,05 / 3,47 | 7,64 / 4,07 | 11,71 / 6,27 |
| Blanco | 20 | 3,09 / 2,59 | 6,18 / 3,34 | 4,85 / 2,25 |
| Coloreado | 0 | 5,23 / 3,43 | 8,16 / 4,21 | 37,50 / 22,32 |
| Coloreado | 10 | 3,11 / 2,58 | 6,45 / 3,37 | 15,40 / 5,74 |
| Coloreado | 20 | 1,93 / 2,02 | 4,76 / 2,54 | 5,34 / 1,53 |

- 12/12 objetivos globales: mediana positiva y al menos 75 % de mejoras
  estrictas. Potencia mejoró 1.440/1.440 mezclas; magnitud 1.434/1.440.
  A 20 dB coloreado, magnitud empeoró dos /a/, tres /e/ y una /o/.
  Percentil 10 de la mejora en esa condición: +0,35 frente a +1,24 dB.
- Ninguna salida con pico > 1. Error absoluto máximo de identidad inferior
  a 5,0·10⁻¹⁶ y de descomposición inferior a 5,6·10⁻¹⁶.
- La calibración tiene tipo y nivel correctos por construcción. El
  control limpio no mide el daño de una calibración contaminada con voz.
  No se ensayaron ruido cambiante, inteligibilidad, dispositivos físicos
  ni reconocimiento. No concluir que el resultado con más dB suene mejor.

## Reproducir

Desde la raíz, en el entorno del proyecto:

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
tmp=$(mktemp -d)
python3 -B -m scripts.benchmark_enhancement "$tmp/a" --workers 4
python3 -B -m scripts.benchmark_enhancement "$tmp/b" --workers 3
cmp "$tmp/a/enhancement_61.csv" "$tmp/b/enhancement_61.csv"
cmp "$tmp/a/enhancement_61.csv" docs/enhancement_61.csv
```

Verificación del [manifiesto](enhancement_controls_61.sha256) y cadena
de 5.7 antes y después. Solo agregados: 7 paneles × 3 rutas × 6 desgloses
(total y cinco vocales) = 126 filas. No sumar el total otra vez. Dos
ejecuciones locales dieron SHA-256
`865d98546f1c0ae606ef6aac46c31e76a383458beb6200bdd2ecdcb3e05a7fde`.
Otras plataformas pueden variar en los últimos dígitos.
