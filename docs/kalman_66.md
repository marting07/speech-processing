# 6.6 | Kalman espectral para mejoramiento de voz

**Kalman mejoró la SNR de las 1.440 mezclas sintéticas frente a no
filtrar. Wiener lo superó en 1.428.** No se recomienda reemplazar Wiener
sobre este panel. El filtro estima la onda de voz de un solo canal, no
la energía del modo de seguimiento ni la identidad de una palabra.

[Protocolo previo](kalman_protocol_66.md) · [Huellas](kalman_controls_66.sha256) ·
[Resultados](kalman_66.csv) · [Pares](kalman_pairs_66.csv) ·
[Filtro](../signal_lab/kalman_enhancement.py) ·
[Evaluador](../scripts/benchmark_kalman_enhancement.py) ·
[Vista](desktop.md#kalman-enhancement)

## Reimplementar el filtro

1. Recibir únicamente la mezcla y una calibración independiente de ruido
   estacionario, mono a 8 kHz. Límites de [6.1](enhancement_61.md):
   entre 1 y 240.000 muestras de mezcla, entre 400 y 240.000 de ruido,
   pico ≤16. El panel usa 400 **ms** de calibración, no 400 muestras.
2. Aplicar la [STFT propia](../signal_lab/transforms.py) a ambas ondas:
   Hamming simétrica de N=240, centrada cada H=80 muestras con ceros en
   los bordes. Conservar los 121 bins no negativos. Para cada frecuencia
   k estimar R como el promedio de |B|² de las 37 tramas de calibración
   completas. B es el espectro del ruido de calibración, no el ruido
   exacto de la mezcla.
3. Con Y la STFT de la mezcla, formar A=|Y|². Estimar la potencia vocal
   S[t]=max(0,(A[t−1]+2A[t]+A[t+1])/4−R), repitiendo los extremos.
   Como en [Wiener](wiener_62.md), se necesita una trama futura. Es
   un estimador fuera de línea, no un filtro de micrófono en vivo.
4. Para cada bin modelar la voz compleja X[t]=a·X[t−1]+W[t] y la mezcla
   Y[t]=X[t]+V[t]. Usar a=0,7·exp(j·2πkH/N): al mover la ventana un
   salto, una sinusoide centrada en el bin avanza esa fase. La memoria
   0,7 es fija. Aproximar las perturbaciones como no correlacionadas,
   de varianzas Q[t]=(1−0,7²)S[t] y R. Con S constante, Q compensa
   la potencia que se perdería al multiplicar por a. No se conoce
   la dinámica real ni se modelan dependencias entre bins.
5. Iniciar cada señal con predicción m=0 y varianza previa U=S[0].
   En tramas posteriores, predecir m=a·X̂[t−1] y U=0,7²P[t−1]+Q[t].
   Calcular K=U/(U+R); si R=0 elegir K=1, incluso cuando U=0.
   Corregir X̂=m+K·(Y−m). Actualizar la varianza con la forma de
   Joseph P=(1−K)²U+K²R. Comprobar que coincide con (1−K)U.
   Ejemplo: U=3 y R=1 dan K=0,75 y P=0,75. Si la siguiente S es
   cero, U pasa a 0,3675, no a cero.
6. No multiplicar Y por K como si fuera una máscara: si K=0 la salida
   conserva la predicción. Forzar DC y Nyquist reales, completar la
   simetría conjugada y aplicar la ISTFT con solapamiento normalizado
   por la suma de cuadrados de las ventanas. Conservar longitud y nivel.
   No aplicar limitador, umbral inferior de K ni normalización de salida.

## Comparación y límites

El [panel congelado](../signal_lab/enhancement_panel.py) contiene 240
diseños de 320 ms, 48 por vocal. Para índice i usa las semillas 470001+i
(voz), 610001+i (interferencia) y 620001+i (calibración). Se repiten
diseños entre condiciones. No son 1.440 hablantes. Todos los métodos
reciben exactamente los mismos dos intervalos. LMS, NLMS y RLS necesitan
un segundo canal durante la mezcla y se excluyen de esta comparación.

Sea s la voz, n la interferencia e y la salida. Medir el cambio de SNR
como 10·log10(‖n‖²/‖y−s‖²). Solo para evaluar, guardar K de la mezcla,
reiniciar la media y reproducir la recursión con s y n por separado.
Con K fijo la operación es lineal, de modo que y ≈ y_s+y_n. No volver a
estimar K con esos componentes. Medir reducción de ruido como
10·log10(‖n‖²/‖y_n‖²) y error de voz como 100·‖y_s−s‖/‖s‖.

Medianas en 240 mezclas por fila. La diferencia de SNR se calcula por
señal antes de tomar la mediana. La última columna cuenta los pares
donde Kalman superó a Wiener.

| Ruido | Entrada (dB) | Mejora (dB) | P10 (dB) | Reducción (dB) | Error voz (%) | Kalman menos Wiener (dB) | Victorias |
|---|---:|---:|---:|---:|---:|---:|---:|
| Blanco | 0 | 6,39 | 5,71 | 7,05 | 17,73 | −0,23 | 0 |
| Blanco | 10 | 5,03 | 4,03 | 6,02 | 7,87 | −0,22 | 0 |
| Blanco | 20 | 3,46 | 2,23 | 4,49 | 2,87 | −0,22 | 0 |
| Coloreado | 0 | 5,08 | 4,08 | 6,38 | 25,91 | −0,21 | 6 |
| Coloreado | 10 | 3,72 | 2,71 | 4,73 | 7,35 | −0,17 | 2 |
| Coloreado | 20 | 2,78 | 1,69 | 3,23 | 2,01 | −0,12 | 4 |

- Cumplió los seis objetivos frente al paso directo: mediana positiva
  y al menos 75 % de mejoras por condición. No hubo picos >1.
- Frente a sustracción de potencia ganó 1.440 pares, y frente a
  magnitud 839. No hubo empates. Las 30 medianas pareadas por vocal
  y condición fueron negativas frente a Wiener. En las seis condiciones
  la mediana del error vocal adicional fue de 0,31 a 1,34 puntos
  porcentuales frente a Wiener.
- No se aisló la causa de la diferencia. Cambian tanto la predicción
  temporal como el suelo de ganancia de 0,10 que sí utiliza Wiener.
  El solapamiento introduce correlaciones y las frecuencias de la voz
  no tienen por qué coincidir con los centros de los bins. No se midió
  voz real, ruido no estacionario, calidad perceptiva ni reconocimiento.

## Reproducir

Desde la raíz, en el entorno del proyecto:

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg
python3 -B -m unittest discover -s tests -p 'test_kalman_enhancement*.py' -q
tmp=$(mktemp -d)
python3 -B -m scripts.benchmark_kalman_enhancement "$tmp/a" --workers 4
python3 -B -m scripts.benchmark_kalman_enhancement "$tmp/b" --workers 3
for f in kalman_66.csv kalman_pairs_66.csv; do
  cmp "$tmp/a/$f" "$tmp/b/$f" && cmp "$tmp/a/$f" "docs/$f" || exit 1
done
```

El evaluador rechaza destinos existentes. Antes y después comprueba
las huellas de los controles y reproduce las tablas de 6.1 y 6.2
(126+42+72 filas). Se obtuvieron dos ejecuciones locales idénticas,
42 filas de resultados y 108 de pares; no sumar el total a sus vocales.
La última cifra puede variar en otra plataforma. Error máximo de
identidad en los 240 controles limpios <7,22·10⁻¹⁶, de descomposición
<5,56·10⁻¹⁶ y de covarianza <4,18·10⁻¹⁴. No se asigna SNR al control
limpio.
