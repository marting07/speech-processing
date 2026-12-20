# 5.5 | Síntesis cepstral

**Synthesis → Cepstral synthesis...** compara tres maneras de reconstruir
la misma señal. **Full cepstrum + phase** demuestra que el análisis es
reversible con información adicional. **CEP1** genera una señal nueva sin
copiar la fase. **LPC 5.2 + residual** es el control histórico. No se modifica
LPC1 ni se usa el cepstrograma truncado de reconocimiento como decodificador.

## Probar sin micrófono

1. Ejecutar `python3 -m speech_processing` y abrir el menú **Synthesis**.
   Elegir una de las cinco vocales con fricación. Para audio propio, cargar
   antes **Open WAV** y, opcionalmente, **Segment**. Elegir explícitamente
   la sesión o un segmento. Se usa una copia a 8 kHz, de 40 ms como mínimo
   y hasta los dos primeros segundos de la selección.
2. Alternar métodos. Las dos ondas tienen la misma escala y el error RMS se
   mide antes de atenuar. El deslizador muestra el centro de trama sobre
   ambas ondas. El gráfico inferior siempre compara el espectro de entrada
   y su envolvente CEP1, en dB relativos al máximo de la trama. El suelo
   visual es −100 dB; el gris al final indica relleno, no audio adicional.
3. **Play original** y **Play synthesis** comparten una ganancia que limita
   el pico de reproducción de las cuatro pistas a 0,95 sin amplificar.
   **Stop**, cambiar de método, cambiar de fuente o cerrar detiene la escucha.
   Abrir la comparación detiene Kalman en vivo. No hay reproducción automática,
   escritura de WAV ni cambios al diccionario, segmentación o modelos.

## Reimplementación

[Motor](../signal_lab/cepstral.py) · [Transformadas propias](../signal_lab/transforms.py)
· [Vista](../speech_processing/app/cepstral_dialog.py)

1. Sea N = 240, H = 80 y L el número de muestras. Centrar tramas en
   mH desde 0 hasta ceil((L−1)/H)H. Completar con ceros, multiplicar por
   w[n] = 0,54 − 0,46 cos(2πn/(N−1)) y obtener X con la FFT del proyecto.
   No hay banco Mel, DCT ni preénfasis en la ruta cepstral.
2. Calcular c = Re IFFT(log(max(|X|, ε))), con logaritmo natural y
   ε = 10⁻¹² max |X| por trama, acotado por el mínimo normal de doble
   precisión. Para silencio definir c, fase unitaria y nivel a cero.
   El índice de c es una *quefrency* en muestras, no una frecuencia en Hz.
3. **Control con fase.** Recuperar la magnitud como exp(Re FFT(c)).
   Multiplicar por X/|X| donde |X| > 0 y por cero en los demás bins.
   Invertir cada trama, aplicar w de nuevo, sumar solapamientos, dividir
   por la suma de w² y recortar al intervalo original. La magnitud sola
   no determina la onda: x y −x dan el mismo cepstrum real.
4. **Codificación CEP1.** Conservar c[0:13], F0 y el RMS de la trama
   enventanada, ||X||₂/N. Estimar F0 con el [seguimiento 3.1](pitch_tracking.md)
   centrado en la misma rejilla, con ventanas de 320 muestras, sin rescate
   espectral. Usar 80–500 Hz o cero si se abstiene o el nivel es nulo.
   Cabecera: ASCII `CEP1` y L entero sin signo de 32 bits, seguida de
   15 dobles por trama, todo en little-endian. Total: 8 + 120 × tramas
   bytes. Para 2.560 muestras son 33 tramas y 3.968 bytes. El formato es
   experimental, no un objetivo de compresión ni un archivo de modelos.
5. **Decodificación CEP1.** Construir el cepstrum causal d: d[0] = c[0],
   d[q] = 2c[q] para q = 1…12 y cero en el resto. La respuesta de
   fase mínima exp(FFT(d)) tiene el mismo logaritmo de magnitud que el
   recorte simétrico de c. La fase resultante es la del filtro, no la
   fase original ni una estimación iterativa de ella.
6. Interpolar F0 entre centros sonoros, integrar ciclos por trapecios y
   repartir cada pulso entre las dos muestras que rodean el cruce de ciclo.
   Restar F0/fs y ponderar por √(fs/F0). Mezclar con ruido del generador
   propio (semilla 550001) mediante √v y √(1−v), con v la interpolación
   del indicador sonoro. Si no hay trama sonora, usar solo ruido.
7. Calcular la STFT de esta excitación continua. Multiplicar por la respuesta
   compleja de cada trama, igualar su RMS al transmitido y aplicar la misma
   síntesis por solapamiento que en el paso 3. El filtrado es circular
   dentro de cada trama. Igualar RMS por trama no garantiza el mismo nivel
   por salto ni limita los picos de la onda sumada.

## Resultados sintéticos

[Protocolo previo](cepstral_protocol_55.md) · [CSV por vocal](cepstral_55.csv)
· [Controles](cepstral_controls_55.sha256) · [Evaluador](../scripts/benchmark_cepstral.py)

Las 720 señales de 4.7 pasaron los límites de reconstrucción en ambos
controles. Con fase original, el error absoluto máximo fue 1,23 × 10⁻¹⁵
o menor y la relación señal/error mínima fue 299,08 dB. Con el residual
LPC 5.2, el máximo fue 3,05 × 10⁻¹⁴ o menor y el mínimo, 273,29 dB.
No son resultados de síntesis a partir de la envolvente sola.

| Entrada | F0 con fase o LPC 5.2 | F0 con CEP1 | Error de nivel CEP1 | Pico > 1 en CEP1 |
|---|---:|---:|---:|---:|
| Limpia | 5.040/5.040 | 5.013/5.040 | 1,27 dB | 20/240 |
| 20 dB | 5.028/5.040 | 5.015/5.040 | 0,86 dB | 90/240 |
| 10 dB | 4.730/5.040 | 4.875/5.040 | 0,68 dB | 207/240 |

YIN detectó F0 dentro de ±5 % de la curva sintética en 14.903/15.120
ventanas vocálicas de CEP1 (98,56 %). Son ventanas solapadas, no hablantes
independientes. A 10 dB hay más aciertos que al medir el original reconstruido,
pero 207 señales exceden la escala. El exceso se cuenta antes de reproducir:
no se recortan los datos para mejorar la métrica. El error RMS mediano de
CEP1 fue 0,272–0,284 y la peor relación señal/error fue −5,26 dB.
Conservar F0 no implica conservar la forma de onda ni la inteligibilidad.
No hubo escucha, captura, datos reales ni evaluación de reconocimiento.

En el CSV, `rms` y `level` son medianas por señal; `level` resume el error
absoluto medio en dB de bloques activos. `peak` es el peor error absoluto
de muestra, **no** el pico de salida. `jump` es el máximo cambio del error
en fronteras de salto, `ser` la mínima relación señal/error en dB,
`over` el número de señales con pico superior a uno y `hits/windows` los
aciertos y ventanas YIN. Las filas `all` ya incluyen las cinco vocales.

## Repetición

Desde la raíz, con el entorno del proyecto activado. Los directorios de
salida deben ser nuevos; el evaluador comprueba las huellas antes y después.

```bash
export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m unittest discover -s tests -p 'test_cepstral*.py' -v
work=$(mktemp -d)
python -B -m scripts.benchmark_cepstral "$work/first"
python -B -m scripts.benchmark_cepstral "$work/second"
cmp "$work/first/cepstral_55.csv" "$work/second/cepstral_55.csv"
```

En la Mac, Python 3.13.3, los dos CSV fueron idénticos. No exigir identidad
binaria entre plataformas distintas para errores cercanos al redondeo.
