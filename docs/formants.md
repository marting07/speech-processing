# Etapa 4: modelo fuente-filtro y formantes

Abrir **Mode > Signal Laboratory > Formants**. Seleccionar una vocal en **Start**,
elegir **Hold** para sostenerla o una segunda vocal en **Glide to** y pulsar
**Synthesize vowel**. La síntesis sustituye solo el búfer temporal del laboratorio.
No se reproduce automáticamente. **Play view** reproduce hasta dos segundos;
**Export new WAV** guarda la señal completa como PCM16 mono. Para usar un WAV propio
y autorizado, importarlo sin pulsar síntesis: desaparecen las referencias generadas.

## Experimentos interactivos

1. Empezar con /a/, F0 de 120 Hz, 1000 ms, orden 8. **LPC envelope** superpone
   magnitud de la trama preenfatizada y envolvente LPC en dB relativos, cada una
   normalizada por su máximo. Las líneas continuas marcan los polos estimados,
   las punteadas los objetivos del generador. Mover **Frame** para cambiar el instante.
   Subir F0 y volver a sintetizar: el espaciado armónico cambia, aunque los objetivos
   de resonancia no. No identificar armónicos individuales con formantes.
2. **Vowel triangle**: F2 horizontal y F1 vertical, ambos invertidos. Pulsar en el
   mapa cambia F1 y F2 de partida y sintetiza con los demás controles actuales.
   Mantener al menos 180 Hz entre resonancias. El marcador sólido es la trayectoria
   filtrada en la trama elegida. El círculo vacío muestra el objetivo si se conoce.
   Las etiquetas no son predicciones ni se usan para seleccionar polos.
3. Generar /a/ hacia /i/. **Kalman tracks** muestra mediciones, trayectorias
   y referencias; **Bandwidths** muestra los anchos derivados de los radios sin
   suavizarlos. El resumen indica valores LPC de la trama, no los suavizados.
   Los huecos son abstenciones, no ceros. Para cambiar el encuadre, usar **Apply
   analysis**. Esta vista fija Hamming y preénfasis; no cambia las otras vistas.
4. Probar órdenes 6, 8, 10, 12 sobre exactamente el mismo audio. El predeterminado
   local es 8 por su desempeño en el panel de desarrollo limpio y a 30 dB. No cambia
   el orden del reconocedor. El análisis acepta tramas de 20–40 ms y saltos de 5–15 ms.

## Modelo sintético

[Generador](../signal_lab/vocal_tract.py). Los siguientes objetivos en Hz son ejemplos
de diseño, no promedios clínicos, poblacionales o dialectales del español.

| Vocal | F1 | F2 | F3 |
|---|---:|---:|---:|
| a | 750 | 1350 | 2600 |
| e | 490 | 1900 | 2650 |
| i | 290 | 2250 | 3050 |
| o | 510 | 950 | 2500 |
| u | 330 | 820 | 2350 |

1. A 8 kHz sumar cosenos en los múltiplos enteros de F0 estrictamente por debajo de
   Nyquist. Aplicar s[n] = pulsos[n] + 0,97 s[n−1] para dar caída espectral a la fuente.
   Esto es un modelo periódico simplificado, no una simulación fisiológica.
2. Para cada frecuencia F y ancho B, radio r = exp(−πB/Fs) y ángulo θ = 2πF/Fs.
   Encadenar tres resonadores y[n] = x[n] + 2r cos(θ)y[n−1] − r²y[n−2].
   Por defecto B = 70, 100, 140 Hz. F interpola linealmente entre los extremos
   a lo largo de la duración; B es constante. Descartar 100 ms de calentamiento,
   fundir 10 ms en ambos bordes y ajustar el pico a 0,6.
3. Las referencias se conservan aparte. El [estimador](../signal_lab/formants.py)
   solo recibe muestras, tasa, duración de trama, salto y orden; no conoce ni la
   etiqueta, ni F0, ni las frecuencias o anchos del generador.

## Estimación

- Para PCM de más de 8 kHz, interpolar a 8 kHz con sinc centrada de corte 3760 Hz y
  ventana coseno, normalizada por muestra. Esto se hace solo en memoria y para la vista.
  No se promete recuperar resonancias sobre 3750 Hz. Preénfasis x[n]−0,97 x[n−1],
  tramas completas, sustracción de la media y Hamming simétrica. Tiempo en el centro.
- Calcular autocorrelaciones por productos escalares. Resolver las ecuaciones LPC
  mediante Levinson-Durbin, iniciando el error con R[0](1+10⁻⁸). En cada orden i,
  κ = −sum(a[j]R[i−j], j=0..i−1)/E; actualizar el vector extendido con κ veces
  su reverso y E por (1−κ²). Denominador A(z) = 1 + sum a[k]z^(−k). La envolvente
  usa sqrt(E/N)/|A| sobre 1024 puntos de la FFT propia.
- Durand-Kerner resuelve z^p A(z): inicializar p puntos sobre radio 1,1 con desfase
  angular de 0,31 intervalos. En paralelo para cada raíz restar P(zᵢ)/producto(zᵢ−zⱼ,
  j distinto de i). Máximo 96 iteraciones; exigir paso máximo < 10⁻⁹ y residuo
  máximo < 10⁻⁸. Si no converge se omite la trama. Sin solucionador de raíces externo.
- Tomar polos complejos estables del semiplano superior. F = Fs arg(z)/(2π),
  B = −Fs ln|z|/π. B caracteriza el polo, no el ancho medido sobre la suma
  de picos superpuestos. Filtrar F de 100 a 3750 Hz y B de 10 a 600 Hz.
  Retener los tres más estrechos, ordenar por F y exigir separación ≥ 100 Hz.
  Exigir desviación de señal > 10⁻⁵, autocorrelación normalizada máxima ≥ 0,35
  entre retardos 16 y min(N/2,100), y magnitud local en ±180 Hz de cada polo
  no inferior a −45 dB del máximo. Son heurísticas: pueden omitir vocales o
  asociar armónicos y ruido a polos incorrectos, especialmente F3.
- Estado Kalman [F1,F2,F3,v1,v2,v3], transición [[I,dt I],[0,I]] y
  G = [dt² I/2; dt I]. Q = 4·10⁹ GGᵀ, R = 400 I, P inicial diagonal
  con 400 por frecuencia y 10⁶ por velocidad. Tres actualizaciones escalares
  independientes con covarianza de Joseph. Reiniciar sin triplete, con innovación
  superior a 350 Hz o pérdida del orden de las frecuencias. Es un banco de tres
  trayectorias de velocidad constante sin correlación cruzada aprendida. No interpola
  pausas ni se usa para la identificación de hablantes.

## Reproducción y resultados

[Interfaz](../signal_lab/formant_view.py) · [Benchmark](../scripts/benchmark_formants.py)
· [CSV](formant_results.csv) · [Pruebas](../tests/test_formants.py)

```sh
.venv/bin/python -B scripts/benchmark_formants.py | cmp - docs/formant_results.csv
QT_QPA_PLATFORM=offscreen .venv/bin/python -B -m unittest discover -s tests
```

Tramas de 30 ms y salto de 10 ms; 50 tramas por señal de 520 ms. Acierto conjunto:
los tres errores absolutos ≤ 100 Hz en la misma trama; las omisiones son fallos.
MAE por frecuencia y ancho solo en tripletes detectados. BW no se filtra, por eso
se repite en ambas filas. change_mae_hz es el error absoluto medio del cambio
por salto entre pares válidos consecutivos y sobre los tres formantes. No sumar
las filas ALL a sus componentes. No interpretar tramas solapadas como hablantes.

- static: cinco vocales, F0 de 105, 145 y 215 Hz; una toma limpia y tres realizaciones
  gaussianas por nivel. Mismo audio para todos los órdenes y tratamientos.
- glide: las 20 transiciones dirigidas entre vocales distintas, F0 de 133 Hz.
- control: silencio, seno, ruido blanco y tres ruidos con agudos reforzados.
- extra: tres tripletes no usados en el diseño de los preajustes, anchos 85/125/175 Hz,
  F0 de 117, 176 y 238 Hz, otras semillas. Comparte modelo generador: no es voz real.

Acierto conjunto con Kalman en vocales estáticas, 750 tramas limpias y 2250 por SNR:

| SNR | Orden 6 | Orden 8 | Orden 10 | Orden 12 |
|---|---:|---:|---:|---:|
| Limpio | 98,67 % | 100 % | 100 % | 93,33 % |
| 30 dB | 33,60 % | 75,69 % | 70,58 % | 69,42 % |
| 20 dB | 1,38 % | 38,76 % | 53,87 % | 57,29 % |
| 10 dB | 0 % | 13,91 % | 6,27 % | 17,96 % |

A orden 8, en estáticas limpias el MAE de F1/F2/F3 filtradas fue 12,40/13,54/9,53 Hz;
en anchos fue 36,68/22,30/16,55 Hz. En las 1000 tramas de transición limpia, todas
dentro de tolerancia, Kalman redujo el error del cambio de 3,62 a 2,93 Hz por salto
pero F1 pasó de 10,52 a 11,13 Hz de MAE. No hubo tripletes en 300 controles por
orden. El panel extra con orden 8 y Kalman dio 450/450, 340/450, 245/450 y 56/450
aciertos (limpio, 30, 20 y 10 dB). La alta sensibilidad al ruido y los errores de
anchura impiden concluir que estos resultados se generalicen a grabaciones humanas.
