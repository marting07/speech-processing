# 4.7: validación acústica controlada de los cuatro seguidores

**Mantener 4.5 como referencia.** A sigue mejor las transiciones en limpio,
pero su ventaja total es de sólo 29 tramas sobre 14.400 y produce 1.041
saltos más. Ninguna variante mejora simultáneamente el acierto y la
continuidad global. No se cambió el método de la aplicación.

## Diseño y referencia

El [protocolo previo](formant_controlled_protocol_47.md) define 240
configuraciones × 3 condiciones de ruido. Se sintetizan en memoria, sin
grabaciones ni entrenamiento. El [generador](../signal_lab/controlled_speech.py)
recorre las cinco vocales, dos inicios, tres longitudes relativas del
tracto, dos F0, dos anchos de banda y dos intensidades de entrada.

1. A 8 kHz, generar 80 ms de fricación o 60 ms de cierre y 20 ms de
   estallido con ruido diferenciado. Para la fuente sonora sumar armónicos
   de fase continua hasta Nyquist, con F0 base 115 o 205 Hz que desciende
   de 105 % a 95 %. Aplicar una realimentación de 0,97 y precalentar la
   fuente y los filtros 50 ms que no se emiten.
2. En los 80 ms siguientes interpolar con peso (1 − cos(πu))/2 para
   u de 0 a 1, desde los centros iniciales del protocolo hasta los de
   la vocal. Dividir los centros por la longitud relativa. Mantenerlos
   los últimos 160 ms. Los anchos de 70/100/140 Hz, nominales o ×1,6,
   comienzan un 25 % más anchos y se estrechan durante la transición.
3. Encadenar tres resonadores calculados muestra por muestra:
   r = exp(−π BW / fs), θ = 2π f / fs,
   y[n] = x[n] + 2r cos(θ)y[n−1] − r²y[n−2].
   Normalizar por RMS estable, aplicar la entrada de 0 o −12 dB que
   converge a 0 dB, y suavizar los extremos de la parte sonora.
4. Usar las semillas 470001+i y 480001+i para inicio y canal, con i
   desde cero. Escalar una misma realización de ruido a 20 y 10 dB
   según las energías de los 240 ms sonoros. Una ganancia común limita
   a 0,9 el pico de las tres versiones, incluida la limpia.
5. Entregar **sólo la onda completa** a la [inferencia de 4.6.2](../scripts/validate_formants_462.py).
   El [evaluador](../scripts/benchmark_controlled_formants.py) compara
   después las cuatro salidas suavizadas con las frecuencias instantáneas
   de los polos en el centro de cada trama (muestra 80j + 119,5).
   Son parámetros conocidos del generador, no picos medidos ni formantes
   de una persona.

## Contabilidad y resultados

De 21.600 tramas de 30 ms con salto de 10 ms, se puntúan sólo las
completamente contenidas en transición (6 por estímulo) o región estable
(14). Las cuatro salidas tienen las mismas 14.292 detecciones: 4.236
y 10.056 respectivamente. Las 108 omisiones son fallos. Fuera del
denominador hay 88 detecciones en 4.320 tramas sin voz y 2.326 en
2.880 tramas que cruzan fronteras.

Acierto = los tres errores absolutos ≤100 Hz en la misma trama.
Ganancias y pérdidas son cambios de fallo a acierto y viceversa respecto
de 4.5. Un salto es un cambio >350 Hz en al menos un formante entre dos
tramas válidas consecutivas de la misma región (12.820 pares).

| Método | Transición / 4.320 | Estable / 10.080 | Total / 14.400 | Acierto | Ganancias / pérdidas | Saltos |
|---|---:|---:|---:|---:|---:|---:|
| 4.5 | 1.786 | 6.195 | 7.981 | 55,424 % | 0 / 0 | 792 |
| A | 2.029 | 5.981 | 8.010 | 55,625 % | 578 / 549 | 1.833 |
| E | 1.784 | 6.179 | 7.963 | 55,299 % | 109 / 127 | 909 |
| F | 1.786 | 6.140 | 7.926 | 55,042 % | 152 / 207 | 1.470 |

| Método | MAE F1 (Hz) | MAE F2 (Hz) | MAE F3 (Hz) | Aciertos F2 y F3 / 14.400 |
|---|---:|---:|---:|---:|
| 4.5 | 27,60 | 143,26 | 214,69 | 8.016 |
| A | 27,37 | 147,07 | 226,65 | 8.037 |
| E | 27,24 | 147,34 | 215,24 | 8.000 |
| F | 27,64 | 150,82 | 222,52 | 7.948 |

El MAE sólo usa detecciones. Con 4.5, exigir también F1 descarta apenas
35 de las 8.016 tramas que cumplen el criterio en F2 y F3.

### Acierto conjunto por condición (%)

| Condición | Tramas | 4.5 | A | E | F |
|---|---:|---:|---:|---:|---:|
| Limpio | 4.800 | 95,67 | 99,38 | 95,52 | 95,67 |
| 20 dB | 4.800 | 50,27 | 49,19 | 50,40 | 49,60 |
| 10 dB | 4.800 | 20,33 | 18,31 | 19,98 | 19,85 |
| /a/ | 2.880 | 62,64 | 61,91 | 62,47 | 62,05 |
| /e/ | 2.880 | 73,65 | 73,99 | 72,74 | 72,78 |
| /i/ | 2.880 | 62,26 | 63,99 | 61,91 | 62,26 |
| /o/ | 2.880 | 42,43 | 41,42 | 42,74 | 41,91 |
| /u/ | 2.880 | 36,15 | 36,81 | 36,63 | 36,22 |

En limpio todos aciertan el 100 % de la región estable y no hay saltos.
Los 178 aciertos netos adicionales de A en limpio proceden de la
transición. A pierde 52 a 20 dB y 97 a 10 dB frente a 4.5.
Con 4.5 el MAE de F3 pasa de 19,63 a 234,06 y 393,81 Hz. En /u/ el
problema no es sólo F3: el MAE agregado de F2 alcanza 369,97 Hz.

Los cortes son marginales y se solapan. En 4.5 el acierto baja de
62,02 a 55,65 y 48,60 % al aumentar la longitud relativa, y de 57,33 a
53,51 % al ensanchar las bandas. Cambia poco entre F0 de 115 y 205 Hz
(55,26 y 55,58 %). Los dos inicios (60,44 y 50,40 %) cambian tanto la
excitación previa como los centros de partida. La entrada débil (57,18 %
frente a 53,67 %) también cambia la energía usada para calibrar el ruido:
no equivale a bajar la entrada manteniendo fijo el ruido absoluto.

No son observaciones independientes: las ventanas se solapan, cada
configuración comparte la fuente entre niveles y no hay múltiples
réplicas de ruido por celda. No extrapolar a hablantes reales ni a
precisión de reconocimiento. El próximo diagnóstico debería separar
la ausencia de candidatos LPC cercanos de los errores de asignación y
suavizado en F2 y F3, especialmente en /u/ y /o/ bajo ruido.

## Reproducción

Desde la raíz, con el entorno existente y directorios de salida nuevos:

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -B -m unittest discover -s tests
.venv/bin/python -B scripts/benchmark_controlled_formants.py trained_models/replay47
.venv/bin/python -B scripts/benchmark_controlled_formants.py trained_models/repeat47
diff -qr trained_models/replay47 trained_models/repeat47
for f in summary factors coverage; do
  cmp "trained_models/replay47/$f.csv" "docs/formant_controlled_${f}_47.csv"
done
```

Se comprueba la cadena congelada hasta [4.6.2](formant_validation_462.sha256)
antes y después de inferir. No se sobrescriben salidas.
Las [pruebas](../tests/test_controlled_formants.py) incluyen respuesta
impulsional analítica, centros y máscaras, SNR pareado, intensidad,
omisiones, saltos, paridad de cobertura y protección de salidas.

Tablas completas: [resumen y SNR](formant_controlled_summary_47.csv),
[factores](formant_controlled_factors_47.csv) y
[cobertura no puntuada](formant_controlled_coverage_47.csv).
En los CSV, voiced suma transition y steady sin unirlas por un salto;
joint100 y upper100 son recuentos, percent corresponde a joint100.
