# 5.4.2 | Protección de picos del vocoder LPC

Comparación por lotes, sin modificar [5.4](vocoder_54.md), la
[auditoría 5.4.1](vocoder_audit_541.md) ni la reproducción de la app.
Se trabaja sobre la salida del decodificador, no sobre la señal original.
El techo es de **pico de muestra**; no garantiza el pico entre muestras
tras una conversión a analógico o un remuestreo.

[Protocolo previo](vocoder_protocol_542.md) · [Huellas](vocoder_controls_542.sha256)
· [DSP](../signal_lab/peak_protection.py) · [Evaluador](../scripts/benchmark_peak_protection.py)

## Métodos

Sea y la salida flotante después del control RMS de 5.4. No se modifican
la F0 codificada, las decisiones de sonoridad, los filtros ni la fase
del generador. Ninguna variante usa la entrada para calcular su ganancia.

**Global.** Dividir todas las muestras por max(1, max |y|). Es la menor
atenuación constante que garantiza el techo. En aritmética exacta, si ambos
niveles están sobre el suelo del cálculo, el desplazamiento en dB se suma
por igual a bloques vecinos y se cancela al calcular su diferencia.

**Local.** Para cada i con |y[i]| > 1 usar A = 40 muestras antes del pico y
R = 160 después (5 y 20 ms a 8 kHz). Para −A ≤ d ≤ R:

```text
L = A si d < 0; R en otro caso
w(d) = (1 + cos(pi d/L))/2
g_i(i+d) = (1 - w(d)) + w(d)/|y[i]|
g(n) = min(1, todas las g_i que cubren n)
z(n) = y(n) g(n)
```

Fuera de cada soporte la ganancia es uno. En los extremos del clip se
trunca sin mover el centro. En d = 0 la ganancia es como máximo 1/|y[i]|;
el mínimo protege también los picos consecutivos sin multiplicar rampas.
Los flancos tienen pendiente nula en los extremos; donde cambie la rampa
dominante puede cambiar la pendiente. Requiere anticipación, no es un
limitador causal sin retardo. No se aplica recorte duro ni renormalización.

## Reproducción

En la raíz del proyecto, usar directorios nuevos:

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_peak_protection.py'
.venv/bin/python scripts/benchmark_peak_protection.py trained_models/protection542_synthetic
# Sólo con el panel autorizado y sellado de 4.6.2 y requisitos de 5.4:
.venv/bin/python scripts/benchmark_peak_protection.py trained_models/protection542_full --include-dev
```

El modo sintético no necesita el corpus privado. El modo completo reproduce
los controles de 5.4, y los de picos y transiciones de 5.4.1. Sólo escribe
dos tablas agregadas después de las verificaciones. Al ejecutar sobre otro
equipo pueden existir diferencias de redondeo.

- [Protección y F0](vocoder_protection_542.csv): `all` incluye cada panel
  completo y `over` selecciona sólo clips fuera de escala en **5.4**, igual
  para los tres métodos. Si no hay excesos no se crea esa fila. `affected`
  cuenta clips modificados, `over` clips aún fuera de escala. La pérdida
  RMS por clip es 10 log10(Σy²/Σz²); el error de nivel frente al objetivo
  es la media de errores absolutos en dB de bloques activos de 5.4.
  `worst_delta_db` mide el mayor incremento de ese error por clip.
- [Fronteras](vocoder_boundaries_542.csv): V periódico, U sordo activo,
  S silencio. El P95 del salto de muestra incluye todas las fronteras.
  Para parejas activas se mide el error del cambio firmado entre bloques
  de 10 ms frente al cambio de entrada. `max_change_db` mide la máxima
  desviación del cambio firmado frente a **5.4**, no frente a la entrada.
  `changed` cuenta desviaciones y `worse` errores que aumentan en más de
  1e-8 dB. Las celdas vacías indican que no hay datos aplicables.
- `synthetic` reúne niveles emparejados. `combined` añade desarrollo;
  no sumar filas ya agrupadas. Para F0 se comparan por separado los
  paneles: el objetivo sintético es conocido y la voz real tiene como
  referencia YIN de la entrada, no anotaciones. YIN de salida se vuelve
  a calcular si cambian las muestras. Las ventanas son de 40 ms cada
  10 ms, con la misma máscara de 5.4. No son observaciones independientes.

## Resultados y decisión

**La atenuación global es la única que cumple el criterio de conservación
numérica fijado antes de medir.** La local conserva mejor el nivel medio.
Ninguna se activa en la aplicación: se mantienen las dos como experimentos.

Se reprodujeron las 24 filas de 5.4 y los cinco grupos de picos y 45 de
transiciones de 5.4.1. Dos ejecuciones completas produjeron tablas idénticas
byte a byte. De los 820 clips, los 812 sin excesos quedaron idénticos.
En los ocho restantes (cinco limpios, uno a 10 dB y dos de desarrollo):

| Métrica sobre los ocho | 5.4 | Global | Local |
|---|---:|---:|---:|
| Clips / muestras / rachas fuera de escala | 8 / 34 / 13 | 0 / 0 / 0 | 0 / 0 / 0 |
| Pico de muestra máximo | 1,1720 | 1,0000 | 1,0000 |
| Muestras modificadas de 31.360 | 0 | 19.560 | 1.854 |
| Pérdida de RMS mediana (dB) | 0 | 0,469 | 0,070 |
| Pérdida de RMS máxima (dB) | 0 | 1,379 | 0,131 |
| Mediana del error de nivel por clip (dB) | 0,401 | 0,710 | 0,397 |
| Máxima desviación del cambio de RMS (dB) | 0 | 1,42 × 10⁻¹⁴ | 0,888 |

Los ceros siguen siendo ceros con ganancia uniforme. La global empeoró el
error de nivel en los ocho clips, hasta 0,946 dB adicionales. La local lo
redujo en los seis sintéticos y lo aumentó en los dos reales, como máximo
0,045 dB adicionales. No generalizar a otros hablantes desde esos dos casos.

### Continuidad

En las 232 fronteras activas de los ocho clips, la global no cambió
ningún salto de RMS por encima de la tolerancia de 1e-8 dB. La local
cambió 41 y aumentó el error frente a la entrada en 19:

| Pareja | Activas | Cambiaron con local | Empeoraron | Desviación máxima (dB) |
|---|---:|---:|---:|---:|
| Sorda → sonora | 9 | 5 | 0 | 0,461 |
| Sonora → sorda | 3 | 0 | 0 | 0 |
| Sonora → sonora | 201 | 34 | 17 | 0,888 |
| Sorda → sorda | 19 | 2 | 2 | 0,070 |

Las tres fronteras sonora → sorda de este subconjunto pertenecen a
desarrollo. Los cinco cambios sorda → sonora son sintéticos. Conservar
un salto relativo en dB no significa conservar la diferencia absoluta
entre dos muestras; el CSV separa ambas mediciones.

### Tono

Ninguna estrategia perdió aciertos ni cambió la detección de F0. En los
seis sintéticos afectados la global conservó 118/126 aciertos y la local
obtuvo 119/126. En los dos reales ambas mantuvieron la concordancia con
YIN de entrada en 56/62 ventanas con referencia. El desplazamiento máximo
de la estimación en estos dos últimos fue 3,70 cents con la local.

Comprobación exploratoria posterior: el máximo de 1.202,17 cents en limpio
correspondió a la única ventana con cambio mayor de 100 cents. Al repetir
las entradas limpias de `stimuli()`, aplicar `vocoder.decode(vocoder.encode(x))`
y comparar YIN desde los 80 ms antes y después de la protección local,
la /i/ con explosión y ventana centrada en 99,94 ms pasó de 108,00 a
216,27 Hz frente a 213,55 Hz de diseño. YIN corrigió un error de octava;
no se modificó la F0 del paquete. Esto no demuestra una mejora audible.

La distinción práctica es conservar las proporciones de nivel entre
bloques (global) o reducir la intervención sobre el resto de la señal
(local). La comparación no incluye escucha perceptual ni picos
intersample. No se eligieron otros tiempos de ataque o recuperación.
