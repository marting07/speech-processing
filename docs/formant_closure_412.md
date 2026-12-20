# 4.12: validación de cinco vocales y cierre de formantes

**Se conserva Burg + Consensus 4.5 + Kalman fijo como referencia.** Ninguna
de las 15 alternativas cumplió los [criterios registrados](formant_closure_protocol_412.md).
La combinación con más aciertos sintéticos no mejoró el consenso en voz real.
Además, el panel real no tiene cinco núcleos medibles con F2 y F3 para cada
vocal. Se cierra la fase 4 sin cambiar algoritmos ni predeterminados.

[Mapa del proyecto](../ROADMAP.md) · [Síntesis controlada](formant_closure_synthetic_412.csv) ·
[MSWC, agregados](formant_closure_real_412.csv) · [Decisiones](formant_closure_decision_412.csv)

## Consultar los resultados

Ejecutar `.venv/bin/python speech_recognition_app.py` y abrir
**Mode > Formant validation 4.12**. No se necesita el corpus para esta vista.

1. Elegir **Synthetic** y cambiar ruido y región. Elegir **MSWC Spanish**
   para consultar el consenso o cada lectura visual por separado.
2. Seleccionar banco (Burg o LPC-E), selector (4.5 o D) y suavizador
   (fijo, R, Q o QR). **Baseline** siempre representa Burg + 4.5 + fijo.
   **Fixed** usa el banco y selector elegidos. **Selected** usa también el
   suavizador elegido. **vs fixed** es la diferencia de aciertos respecto
   a Fixed, no un porcentaje.
3. **Measured** muestra la cobertura del objetivo primario. Los MAE de
   cada formante usan sus propias referencias medibles. **Jumps** indica
   saltos sobre pares adyacentes detectados, no errores sobre referencias.
   Un salto es un cambio >350 Hz en uno o más formantes; sólo se cuenta
   una vez por par. Esta convención coincide con 4.7 y 4.6.2, no con la
   suma de saltos por formante de 4.11.

## Sintético: parámetros conocidos del generador

Se repitieron las 240 configuraciones × 3 condiciones de [4.7](formant_controlled_47.md).
Cada señal aporta seis tramas de transición y catorce estables; no se
crean pares de salto entre regiones. Un acierto exige F1, F2 y F3 dentro
de ±100 Hz en la misma trama. Las omisiones cuentan como fallos.
Cada columna representa una combinación completa, no sólo el suavizador.

| Vocal | Tramas | Burg 4.5 fijo | Burg D Q | LPC-E 4.5 fijo |
|---|---:|---:|---:|---:|
| /a/ | 2.880 | 1.804 | 1.827 | 1.829 |
| /e/ | 2.880 | 2.121 | 2.159 | 2.139 |
| /i/ | 2.880 | 1.793 | 1.821 | 1.827 |
| /o/ | 2.880 | 1.222 | 1.246 | 1.203 |
| /u/ | 2.880 | 1.041 | 1.072 | 1.016 |
| Total | 14.400 | 7.981 (55,42 %) | 8.125 (56,42 %) | 8.014 (55,65 %) |

| Condición | Tramas | Burg 4.5 fijo | Burg D Q | LPC-E 4.5 fijo |
|---|---:|---:|---:|---:|
| Limpio | 4.800 | 4.592 | 4.725 | 4.640 |
| 20 dB | 4.800 | 2.413 | 2.427 | 2.406 |
| 10 dB | 4.800 | 976 | 973 | 968 |
| Transición | 4.320 | 1.786 | 1.942 | 1.949 |
| Estable | 10.080 | 6.195 | 6.183 | 6.065 |

Burg D Q gana 341 y pierde 197 tramas frente a la referencia (+144,
un punto porcentual). Reduce los saltos de 792 a 713 sobre 12.820 pares,
con 14.292 detecciones en ambos. Los MAE F1/F2/F3 pasan de
27,60/143,26/214,69 a 25,00/134,89/205,93 Hz. Sin embargo, pierde tres
aciertos a 10 dB y doce en región estable. Con D fijo hubo 7.982 aciertos:
mantener D y cambiar sólo a Q aporta +143. No se atribuyen los +144
a Q exclusivamente. Las condiciones y regiones se solapan, no se suman.

## Voz real: discrepancia respecto a marcas visuales

Se verificó y reutilizó el [panel sellado de 4.6.2](formant_validation_462.md):
100 clips de un segundo de MSWC español, sólo desarrollo, 20 por vocal,
100 IDs distintos en el panel. No es una nueva cohorte ni una prueba final
con hablantes inéditos. No se añadió ruido a las grabaciones. Las dos hojas
son lecturas ciegas previas de agentes de IA, no anotaciones humanas ni
frecuencias físicas conocidas.

Los lectores marcaron 63 y 65 intervalos; 57 coinciden en tiempo con
intersección ≥50 ms e IoU ≥0,5. Se conserva la media de las frecuencias
cuando ambos las marcaron y discrepan a lo sumo 100/150/200 Hz para
F1/F2/F3. Se evalúa la mediana de las ternas en tramas completas dentro
del intervalo, con mínimo tres ternas y mayoría estricta. Las referencias
ausentes no se cuentan. Una referencia presente sin estimación sí es fallo.

**Objetivo real primario: F2 y F3 simultáneas a ±100 Hz por núcleo.**
Es diferente del objetivo sintético. De 100 grabaciones, 27 tienen ambas
marcas, 21 son medibles y seis cuentan como fallos. La columna medible
es igual en las tres combinaciones que se muestran.

| Vocal | Referencias | Medibles | Burg 4.5 fijo | Burg D Q | LPC-E 4.5 fijo |
|---|---:|---:|---:|---:|---:|
| /a/ | 7 | 5 | 4 | 4 | 4 |
| /e/ | 14 | 11 | 8 | 8 | 8 |
| /i/ | 3 | 2 | 1 | 1 | 2 |
| /o/ | 1 | 1 | 1 | 1 | 1 |
| /u/ | 2 | 2 | 0 | 0 | 0 |
| Total | 27 | 21 | 14 | 14 | 15 |

- **Sensibilidad:** con el lector A, 20/36, 19/36 y 18/36, respectivamente;
  con B, 18/31, 18/31 y 19/31. No se suman ni se tratan como réplicas
  independientes. El acierto adicional de LPC-E en /i/ no confiere una
  ventaja estable. El macro de consenso es 49,52 %, 49,52 % y 56,19 %;
  /o/ pesa tanto como /e/ aunque sólo tenga una referencia.
- **Tres formantes:** hay 25 referencias y 20 núcleos medibles para la
  terna completa. Los aciertos son 12/25, 12/25 y 13/25.
- **Continuidad:** en las 9.800 tramas completas de las grabaciones, las
  detecciones son 3.651, 3.651 y 3.399. Los saltos son 359/3.272,
  332/3.272 y 385/3.042. Estas trayectorias incluyen zonas fuera de los
  núcleos, no son tasas de detección de vocales.
- **Error por formante:** la referencia mide 38/49, 32/44 y 23/29 núcleos,
  con MAE 31,63/134,16/242,91 Hz. Burg D Q obtiene 31,75/174,05/244,14 Hz.
  LPC-E 4.5 fijo obtiene 22,50/67,66/220,31 Hz, pero sólo 37/49 en F1.

**Conclusión:** los criterios acústicos fallan incluso antes del requisito
de cobertura. Además, /i/, /o/ y /u/ no alcanzan cinco núcleos medibles.
No se concluye que el método falle para todos los hablantes de /u/ o sea
perfecto para /o/. No son métricas de reconocimiento de palabras.
La fase 5 puede comenzar sin cambiar el seguimiento de la aplicación.

## Reproducción y controles

El [evaluador](../scripts/validate_formant_closure.py) entrega sólo la señal
al cálculo de los [bancos](../signal_lab/f3_kalman.py) y los
[suavizadores](formant_innovation_411.md). Para cada combinación se
comprueba paridad de la trayectoria fija, incluidas las omisiones. Se
cotejan 144 agregados de Burg fijo para 4.5 y D con 4.8 y el control real
de 4.6.2 frente al consenso y las dos hojas. El comando requiere un
directorio nuevo. Desde la raíz, sin datos privados:

```sh
set -eu
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -q
.venv/bin/python -B scripts/validate_formant_closure.py trained_models/replay412s --synthetic-only
cmp trained_models/replay412s/synthetic.csv docs/formant_closure_synthetic_412.csv
```

Para la reproducción completa se requiere acceso autorizado al corpus
local, FFmpeg para decodificar Opus y los sellos privados originales de
4.3.7 y 4.6.2. No volver a cerrar ni editar el panel. El verificador
histórico comprueba también 210 clips anteriores para descartar duplicados;
no se puntúan. Los audios y las lecturas no se incluyen en Git.

```sh
set -eu
R=trained_models/private_formants_462
shasum -a 256 -c "$R/rules.sha256" "$R/annotations.sha256"
for n in 1 2; do
  d="trained_models/replay412_$n"
  .venv/bin/python -B scripts/validate_formant_closure.py "$d"
  for f in synthetic real decision; do
    cmp "$d/$f.csv" "docs/formant_closure_${f}_412.csv"
  done
done
```

Las dos ejecuciones completas produjeron archivos idénticos. En los CSV,
`gains/losses` comparan con la referencia global y `fixed_gains/fixed_losses`
con el fijo del mismo banco y selector. En voz real el prefijo `upper`
denota F2+F3 y `joint` la terna. Las columnas de trayectoria se repiten
por lector, no deben agregarse entre hojas. En la decisión, `performance_ok`
y `coverage_ok` separan resultados y suficiencia de referencias.
[Pruebas de regresión](../tests/test_formant_closure.py) ·
[Vista de agregados](../signal_lab/formant_results_view.py).
