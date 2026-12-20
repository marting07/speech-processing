# 4.3.2: ¿dónde cae la ventana de «uno»?

**Resultado principal:** en los tres desacuerdos con el núcleo compartido
había al menos una ventana admisible centrada en él. Ganó una ventana posterior,
con mayor energía y ligeramente menor periodicidad ponderada. Esto localiza el
problema en la puntuación para esos tres ejemplos, no valida una corrección.
Solo hay cuatro referencias temporales de consenso entre 30 clips.

## Muestra y controles

Se verificó el cierre de [4.3.1](vowel_mae_431.md) sobre sus 50 clips y sus
dos lecturas visuales de agentes de IA. De ellos se analizaron solo los 30
«uno» de MSWC español de desarrollo, sin reemplazos, entrenamiento, ajuste,
escucha ni grabación. No hay nuevas referencias humanas. Las etiquetas de
palabra no identifican sus fonemas ni garantizan su integridad.

El diagnóstico no llama a Fusion, Hybrid ni LPC 8. La ruta diagnóstica
reconstruye los candidatos del [localizador original](../signal_lab/vowel_space.py)
y falla si no coincide exactamente con su intervalo o abstención. Hubo
coincidencia en 30/30, con 29 ventanas. En el caso restante, sin marcas de
ningún lector, la racha máxima fue de cuatro tramas válidas: faltó una para
formar una ventana, incluso antes de aplicar la restricción de primera mitad.

| Estado de lectura | Clips |
|---|---:|
| Ninguna marca | 19 |
| Una sola marca | 3 |
| Dos marcas sin suficiente intersección | 4 |
| Dos marcas con acuerdo temporal | 4 |

Se conserva la intersección de al menos 50 ms y el solapamiento de al menos
50 % de la unión. En los cuatro acuerdos, la duración fue de 50 a 60 ms
(mediana 56,5). Ninguna ventana de 70 ms cabe completa en ellos, pero **el
criterio original es el centro**, no la inclusión completa. En dos casos la
ventana toca parcialmente el intervalo; en dos no hay solapamiento. Un centro
quedó dentro y tres después. No contar las 26 referencias insuficientes como
errores ni convertir el 1/4 en tasa poblacional.

Al usar las hojas por separado, el centro cayó dentro en 7/10 para A y 5/9
para B. En dos de los tres desplazamientos quedó fuera de ambas marcas y en
uno dentro de A pero fuera de B. Los lectores no son observaciones adicionales.

## Qué decidió la selección

A 8 kHz, las tramas de 30 ms avanzan 10 ms. Cada una de cinco tramas debe
tener energía sin media de al menos 1 % del máximo y periodicidad normalizada
de al menos 0,5. Solo se admiten centros hasta el punto medio entre la primera
y última trama activas. La puntuación S es la media de E·p en las cinco
tramas. Para descomponerla sin ignorar la covariación:

    S = media(E) × p_ponderada
    p_ponderada = suma(E·p) / suma(E)

Por cada fallo se comparó la ganadora G con la mejor admisible R cuyo centro
estaba en la intersección, sin cambiar la decisión. Las ventajas en dB son
10 log10(G/R) para cada factor y suman la ventaja total por caso. No sumar
las medianas de columnas distintas.

| Tres centros tardíos | Mínimo | Mediana | Máximo |
|---|---:|---:|---:|
| Centro elegido menos punto medio de referencia (ms) | 29 | 65 | 82,5 |
| Puntuación R/G (%) | 84,63 | 85,72 | 98,27 |
| Ventaja por energía (dB) | 0,081 | 0,716 | 0,794 |
| Ventaja por periodicidad ponderada (dB) | −0,069 | −0,047 | −0,005 |

El efecto es pequeño en un caso. No se deduce que prescindir de la energía
mejore la localización, ni que acortar la ventana resuelva los fallos.

## Inicio y posibles transiciones

Estos indicadores son exploratorios: no intervienen en el localizador.

- **Inicio:** potencia en bloques de 2 ms cada 1 ms. Primer bloque de tres
  consecutivos a partir de −20 dB respecto al máximo. Los 30 cruces ocurrieron
  entre 339 y 472 ms (mediana 392,5); ninguno en los primeros 5 ms del archivo.
  En 11 clips se alcanzaron −6 dB en 5 ms o menos tras el cruce; en nueve de
  esos 11 los bloques iniciados entre 25 y 5 ms antes, extremo final excluido,
  quedaron por debajo de −60 dB. Son candidatos para escuchar, no nueve cortes
  confirmados. El silencio añadido antes de una palabra ya truncada ocultaría
  el corte respecto al borde del archivo. No se dispone del contexto original.
- **Cambios espectrales:** tramas Hamming de 30 ms cada 2 ms, FFT propia de
  256 puntos sin preénfasis. Se sigue 10 log10 de la razón de energía entre
  [700,3000) y [100,700) Hz. Dentro de una racha activa y periódica se busca
  la mayor caída respecto al menor de los valores a ±40 ms. En 18/30 hubo
  una caída de al menos 6 dB. En siete el centro quedó más de 20 ms antes
  del valle, en ocho a ±20 ms y en tres más de 20 ms después. Un valle
  no identifica /n/ ni prueba que se seleccionó /o/. La duración y la
  periodicidad exigidas también pueden ocultar transiciones cortas.

**Siguiente control:** dos lecturas humanas independientes de las 30 láminas
con marcas separadas de /u/, /n/ y /o/, sin exigir 50 ms para describir un
nuevo núcleo. La [guía ciega](uno_reader_432.md) no contiene resultados.
Si se autoriza la escucha local, registrarla por separado. No reutilizar
las marcas nuevas como si pertenecieran al cierre anterior.

## Reproducir

El lote privado generado está en `trained_models/private_uno_432/final`.
Solo entregar `blind/` y la guía a los lectores. El orden se reasignó por
SHA-256 de «uno-432:» y el código previo. No publicar los CSV individuales.
El zoom incluye la zona por encima de −50 dB de amplitud de pico con márgenes
de 40 ms. Conserva el espectrograma de 9 ms de 4.3.1 y su paso de 2 ms;
el zoom no aumenta la resolución frecuencial. El código exige otra carpeta
de salida y el cierre original. Omitir `--sheets` para repetir solo las métricas.

```sh
set -e
umask 077
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
P=trained_models/private_vowels_431
U=trained_models/private_uno_432
PY=.venv/bin/python
"$PY" -B scripts/audit_uno_timing.py "$P" "$U/new_run" --sheets
cmp "$U/final/summary.json" "$U/new_run/summary.json"
cmp "$U/final/timing.csv" "$U/new_run/timing.csv"
"$PY" -B -m unittest discover -s tests -p test_uno_timing.py
```

[DSP](../signal_lab/uno_timing.py) · [Auditoría](../scripts/audit_uno_timing.py) ·
[Controles sintéticos](../tests/test_uno_timing.py)
