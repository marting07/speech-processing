# 4.4.7: distribución espectral entre /u/ y /n/

**La potencia de 500 a 1.000 Hz fue menor en /n/ que en /u/ en las mismas
18 de 21 grabaciones a 10, 15 y 20 ms.** En 17 también disminuyó su
proporción del espectro en las tres duraciones. Esta agrupación se exploró
después de observar las 16 bandas. No es una tasa de reconocimiento ni un
detector validado. E y sus parámetros permanecen congelados.

[Protocolo](vowels_protocol_447.md) · [Cobertura](uno_bands_coverage_447.csv) ·
[16 bandas](uno_bands_bands_447.csv) · [Control exploratorio](uno_bands_pooled_447.csv)

## Regiones y cobertura

Se reprodujeron las tablas de [4.4.6](uno_short_446.md). Solo los 30 «uno»
del primer panel disponen de marcas de /n/. En 24 se obtuvo consenso visual
para ambas regiones (IoU ≥ 0,5 por región). Se tomó la última ventana
completa de /u/ (U) y la primera completa de /n/ (N), sin usar las
predicciones para seleccionarlas. El hueco mediano entre las dos regiones
fue de 29 ms. No se presupone que sean segmentos contiguos.

| Duración | Pares U,N | Cabe una ventana intermedia G | Cabe control interior A | P de 4.4.6 sin solapamiento con /n/ |
|---|---:|---:|---:|---:|
| 10 ms | 24 | 24 | 1 | 24/24 |
| 15 ms | 23 | 20 | 1 | 20/23 |
| 20 ms | 21 | 17 | 0 | 15/21 |

En los demás pares P solo cubría parte de /n/. Por eso medir justo después
del núcleo de /u/ no equivale a medir la nasal. El control A, otra ventana
en /u/ a igual distancia de U que U de N, tiene cobertura insuficiente para
separar un efecto específico de la nasal de la evolución normal del sonido.

## Distribución por banda

El [cálculo](../signal_lab/uno_bands.py) conserva el perfil de 4.4.6:
8 kHz, media retirada por ventana, Hamming y FFT propia de 256 puntos.
Los primeros 128 bins se agrupan de ocho en ocho en bandas de 250 Hz,
con extremo superior excluido. Para cada banda se compara la proporción
de potencia q en puntos porcentuales (pp) y la potencia sin normalizar
entre regiones en dB. El factor de escala se cancela al usar ventanas de
igual longitud. No son dB SPL. No se aplica un piso a las potencias nulas.

Las primeras cuatro bandas aportan el 97,95 %, 98,28 % y 98,41 % del
cambio espectral medio en las 21 grabaciones comunes. Es el porcentaje de
la **variación total**, no de la potencia de la señal. La tabla muestra
medianas de cambios por clip; la tabla CSV incluye también las otras 12 bandas.

| Banda (Hz) | 10 ms: pp / dB | 15 ms: pp / dB | 20 ms: pp / dB |
|---|---:|---:|---:|
| 0–250 | +9,81 / +0,19 | +14,18 / +0,07 | +14,47 / +0,10 |
| 250–500 | −2,90 / −1,76 | −6,67 / −2,06 | −6,80 / −2,74 |
| 500–750 | −4,62 / −6,54 | −5,20 / −8,11 | −5,93 / −8,03 |
| 750–1.000 | −1,32 / −8,16 | −1,85 / −7,87 | −1,19 / −9,05 |

La banda inferior gana peso relativo, pero su potencia mediana cambia
menos de 0,2 dB. En cambio, las dos bandas entre 500 y 1.000 Hz pierden
tanto proporción como potencia. Las medianas por banda no tienen que
sumar cero; los cambios por clip sí. Se verificó también que la suma de
los valores absolutos en pp dividida por 200 reproduce la variación total.

## Agrupación exploratoria

Se sumaron las potencias de 500–750 y 750–1.000 Hz antes de calcular el
logaritmo. La DFT directa reprodujo las medianas y los recuentos conjuntos
obtenidos con FFT. No se usaron estos datos para fijar un umbral.

| Ventana | Cambio mediano U→N | Cambio relativo mediano | Disminuye en dB | Disminuye en pp |
|---|---:|---:|---:|---:|
| 10 ms | −6,50 dB | −8,07 pp | 18/21 | 18/21 |
| 15 ms | −8,50 dB | −8,56 pp | 18/21 | 19/21 |
| 20 ms | −8,72 dB | −6,31 pp | 18/21 | 18/21 |

Con las marcas de cada lector por separado la caída en dB se mantuvo en
las tres duraciones en 21/26 y 20/24 grabaciones. No son cohortes nuevas.
En 17 clips cabe G, centrada en el hueco sin etiqueta, en las tres
duraciones. La disminución se repite a las tres duraciones en 11/17
de U a G y en 15/17 de G a N. No se localiza así el instante de transición.

Antes de llevar el resultado al selector, conviene fijar la banda como
hipótesis y contrastarla con marcas independientes de /n/ y con cambios
de igual duración dentro de una misma región. El segundo panel solo
tiene anotaciones vocálicas. Los lectores son agentes de IA y el material
es de desarrollo; no hay validación humana o independiente en esta etapa.

## Reproducción

El [auditor](../scripts/audit_uno_bands.py) verifica el cierre de E, el
perfil anterior, la cohorte y las lecturas privadas. Usar destinos nuevos.
En los CSV, available incluye pares válidos y common la intersección por
comparación, lector y duración. UN, UG y GN indican origen y destino;
control informa U→N en los casos con A y el exceso de cambio absoluto
respecto a A→U. tv_contribution es la media de |Δpp|/200. En pooled los
campos que terminan en all repiten el recuento conjunto, no se suman.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
PY=.venv/bin/python
F=trained_models/private_vowels_447
mkdir -p "$F"
export MPLCONFIGDIR="$PWD/$F/mpl"
shasum -a 256 -c docs/vowels_e_441.sha256
"$PY" -B scripts/audit_uno_short.py "$F/replay446"
diff -qr trained_models/private_vowels_446/run "$F/replay446"
"$PY" -B scripts/audit_uno_bands.py "$F/counts" --coverage-only
cat "$F/counts/coverage.csv"
"$PY" -B scripts/audit_uno_bands.py "$F/check"
for name in bands coverage pooled; do
  cmp "$F/check/$name.csv" "docs/uno_bands_${name}_447.csv"
done
"$PY" -B -m unittest discover -s tests -p test_uno_bands.py
```
