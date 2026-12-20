# 6.2 | Wiener espectral con estimación local

En este panel, **Wiener mejoró la SNR de las 1.440 mezclas frente al
paso directo**. También superó a la sustracción de potencia en SNR, pero
con mayor mediana de error vocal en las seis condiciones. Contra la
sustracción de magnitud ganó 1.024 veces y perdió 416, principalmente
a 0 dB. No se cambia la entrada del reconocedor.

[Protocolo previo](wiener_protocol_62.md) · [Resultados](wiener_62.csv) ·
[Pares](wiener_pairs_62.csv) · [Filtro](../signal_lab/wiener.py) ·
[Evaluador](../scripts/benchmark_wiener.py) · [Vista](desktop.md#wiener-comparison)

## Reimplementar el filtro

1. Recibir únicamente la mezcla y un intervalo independiente de ruido
   estacionario. No entregar voz limpia, ruido exacto de la mezcla, vocal
   ni SNR nominal al filtro. Conservar los límites de [6.1](enhancement_61.md):
   mono a 8 kHz, pico ≤ 16, hasta 30 s; mínimo una muestra de mezcla y
   400 muestras de calibración. El panel usa 400 **ms** (3.200 muestras).
2. Calcular ambas STFT con las [transformadas propias](../signal_lab/transforms.py)
   y la misma rejilla de 6.1: Hamming simétrica de 240 muestras, centrada
   cada 80, con ceros a los lados. Trabajar sobre 121 bins de frecuencia.
   Para cada bin k, estimar B[k] promediando el módulo al cuadrado de
   las 37 tramas completas de calibración, sin incluir relleno.
3. Para la mezcla Y, formar A[t,k]=|Y[t,k]|². Calcular la potencia local
   P[t,k]=(A[t−1,k]+2A[t,k]+A[t+1,k])/4. Repetir la primera y la última
   trama donde falte un vecino. Se suaviza potencia, no fase. Es una
   comparación fuera de línea: necesita una trama posterior.
4. Si voz y ruido no están correlacionados, para un bin con potencias
   S y B, el error cuadrático esperado de aplicar una ganancia real g
   es (1−g)²S+g²B. Anular su derivada da g=S/(S+B). Usar la estimación
   S=max(P−B,0). Si B=0, elegir 1, incluso en silencio. Limitar la
   ganancia por debajo a 0,10 (−20 dB), como en 6.1. No tomar la raíz
   cuadrada: la ganancia de Wiener multiplica directamente la amplitud.
5. Reflejar ganancias interiores sin duplicar DC ni Nyquist. Multiplicar
   la STFT compleja original de la mezcla por la máscara. Invertir y
   solapar normalizando por la suma de ventanas al cuadrado. Recortar a
   la longitud pedida sin realinear, cambiar el nivel ni recortar picos.

## Comparación controlada

Se reutilizó el [panel 6.1](../signal_lab/enhancement_panel.py) de 240
diseños (48 por vocal), con control limpio y seis condiciones ruidosas
por diseño. Las mismas fuentes y realizaciones se reutilizan entre niveles:
no son hablantes independientes. La SNR mide toda la onda de 320 ms.

Para cada mezcla x=s+n y salida y, la mejora es 10 log10(E(n)/E(y−s)),
con E la suma de cuadrados. Solo al evaluar, reaplicar la máscara de x a s
y n por separado, obteniendo s' y n'. Medir la reducción del ruido
10 log10(E(n)/E(n')) y el error de voz 100 sqrt(E(s'−s)/E(s)).
La reducción no equivale a mejora de SNR: esta última también refleja
la distorsión y su interacción con el ruido.

Medianas por condición. Las dos últimas columnas cuentan señales donde
Wiener mejoró más la SNR que la referencia indicada, de 240 por fila.

| Ruido | SNR inicial | Mejora (dB) | Reducción ruido (dB) | Error voz (%) | vs. magnitud | vs. potencia |
|---|---:|---:|---:|---:|---:|---:|
| Blanco | 0 | 6,62 | 7,23 | 16,61 | 19 | 240 |
| Blanco | 10 | 5,25 | 6,15 | 7,29 | 174 | 240 |
| Blanco | 20 | 3,69 | 4,59 | 2,56 | 234 | 240 |
| Coloreado | 0 | 5,29 | 6,51 | 25,15 | 119 | 240 |
| Coloreado | 10 | 3,82 | 4,77 | 6,55 | 238 | 240 |
| Coloreado | 20 | 2,92 | 3,22 | 1,66 | 240 | 240 |

- Se cumplieron los seis objetivos contra paso directo: mediana positiva y
  mejora estricta en al menos 75 % de las mezclas. Sin picos > 1.
  Error máximo de identidad < 5,0·10⁻¹⁶ con calibración nula y de
  descomposición < 4,5·10⁻¹⁶. No asignar SNR al control limpio.
- Con ruido blanco a 0 dB, Wiener perdió frente a magnitud en 221 casos,
  con desventaja mediana pareada de 0,29 dB. A cambio, la mediana del
  cambio de error vocal fue −9,62 puntos porcentuales.
- Con ruido coloreado a 0 dB las medianas separadas de mejora fueron
  5,29 y 5,23 dB para Wiener y magnitud. No necesariamente corresponden
  a los mismos casos. Al restar primero por señal hubo 119 victorias y
  121 pérdidas; la mediana pareada fue −0,011 dB. No hay ventaja clara.
- En las cuatro condiciones de 10 y 20 dB, la mediana pareada de mejora
  superó a ambas sustracciones. El error vocal mediano fue menor que el
  de magnitud, pero mayor que el de potencia. No es una medición auditiva.
  No se probaron desajustes de calibración, ruido variable, voz real,
  reconocimiento ni hardware. No se seleccionó un método por señal.

## Reproducir

Desde la raíz, en el entorno del proyecto:

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg
tmp=$(mktemp -d)
python3 -B -m unittest discover -s tests -p 'test_wiener*.py' -q
python3 -B -m scripts.benchmark_wiener "$tmp/a" --workers 4
python3 -B -m scripts.benchmark_wiener "$tmp/b" --workers 3
for f in wiener_62.csv wiener_pairs_62.csv; do
  cmp "$tmp/a/$f" "$tmp/b/$f"
  cmp "$tmp/a/$f" "docs/$f"
done
```

Se verifican el [manifiesto](wiener_controls_62.sha256) y la cadena de
6.1 antes y después. Se reproducen y cotejan las 126 filas del CSV previo
sin escribir en él. Los agregados de Wiener tienen 42 filas (7 paneles
por 6 desgloses); las diferencias pareadas, 72 (6 paneles ruidosos por
6 desgloses y 2 referencias). No sumar el total otra vez. En el segundo
CSV se resta referencia a Wiener, por lo que una diferencia de error
vocal negativa favorece a Wiener. Dos ejecuciones locales dieron archivos
idénticos; en otras plataformas pueden variar los últimos dígitos.
