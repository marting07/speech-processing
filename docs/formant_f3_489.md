# 4.8.9: por qué gana el polo equivocado de F3

**Conclusión.** En la transición de /i/ a 10 dB, los candidatos incorrectos
suelen ser más estrechos, tener mayor contraste en la mezcla y recibir
más votos de otros órdenes de Burg. Los tres indicios coinciden en 28/52
errores locales de 4.5 y 26/51 de D. No siempre se trata de un máximo
favorecido por el ruido: a veces el polo es el que la terna correcta
asigna a F2. D reduce la ventaja media del polo incorrecto en pares
idénticos, pero no resuelve la ambigüedad. No se ajustó ningún parámetro.

## Panel y comparación

[Protocolo previo](formant_f3_protocol_489.md) y [origen de las tramas](formant_margins_488.md).
Sólo desarrollo sintético: 48 señales, 288 tramas de transición, 83
viables por método. En cada trama se comparan la terna admisible correcta
de menor coste (C) y la incorrecta de menor coste (I). Acierto conjunto:
cada frecuencia a ±100 Hz de su referencia, inclusive. Se conserva la
comparación si F3 de I está fuera. No se filtra por ancho ni por resultado
del seguimiento. La inferencia recibe sólo la mezcla; las referencias y la
onda limpia sirven para diagnosticar, nunca para seleccionar.

| Resultado local | 4.5 | D |
|---|---:|---:|
| Gana I, falla sólo F3 | 23 | 25 |
| Gana I, fallan F2 y F3, F3 de I usa el índice de F2 de C | 11 | 9 |
| Gana I, otros fallos de F2 y F3 | 18 | 17 |
| Gana C, F3 de I fuera (control) | 13 | 15 |
| Excluidas: F3 de I dentro | 18 | 17 |

Los 52 y 51 errores proceden de 29 configuraciones por método. Son
ventanas solapadas y métodos sobre las mismas señales, no muestras
independientes. La programación dinámica acierta los tres formantes en
7/52 y 8/51 de estos errores locales; la salida final en 2/52 y 4/51.
Son dos mediciones sobre el mismo denominador, no necesariamente las
mismas tramas recuperadas. No son tasas globales del sistema.

## ¿Gana F3 o ganan los otros formantes?

Margen = coste de C menos coste de I. Positivo favorece I. La aportación
de F3 es positiva en **49/52 y 48/51**, frente a 3/13 y 5/15 controles.
En tres errores por método, la ventaja en F1 y F2 compensa una F3 más
cara. En esos tres y en una cuarta trama (configuración/trama: 128/8,
137/10, 138/11 y 139/12; sólo 137/10 tiene margen F3 positivo) es
imposible sustituir sólo F3 por una correcta manteniendo F1 y F2 de I.
En los demás casos (48 y 47), incluso el reemplazo admisible más barato
con F3 correcta encarece la terna. Es una comprobación de la selección
local, no una intervención en el seguimiento ni una exigencia de acertar F2.

| Margen medio en errores | 4.5 | D | Mayor aporte a favor de I, tramas 4.5 / D |
|---|---:|---:|---:|
| Ancho | +0,238 | +0,194 | 17 / 19 |
| Contraste | +0,173 | +0,122 | 10 / 9 |
| MDL | +0,089 | +0,088 | 4 / 12 |
| Rango | −0,027 | −0,026 | 0 / 0 |
| Respaldo entre órdenes | +0,267 | +0,139 | 21 / 11 |
| **F3** | **+0,739** | **+0,517** | |
| F1 y F2 | +0,136 | +0,113 | |
| **Terna** | **+0,875** | **+0,630** | |

Los grupos de errores no son idénticos. Al exigir misma configuración,
trama e índices ordenados de ambos polos de F3 quedan 57 pares: 46
errores comunes, 10 controles comunes y un error de 4.5 que es control
en D. En **43/46** errores comunes D reduce el margen de F3; la media
pasa de 0,791 a 0,551. La diferencia D menos 4.5 se descompone en
−0,150 por respaldo, −0,043 por ancho y −0,047 por contraste, sin cambio
de MDL ni rango. Reducir el margen no equivale a corregir la decisión.

## Qué distingue a los polos

Ventana Hamming de 30 ms cada 10 ms, 8 kHz y preénfasis 0,97. Se mide
en las frecuencias obtenidas de la mezcla, sin volver a buscar polos
en la señal limpia. Contraste diagnóstico = 10 log10 del cociente de
potencias medias espectrales a ±100 y ±500 Hz del polo. No es el coste
ponderado de Consensus. Para la SNR local se suman potencias en ±180 Hz;
se resta el espectro complejo limpio al de la mezcla **antes** de elevar
al cuadrado. Son medianas de diferencias por trama, no diferencias de medianas.

| Mediana C menos I en errores | 4.5 | D |
|---|---:|---:|
| Ancho (Hz) | +92,02 | +103,38 |
| Contraste limpio (dB) | +4,02 | +4,27 |
| Contraste del ruido (dB) | −1,73 | −1,75 |
| Contraste de la mezcla (dB) | −1,58 | −1,60 |
| SNR local (dB) | +3,70 | +3,81 |

- **Ancho.** I es más estrecho en 46/52 y 44/51 errores, frente a 6/13 y
  8/15 controles. La diferencia media de ancho por trama es +107 y +106 Hz;
  dando igual peso a cada configuración, +110 y +111 Hz.
- **Contraste.** En 31/52 y 31/51 errores el contraste limpio es mayor en
  C y el de la mezcla mayor en I. Sólo ocurre en 1/13 y 2/15 controles.
  Sin solapamiento de las bandas de energía de ±180 Hz persiste en 18/32
  y 18/30; las bandas de contraste de ±500 Hz aún pueden solaparse.
  El ruido supera la energía limpia en todas las bandas de C y en 51/52
  y 50/51 de I. La SNR global no describe la banda de F3. Esto no prueba
  que el ruido haya generado un polo.
- **Respaldo.** I recibe más voto en 37/52 y 36/51 errores. Por cada otro
  orden (6, 8, 10, 12) se toma el máximo de max(0, 1 − distancia_Hz/150).
  4.5 suma sobre todos los órdenes restantes; D promedia entre los que
  ofrecen candidatos elegibles para F3, incluyendo votos cero. El coste
  es −0,6 por el voto agregado. No equivale al pico espectral relativo
  al máximo de la trama (`support_db`).
- **Reasignación.** Cuando F3 de I usa el índice exacto de F2 de C, I
  siempre es más estrecho (medianas de diferencia +204 y +216 Hz).
  La inversión de contraste sucede sólo en 1/11 y 1/9. El contraste
  limpio ya favorece a I (−1,32 dB en ambas rutas). Sin esa reasignación
  hay 30/41 y 30/42 inversiones y el contraste limpio favorece a C
  (+4,77 y +4,97 dB). No conviene interpretar todo F3 incorrecto como ruido.
- **Continuidad.** En vecinos inmediatos dentro de la transición se busca
  un candidato admisible para F3 a ±100 Hz del polo central. Sin terna
  cuenta como ausencia. En el mismo orden, C frente a I da 36 frente a
  41 presencias de 88 en 4.5 y 36 frente a 41 de 86 en D. En cualquier
  orden: 44 frente a 49 de 88 y 43 frente a 50 de 86. La mera presencia
  vecina no favorece a C. No identifica una trayectoria móvil.

## Reproducción

Desde la raíz, con dos directorios de salida que no existan:

```sh
set -eu
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests
for dir in trained_models/replay489 trained_models/repeat489; do
  .venv/bin/python -B scripts/audit_f3_competition.py "$dir"
  for f in cases counts metrics shared; do
    cmp "$dir/$f.csv" "docs/formant_f3_${f}_489.csv"
  done
done
diff -qr trained_models/replay489 trained_models/repeat489
```

El auditor comprueba los manifiestos previos y reconstruye las 1.083 filas
de las cuatro tablas de 4.8.8 antes de publicar. Las dos ejecuciones de
4.8.9 coincidieron byte a byte. Salidas:

- [Casos y controles](formant_f3_cases_489.csv): 131 filas. Para contar
  inversiones filtrar por ruta y grupo, exigir `c_clean_contrast > i_clean_contrast`
  e `i_contrast_db > c_contrast_db`. Las potencias son lineales.
- [Conteos y costes](formant_f3_counts_489.csv): los subgrupos se solapan;
  no sumar todas las filas. En controles el líder se calcula a favor de C.
- [Métricas pareadas](formant_f3_metrics_489.csv): potencias en 10 log10,
  no dBFS. `config_delta` promedia primero dentro de cada configuración.
- [Pares idénticos](formant_f3_shared_489.csv): diferencias por término D menos 4.5.

**Siguiente prueba propuesta:** repetir las 48 condiciones limpias con
varias realizaciones nuevas de ruido a 10 dB y semillas registradas,
sin cambiar los costes. Medir por trama la persistencia del error, del
polo por proximidad en Hz, de la inversión de contraste y de la reasignación
de F2. Así se puede separar una coincidencia con el ruido concreto de un
problema de asignación recurrente antes de cambiar el selector.
