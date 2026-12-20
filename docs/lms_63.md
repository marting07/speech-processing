# 6.3 | Cancelación adaptativa de ruido con LMS

**La referencia importa.** El LMS con referencia sincronizada mejoró la
relación señal/ruido (SNR) en 1.192 de 1.440 mezclas. Con una referencia
independiente del mismo tipo solo mejoró 134. La reducción de interferencia
no garantizó una salida más fiel: con ruido coloreado a 20 dB empeoraron
226 de 240 casos incluso con la referencia sincronizada.

[Protocolo previo](lms_protocol_63.md) · [Resultados](lms_63.csv) ·
[Filtro](../signal_lab/lms.py) · [Panel](../signal_lab/adaptive_panel.py) ·
[Evaluador](../scripts/benchmark_lms.py) · [Vista](desktop.md#lms-noise-cancellation)

## Dos canales, no una calibración

El canal primario d[n]=s[n]+v[n] contiene voz e interferencia. El auxiliar
x[n] observa la fuente de esa interferencia antes de su propagación. No es
la interferencia exacta ni una estimación de su espectro. Se necesita
durante toda la señal y está sincronizado muestra a muestra. Un fragmento
previo de ruido solo, como el de 6.1 y 6.2, no proporciona esa información.

1. Reproducir los 240 diseños de 4.7 (48 por vocal) a 8 kHz, 320 ms,
   semilla 470001+i. Generar x con semilla 630001+i y el control con
   640001+i. Para ambos usar el [generador de 6.1](../signal_lab/enhancement_panel.py):
   ruido blanco o coloreado por r[n]=b[n]+0,85 r[n−1], descartar 160
   muestras iniciales, quitar media y ajustar RMS a uno.
2. Crear v filtrando x con un FIR de ocho coeficientes:
   (0; 0; 0,8; −0,32; 0,12; 0; 0; 0,23). La primera llegada se retrasa dos
   muestras. Multiplicar v por RMS(s)/RMS(v) y por 10^(−SNR/20).
   Para cada diseño escalar conjuntamente s y sus seis mezclas a un pico
   máximo de 0,9. Conservar el RMS de los auxiliares. Variar el nivel en
   el canal primario, no en el auxiliar.
3. Cada mezcla se usa dos veces: con x y con el control independiente.
   Se comparte la misma voz y la misma realización de interferencia.
   No son muestras independientes ni grabaciones de personas. Ejecutar
   además 240 controles limpios con referencia cero.

## Recurrencia desde cero

Minimizar el error cuadrático instantáneo e²/2. Su gradiente respecto
de los pesos es −e·u. Empezar con 12 pesos y 12 muestras de memoria a
cero. Para cada muestra, en este orden:

1. Desplazar el historial e insertar x[n] para obtener
   u[n]=(x[n], x[n−1], …, x[n−11]).
2. Predecir la interferencia p[n]=w[n]ᵀu[n].
3. Emitir e[n]=d[n]−p[n]. Esta es la señal que se escucha.
4. Actualizar w[n+1]=w[n]+0,001·e[n]·u[n].

No anticipar muestras, normalizar el paso, limitar la salida ni entregar
al filtro la voz limpia, el FIR o la SNR. Reutilizar la instancia entre
bloques del mismo flujo y crear otra al cambiar de caso. El paso es fijo
para este panel con referencia de RMS uno, no una garantía de estabilidad
para niveles arbitrarios. El filtro rechaza bloques inválidos sin cambiar
el estado anterior.

## Separar ruido y distorsión

Con una secuencia auxiliar fija, la actualización puede escribirse
w[n+1]=(I−μuuᵀ)w[n]+μd[n]u[n]. Desde estado nulo es lineal en d. Por eso
se puede repetir el procesamiento desde cero con s y v por separado y
la misma referencia para obtener las componentes s' y v' de e. Esas dos
pasadas son diagnósticas: ni se congelan los pesos de la primera ni se
realimenta la verdad al filtro de la mezcla.

- Mejora de SNR: 10 log10(E(v)/E(e−s)), con E la suma de cuadrados.
- Reducción de ruido: 10 log10(E(v)/E(v')). Error vocal: 100·RMS(s'−s)/RMS(s).
- Para ver la adaptación, medir la reducción sobre ocho bloques de 40 ms
  consecutivos. El cambio es la reducción de los últimos 80 ms menos la de
  los primeros 80 ms **por señal**, luego tomar la mediana. Es un indicador
  temporal, no una demostración de convergencia asintótica de los pesos.
- Comparación pareada: restar a la mejora de SNR sincronizada la obtenida
  con el control para esa misma mezcla, antes de tomar la mediana.

## Resultados

Medianas con referencia sincronizada. Cada fila reúne 240 diseños.
La última columna es la mediana de mejora de SNR del control independiente.

| Ruido | SNR inicial | Mejora dB | Mejoras | Reducción dB | Error voz % | Cambio dB | Control dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Blanco | 0 | 7,00 | 240 | 7,08 | 6,12 | 16,64 | −0,04 |
| Blanco | 10 | 6,32 | 240 | 7,08 | 6,12 | 16,64 | −0,18 |
| Blanco | 20 | 2,42 | 218 | 7,08 | 6,12 | 16,64 | −1,42 |
| Coloreado | 0 | 7,78 | 240 | 8,44 | 14,80 | 5,13 | 0,01 |
| Coloreado | 10 | 4,35 | 240 | 8,44 | 14,80 | 5,13 | −0,81 |
| Coloreado | 20 | −3,69 | 14 | 8,44 | 14,80 | 5,13 | −5,15 |

Se cumplieron 6/6 objetivos de cambio positivo de atenuación y 5/6 de
SNR (mediana positiva y al menos 75 % de mejoras). Las 248 regresiones
sincronizadas ocurrieron a 20 dB. Con ruido coloreado mejoraron 12/48
casos de /a/, 0/48 de /e/, 1/48 de /i/, 1/48 de /o/ y 0/48 de /u/.
No se modificó el paso tras medirlas.

Las columnas repetidas por tipo de ruido son esperables: el auxiliar
no cambia entre niveles y la respuesta es lineal en el canal primario.
El error vocal relativo no disminuye al bajar la interferencia. A 20 dB,
su RMS inicial es solo 10 % del de la voz, frente a un error vocal mediano
del 14,80 % con ruido coloreado. La adaptación también responde a
correlaciones accidentales entre voz y referencia. Los errores de voz
y ruido pueden interactuar, no se deben sumar sus dB.

Error máximo de descomposición inferior a 2·10⁻¹⁵, identidad y paridad
por bloques exactas en esta ejecución. Ningún pico de salida superior a
uno. No se midieron calidad auditiva, reconocimiento, dispositivos reales,
fuga de voz al auxiliar ni cambios de canal. No comparar directamente
estas cifras con las de Wiener: cambian tanto el ruido como la información
disponible para cancelarlo.

## Reproducción

Desde la raíz, en el entorno del proyecto:

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg
tmp=$(mktemp -d)
python3 -B -m unittest discover -s tests -p 'test_lms*.py' -q
python3 -B -m scripts.benchmark_lms "$tmp/a" --workers 4
python3 -B -m scripts.benchmark_lms "$tmp/b" --workers 3
cmp "$tmp/a/lms_63.csv" "$tmp/b/lms_63.csv"
cmp "$tmp/a/lms_63.csv" docs/lms_63.csv
```

Se verifican el [manifiesto](lms_controls_63.sha256) y la cadena de 6.2
antes y después. Solo se guarda el agregado de 72 filas: dos tipos de
ruido, tres niveles, dos referencias y seis desgloses (total y cinco
vocales). No sumar los totales dos veces. Dos ejecuciones locales dieron
SHA-256 `53550f18d8302902f72c14505c58dbda1adbea62cd11a51b86f66f29db606302`.
Pueden variar los últimos dígitos entre plataformas.
