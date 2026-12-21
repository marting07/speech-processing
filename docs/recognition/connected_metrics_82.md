# 8.2 | Evaluación de secuencias de palabras

**Resultado:** el alineador reproduce los 961 alineamientos de control. Los
dos decodificadores recuperan las secuencias separables. Cuando las emisiones
se solapan, predominan las omisiones y aparecen palabras durante el silencio.
Son observaciones sintéticas, no una medida de reconocimiento de voz real.

[Protocolo previo](connected_metrics_protocol_82.md) ·
[Huellas](connected_metrics_controls_82.sha256) ·
[Agregados](connected_metrics_82.csv) ·
[Métricas](../../speech_processing/recognition/sequence_metrics.py) ·
[Evaluador](../../scripts/benchmark_connected_metrics.py) ·
[Pruebas](../../tests/test_sequence_metrics.py)

## Ejemplo mínimo

```python
from speech_processing.recognition.connected_hmm import Segment
from speech_processing.recognition.sequence_metrics import Evaluation

ref = [Segment("uno", 1, 4), Segment("dos", 5, 8)]
hyp = [Segment("uno", 0, 4), Segment("tres", 5, 8)]
ev = Evaluation()
edits = ev.add(ref, hyp, frames=9)
print([e.op for e in edits], ev.words.rate, ev.sequence_accuracy)
print(ev.start_mae, ev.stop_mae, ev.pause_false_frames)
```

Resultado: `['C', 'S'] 0.5 0.0` y `1.0 0.0 1`. «Uno» empieza una
trama antes pero sigue siendo un acierto de texto. «Tres» sustituye
a «dos»: no se le atribuye un acierto de límites por coincidir en el tiempo.

Llamar a `add` una vez por secuencia sobre el mismo acumulador. Para
[8.1](connected_hmm_81.md), usar `result.segments` y el mismo nombre
de silencio que en `decode`. Si no hay ruta, pasar `None`, no una
colección vacía. Los índices de edición se refieren a las listas de
palabras **sin** los segmentos de silencio. Las referencias entran solo
al evaluar, nunca en la decisión de Viterbi.

## Algoritmo y convenciones

1. Validar que los segmentos estén ordenados, sin solaparse, con
   0 ≤ inicio < fin ≤ número de tramas. El fin es exclusivo. Una etiqueta
   es una palabra sin espacios. Normalizar a NFC sin cambiar mayúsculas,
   tildes ni puntuación. Excluir la etiqueta de silencio si se declara.
2. Para alinear n unidades de referencia y m de hipótesis, inicializar
   D[i,0]=i y D[0,j]=j. Cada celda toma el mínimo entre la diagonal más
   0 si coinciden o 1 si difieren, la celda superior más 1 y la izquierda
   más 1. Conservar también el negativo del número de aciertos como segundo
   criterio de minimización. En empate restante preferir diagonal, omisión,
   inserción, en ese orden. El tiempo no rompe empates. Se usan dos filas
   de puntuaciones y un byte de dirección por celda. Tiempo y memoria
   totales O(n·m) para secuencias no vacías.
3. Retroceder desde (n,m) hasta (0,0) y revertir las operaciones. C y S
   consumen ambos lados, D solo referencia, I solo hipótesis. Conservar los
   índices, con `None` en el lado sin unidad. Verificar la distancia y el
   desempate enumerando todos los alineamientos de las 31 × 31 parejas de
   cadenas binarias de longitud 0 a 4. Probar además los 256 pares de
   máscaras de ocupación de cuatro tramas contra el conteo directo.
4. Calcular WER = (S+D+I)/(C+S+D) sobre palabras y CER con otro alineamiento
   sobre los puntos de código de las palabras concatenadas sin espacios.
   Dos particiones distintas del mismo texto pueden tener CER cero y WER
   positiva. Alinear **antes** de sumar entre grabaciones. Dividir las
   sumas, no promediar tasas individuales ni truncar a 100 %. La exactitud
   de frase cuenta transcripciones completas idénticas, sin exigir tiempos.
5. En las C palabras alineadas correctamente, medir por separado la media
   del error absoluto de inicio y de fin y contar coincidencias simultáneas
   exactas. Publicar C y el número de referencia para conocer la cobertura.
   No hay conversión a milisegundos en este panel. El desempate textual
   puede afectar los tiempos de palabras repetidas.
6. Los huecos entre palabras, incluidos los extremos, son silencio. Restar
   de las tramas predichas como palabra su intersección con intervalos de
   habla de referencia, avanzando por ambos conjuntos ordenados. Ese resto
   cuenta tramas de falsa detección, no inserciones de texto. Separar los
   casos sin habla de WER, CER y exactitud de frase: informar secuencias
   con falsas alarmas, palabras y tramas espurias. Sin ruta en habla, contar
   todas las palabras como omisiones; sin ruta en silencio, registrar un
   rechazo aparte. Los denominadores cero no producen tasas ficticias.

## Diseño

- **Separable:** repetir los patrones de 8.1 por modalidad. Las 168 frases
  (456 palabras) y un caso de silencio puro se recuperan sin errores.
  WER y CER cero, 456/456 intervalos exactos, ninguna palabra sobre silencio.
- **Solapado:** conservar los patrones, estados y duraciones, usando las
  distribuciones no separables de 8.1 para generar y decodificar. Por
  réplica, primero silencios puros de 1 a 16 tramas y luego las 168 frases.
  Reiniciar PCG64 con semillas 8201 a 8204 por modalidad. Para cada estado
  discreto emitir 0 si el uniforme es menor que b[j,0], si no 1. En
  gaussiano muestrear la media y desviación √var de ese estado. Es un
  control construido, no una partición de prueba de hablantes.
- **Viterbi:** usar el decodificador 8.1 congelado con silencio y las
  probabilidades de salida y terminación predeterminadas. No se entrega
  ni el número de palabras ni los cortes.
- **Cortes conocidos:** pasar al clasificador Forward aislado únicamente
  las regiones de palabra y elegir la etiqueta de mayor logverosimilitud.
  No pasarle la identidad de la palabra. Se omiten los silencios y se
  imponen cantidad y límites; por ello sus campos temporales y de silencio
  quedan vacíos. No es una cota óptima ni aísla el efecto de los cortes:
  Forward suma rutas y Viterbi selecciona una. Incluso con igual número de
  palabras puede haber pares D/I si preservan más coincidencias.

## Resultados del panel solapado

Cada modalidad tiene 672 secuencias con habla, 1824 palabras y 6384
caracteres. El CSV expresa tasas como fracciones. No hubo rutas ausentes.

| Emisiones | Método | S | D | I | WER | CER | Frases exactas |
|---|---|---:|---:|---:|---:|---:|---:|
| Discretas | Viterbi | 231 | 773 | 27 | 56,52 % | 55,40 % | 62/672 |
| Discretas | Cortes conocidos | 293 | 25 | 25 | 18,80 % | 20,69 % | 382/672 |
| Gaussianas | Viterbi | 256 | 558 | 73 | 48,63 % | 48,36 % | 96/672 |
| Gaussianas | Cortes conocidos | 145 | 3 | 3 | 8,28 % | 9,40 % | 531/672 |

| Viterbi | Cobertura C | MAE inicio / fin (tramas) | Ambos exactos | Tramas de pausa invadidas |
|---|---:|---:|---:|---:|
| Discreto | 820/1824 | 3,01 / 2,41 | 72/820 | 1947/2280 |
| Gaussiano | 1010/1824 | 1,95 / 1,93 | 158/1010 | 1531/2280 |

| Solo silencio | Casos con palabras | Palabras espurias | Tramas ocupadas |
|---|---:|---:|---:|
| Discreto | 51/64 | 71 | 444/544 |
| Gaussiano | 40/64 | 48 | 237/544 |

Los dos tipos de emisión no ven las mismas observaciones. Las tasas no
demuestran que una familia sea superior en voz real. Tampoco se ha
modificado el decodificador usando estos resultados.

## Reproducción

Desde la raíz, con el entorno del proyecto:

```bash
tmp=$(mktemp -d)
python3 -B -m scripts.benchmark_connected_metrics "$tmp/a"
python3 -B -m scripts.benchmark_connected_metrics "$tmp/b"
diff -r "$tmp/a" "$tmp/b"
cmp "$tmp/a/connected_metrics_82.csv" docs/recognition/connected_metrics_82.csv
python3 -B -m unittest discover -s tests -p 'test_sequence_metrics.py' -q
```

El evaluador verifica las huellas antes y después y rechaza destinos
existentes. Las dos ejecuciones locales dieron CSV idénticos. No se guardan
audio, transcripciones individuales ni identificadores.
