# 8.5 | Penalización por palabra y duración

[Protocolo previo](connected_duration_protocol_85.md) ·
[Controles](connected_duration_controls_85.sha256) ·
[Resultados](connected_duration_85.csv) ·
[Búsqueda](../../experiments/connected_duration_85.py) ·
[Evaluador](../../scripts/benchmark_connected_duration.py) ·
[Pruebas](../../tests/test_connected_duration.py)

## Pregunta

[8.4](connected_insertions_84.md) mostró que las palabras de más persisten
incluso al reiniciar el bucle en cada toma. ¿Se pueden reducir sin perder
palabras verdaderas? Aquí el decodificador desconoce los cortes, la
transcripción y el número de palabras. No se aplica el control por toma.

## Resultados de desarrollo

**La combinación C obtiene el menor WER en las 12 comparaciones de voz.**
Es una candidata para comparar en 8.6, no un cambio del reconocedor. El
WER es una tasa de errores, no precisión; puede superar el 100 % por
inserciones. En el panel principal hay 141 palabras en 65 secuencias de
una voz sin pausa añadida. Las tomas originales aún conservan márgenes.

| HMM | Variante | S / D / I | WER | CER | Exactas |
|---|---|---:|---:|---:|---:|
| Discreto | Control | 50 / 2 / 214 | 188,65 % | 168,31 % | 1/65 |
| Discreto | A | 55 / 2 / 131 | 133,33 % | 116,58 % | 3/65 |
| Discreto | B | 57 / 1 / 125 | 129,79 % | 110,34 % | 2/65 |
| Discreto | C | 56 / 1 / 80 | 97,16 % | 80,79 % | 9/65 |
| Gaussiano | Control | 40 / 1 / 94 | 95,74 % | 84,40 % | 11/65 |
| Gaussiano | A | 43 / 1 / 74 | 83,69 % | 71,10 % | 14/65 |
| Gaussiano | B | 40 / 1 / 78 | 84,40 % | 72,09 % | 13/65 |
| Gaussiano | C | 41 / 1 / 67 | 77,30 % | 65,19 % | 16/65 |

La mejora neta de C en el gaussiano es de 26 errores menos: 27 inserciones
menos, una sustitución más y las mismas omisiones. Recupera cinco secuencias
sin perder ninguna previamente exacta. En el discreto recupera ocho,
pero las sustituciones aumentan de 50 a 56.

| Panel | HMM | Pausa | WER control → C | D control → C | Exactas control → C |
|---|---|---:|---:|---:|---:|
| Una voz | Discreto | 80 ms | 202,84 → 106,38 % | 1 → 0 | 1 → 8 |
| Una voz | Discreto | 240 ms | 210,64 → 112,77 % | 1 → 0 | 1 → 8 |
| Una voz | Gaussiano | 80 ms | 101,42 → 73,76 % | 1 → 1 | 10 → 18 |
| Una voz | Gaussiano | 240 ms | 101,42 → 73,76 % | 1 → 1 | 10 → 18 |
| Repetición | Discreto | 0 ms | 196,33 → 111,00 % | 0 → 1 | 2 → 19 |
| Repetición | Discreto | 80 ms | 210,00 → 114,00 % | 0 → 0 | 1 → 18 |
| Repetición | Discreto | 240 ms | 211,00 → 116,33 % | 0 → 0 | 2 → 16 |
| Repetición | Gaussiano | 0 ms | 101,33 → 77,00 % | 0 → 0 | 26 → 41 |
| Repetición | Gaussiano | 80 ms | 108,00 → 79,00 % | 0 → 0 | 22 → 40 |
| Repetición | Gaussiano | 240 ms | 108,00 → 79,00 % | 0 → 0 | 22 → 40 |

Las tres variantes pasan los criterios exploratorios en las dos familias.
En los 150 pares repetidos (300 palabras, dos voces distintas por par),
el discreto A y C sin pausa añaden una omisión frente al control:
0,33 puntos, dentro del límite fijado de un punto. No hubo fallos de
camino ni palabras en los controles de cero digital puro.

Eso no garantiza detectar bien las pausas. Con una voz y 80 ms, C aumenta
la ocupación de pausa por el discreto de 337 a 389 de 608 tramas; con
240 ms, de 228 a 252 de 1.824. En el gaussiano permanece en 184 tramas
en ambos casos. En 8.6 conviene contrastar el silencio digital con un
modelo de fondo de entrenamiento, manteniendo C y el control por separado.

El CSV contiene las 64 filas: por cada variante, 12 de voz y cuatro de
silencio. Las tasas son fracciones; los tiempos son tramas de 10 ms de
salto, solo en aciertos alineados. `gained` y `lost` comparan secuencias
exactas frente al control, no palabras individuales. Los paneles reutilizan
tomas y cada pausa es una réplica; no sumar como observaciones independientes.
Son grabaciones aisladas de desarrollo unidas, no habla natural continua
ni una prueba con hablantes inéditos.

## Método

1. Repetir el protocolo de [8.3](connected_digits_83.md) con 480 tomas de
   entrenamiento y 300 de validación. Rehacer los modelos y el codebook en
   memoria. Usar las mismas observaciones para los cuatro caminos. Mantener
   0,4 de salida y 0,25 de terminación, incluida la contribución final.
2. Por cada dígito, contar las tramas MFCC de sus 48 tomas de entrenamiento
   después del recorte o sustitución por la toma completa. Calcular μ y σ
   poblacionales de ln(tramas), con σ mínimo de 0,15. Son duraciones de
   palabra con márgenes, no duraciones fonéticas ni de estados individuales.
3. **Control:** ejecutar sin cambios el [Viterbi 8.1](connected_hmm_81.md).
   **A:** restar ln(1000) por palabra. **B:** restar (ln d − μ)²/(2σ²)
   por palabra de d tramas. **C:** restar ambos. El primero es un coste
   fijo en logaritmos naturales; equivale a multiplicar el peso del camino
   por 0,001 por cada palabra. El segundo es una penalización respecto de
   la duración central, no una densidad lognormal normalizada. No sustituyen
   las transiciones ni son probabilidades de acierto. Cada ocurrencia paga
   una vez, incluso al inicio o tras una repetición. El silencio no paga.
4. Para cada trama final t, conservar separadamente los inicios s ≤ t.
   Calcular el mejor camino interno de cada HMM desde s: entrar en E1,
   luego maximizar entre permanencia y avance y sumar la emisión de cada
   trama. Para cerrar una palabra w en t, maximizar sobre s la suma de:
   mejor entrada a w en s, puntuación interna hasta el último estado y
   negativo del coste para d = t − s + 1. Guardar s y el predecesor.
   El coste se cobra al cerrar para conocer d. Aplicar los arcos de reinicio
   de 8.1 solo entre segmentos completos, sin silencio seguido de silencio.
5. Inicializar las entradas con prior uniforme, elegir el máximo final y
   retroceder por los segmentos. No hay haz ni duración máxima artificial.
   Se comparten puntuaciones internas, no predecesores entre variantes.
   En empate se elige el inicio más temprano y el primer modelo en orden
   léxico. La búsqueda tiene coste cuadrático en tramas para vocabulario
   fijo; la memoria de trabajo es lineal. No se propone para tiempo real.
6. Validar con enumeración independiente en 248 casos cortos de ambas
   familias, con y sin silencio, y cinco configuraciones, incluida la de
   coste cero. Verificar tanto el máximo como la puntuación del camino
   recuperado. En empate el control publicado conserva el camino de 8.1.

## Reproducción

Mismo entorno e [insumos de 8.3](connected_digits_83.md#reproducción).
La prueba unitaria no necesita datos privados. Se exige paridad completa
con las 16 filas Viterbi de 8.3 antes de publicar agregados. Las dos
ejecuciones locales produjeron CSV idénticos byte a byte.

```bash
python3 -B -m unittest discover -s tests -p 'test_connected_duration.py' -q
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
tmp=$(mktemp -d)
for run in a b; do
  python3 -B -m scripts.benchmark_connected_duration \
    --models "$MODELS" --selection "$SELECTION" --archive "$ARCHIVE" \
    --output "$tmp/$run" || exit 1
done
cmp "$tmp/a/connected_duration_85.csv" "$tmp/b/connected_duration_85.csv"
cmp "$tmp/a/connected_duration_85.csv" docs/recognition/connected_duration_85.csv
```
