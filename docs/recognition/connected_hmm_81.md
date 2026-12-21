# 8.1 | HMM de palabras concatenadas y Viterbi exacto

El [decodificador](../../speech_processing/recognition/connected_hmm.py) recibe
una secuencia de observaciones, sin cortes ni número de palabras. Devuelve
la mejor ruta completa, sus límites en tramas y su puntuación logarítmica.
**Es una prueba de decodificación sintética, no un resultado sobre voz real.**
No requiere dispositivos, entrenamiento ni una interfaz nueva.

[Protocolo previo](connected_hmm_protocol_81.md) ·
[Controles](connected_hmm_controls_81.sha256) ·
[Resultados](connected_hmm_81.csv) ·
[Verificador](../../scripts/benchmark_connected_hmm.py) ·
[Pruebas](../../tests/test_connected_hmm.py)

## Probar una secuencia

Desde la raíz, dentro del entorno del proyecto:

```python
from scripts.benchmark_connected_hmm import models_for
from speech_processing.recognition.connected_hmm import decode

models = models_for("discrete", with_silence=True, separable=True)
result = decode(models, [4, 0, 1, 0, 1, 4, 2, 3, 4], silence="sil")
assert result is not None
print(result.words)
print([(s.label, s.start, s.stop) for s in result.segments])
```

Resultado:

```text
('tres', 'tres', 'uno')
[('sil', 0, 1), ('tres', 1, 3), ('tres', 3, 5), ('sil', 5, 6), ('uno', 6, 8), ('sil', 8, 9)]
```

Son símbolos inventados, no muestras PCM. Cada intervalo incluye el
inicio y excluye el fin. La segunda aparición de «tres» empieza sin pausa.
El silencio declarado aparece en los intervalos pero no en las palabras.
Solo silencio produce una ruta con palabras vacías; si ningún camino legal
puede consumir toda la secuencia y salir, el resultado es `None`. Entradas
mal formadas, incluida una secuencia vacía, generan `ValueError`.

## Reimplementar el algoritmo

1. **Observaciones.** Usar el mismo esquema de estados que los
   [HMM aislados](hmm_persisted.md). Cada etiqueta tiene un vector
   `pi` concentrado en el primer estado y una matriz `a` estocástica con
   permanencia y avance de una posición. La última fila es absorbente.
   Validar las filas con tolerancia absoluta de 1e-9. Las palabras pueden
   tener tamaños distintos. Ordenarlas por etiqueta y luego por estado.
2. **Emisiones.** Con matrices `b`, recibir un vector entero de T símbolos
   del mismo codebook y usar log b[j,símbolo]. Con `mu` y `var`, recibir
   una matriz real T × D y calcular por estado la logdensidad gaussiana
   diagonal: menos la mitad de la suma de log(2πv) + (x−μ)²/v sobre las
   dimensiones. Las varianzas deben ser positivas. No mezclar modalidades.
   Se reutilizan los cálculos propios de [hmm.py](../../speech_processing/recognition/hmm.py).
   Un cero de probabilidad vale menos infinito; no se añade un suelo.
3. **Red.** Para M modelos, incluido el silencio opcional, asignar 1/M
   a cada entrada inicial. Cada estado consume una trama. Conservar las
   transiciones internas excepto en el último estado. Sin escribir sobre
   la matriz original, sustituir su bucle por permanencia 1−q, salida
   final q·r y reinicio q·(1−r)/K hacia cada una de K entradas permitidas.
   Por defecto q=0,4 y r=0,25; no son estimaciones sobre voz real.
   Desde una palabra se permiten todas las entradas, incluida la misma.
   Desde silencio se permiten solo palabras; su duración se modela
   internamente. Las tres masas suman uno.
4. **Viterbi.** Inicializar V[0,j] = −log M + emisión[0,j] en las entradas
   y menos infinito en el resto. Para cada t posterior y destino j,
   maximizar V[t−1,i] + log p(arco) sobre arcos entrantes y sumar la
   emisión[t,j]. Guardar el predecesor y un bit de reinicio. A igualdad
   exacta preferir arco interno y después el menor predecesor. No eliminar
   estados por su puntuación parcial. El coste temporal de esta recurrencia
   es O(T·(S+A)) para S estados y A arcos; la traza ocupa O(T·S).
5. **Fin.** Elegir el mejor estado final, el primero en caso de empate,
   y sumar log q + log r. Retroceder hasta la primera trama, abriendo un
   tramo en cada reinicio. No deducir los límites agrupando etiquetas:
   en palabras de un estado, permanecer y reiniciar tienen los mismos
   extremos. `path` contiene (etiqueta, estado local) por trama;
   `log_score` es la puntuación del mejor camino, no una confianza ni la
   suma de caminos del algoritmo Forward.

El llamador debe respetar el [perfil de extracción](extraction_contract.md)
y, en discreto, cuantizar con el codebook compartido. El decodificador recibe
los modelos en memoria y valida dimensiones, pero no puede inferir el
perfil a partir de números. La prueba de interoperabilidad entrena en memoria
dos modelos diminutos con cada entrenador existente y verifica que la
consulta aislada no cambia. No carga ni modifica modelos guardados.

## Reproducir y comprobar

```bash
tmp=$(mktemp -d)
python3 -B -m scripts.benchmark_connected_hmm "$tmp/a"
python3 -B -m scripts.benchmark_connected_hmm "$tmp/b"
diff -r "$tmp/a" "$tmp/b"
cmp "$tmp/a/connected_hmm_81.csv" docs/recognition/connected_hmm_81.csv
python3 -B -m unittest discover -s tests -p 'test_connected_hmm.py' -q
```

El verificador rechaza destinos existentes. Las dos ejecuciones locales
generaron el mismo CSV. Los paneles responden a preguntas distintas:

| Emisión | Red | Secuencias verificadas | Caminos completos enumerados | Sin camino |
|---|---|---:|---:|---:|
| Discreta | Dos palabras | 126/126 | 4680 | 2 |
| Discreta | Con silencio | 126/126 | 14918 | 0 |
| Gaussiana | Dos palabras | 126/126 | 4680 | 2 |
| Gaussiana | Con silencio | 126/126 | 14918 | 0 |

**Paridad.** Enumerar por recursión todas las rutas de cada entrada binaria
de longitud 1 a 6, sin reutilizar la red ni la recurrencia del decodificador.
Los modelos tienen emisiones solapadas. Comparar existencia de ruta,
puntuación a 1e-10, estados y posiciones de reinicio. Los cuatro casos
imposibles son las dos entradas de una trama por modalidad sin silencio.
Se cuentan como correctos por rechazarse, no como palabras reconocidas.

**Recuperación.** Usar cinco símbolos inequívocos o cinco medias gaussianas
de 0 a 4 con varianza 0,001. Generar todas las cadenas de una a tres
palabras de un vocabulario de dos, incluyendo repeticiones. Alternar
duraciones de 1 a 3 tramas por estado. Probar cada combinación de pausas
iniciales, intermedias y finales, más silencio solo:
8 + 32 + 128 + 1 = 169 secuencias por modalidad. Coincidieron todas las
palabras y todos los límites en 169/169 discretas y 169/169 gaussianas.

No hay coarticulación, ruido acústico, transcripciones humanas ni medición
de latencia en estos paneles. No interpretar los 338 casos separables como
una tasa de reconocimiento. La etapa 8.2 incorporará alineación de textos
y métricas de error antes de pasar a secuencias reales autorizadas.
