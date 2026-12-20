# 4.3.6: prioridad temporal con energía comprimida

**B2 y B3 recuperan cuatro de los once fallos y conservan los catorce
aciertos de B.** El resultado es de localización de /u/ en desarrollo.
No mide reconocimiento de palabras ni error de formantes. Ninguna
variante sustituye al localizador de la aplicación.

[Protocolo previo](uno_protocol_436.md) · [CSV agregado](uno_results_436.csv) ·
[Auditoría de los fallos anteriores](uno_b_errors_435.md)

## Resultado pareado

Los cuatro métodos localizan los mismos 29 de 30 clips. Hay 25 referencias
de consenso ampliado de dos agentes de IA, incluidas 22 intersecciones de
menos de 50 ms. Las cinco grabaciones sin referencia no cuentan como aciertos
ni como fallos. La omisión está fuera del consenso. La mediana se calcula
sobre la distancia absoluta del centro al punto medio de la referencia.

| Método | Centros dentro | Conservados | Recuperados | Anticipados | Tardíos | Error mediano | IoU mediana |
|---|---:|---:|---:|---:|---:|---:|---:|
| B, lineal | 14/25 | 14 | 0 | 1 | 10 | 17 ms | 0,3429 |
| B1, raíz cuadrada | 16/25 | 14 | 2 | 1 | 8 | 7,5 ms | 0,3571 |
| B2, raíz cuarta | 18/25 | 14 | 4 | 1 | 6 | 8,5 ms | 0,3571 |
| B3, logaritmo | 18/25 | 14 | 4 | 1 | 6 | 8,5 ms | 0,3571 |

B1 consigue la menor mediana, pero dos aciertos menos que B2 y B3. Las tres
variantes cumplen el objetivo exploratorio. No se comparan puntuaciones
brutas entre transformaciones: tienen escalas distintas.

### ¿Qué cambió?

- De los nueve retrasos con candidato admisible en /u/, B1 recupera dos.
  B2 y B3 recuperan esos dos y otros dos. Ninguno pasa de tardío a anticipado.
- Persisten en B2 y B3 cinco retrasos por puntuación, un retraso por falta
  de candidato periódico y el único fallo anticipado. Cambiar la puntuación
  no puede recuperar el caso sin candidato admisible.
- Entre las 24 referencias con /u/ y /n/, los centros en la nasal bajan
  de cuatro con B a tres con B1 y uno con B2 y B3.
- B2 y B3 adelantan 21 centros respecto de B y dejan ocho iguales. Coinciden
  en los 29 centros y en la abstención, no solo en los porcentajes. Una señal
  sintética de amplitud creciente en las pruebas produce decisiones distintas;
  las funciones no son matemáticamente equivalentes.

## Sensibilidad a las marcas

| Grupo | B | B1 | B2 | B3 |
|---|---:|---:|---:|---:|
| Intersecciones cortas | 11/22 | 13/22 | 15/22 | 15/22 |
| Lector 1 | 15/27 | 17/27 | 20/27 | 20/27 |
| Lector 2 | 15/28 | 17/28 | 19/28 | 19/28 |

Ninguna variante pierde aciertos frente a B en las hojas individuales.
El segundo lector marcó el clip sin ventana; cuenta como omisión, no entra
en la mediana. Los grupos se solapan y no se suman. Son los mismos audios
y marcas que motivaron la hipótesis. No hay evidencia para distinguir B2
de B3 en nuevas voces. Antes de ajustar más parámetros, conviene contrastarlas
sin cambios en grabaciones distintas con anotación independiente.

## Reproducción

El [DSP](../signal_lab/uno_compression.py) usa la misma rejilla, periodicidad
por trama y prioridad que B y coteja la puntuación lineal en cada candidata.
El [comparador](../scripts/benchmark_uno_compression.py) verifica código,
centros congelados, cierres y categorías previas. Las marcas se usan solo
para medir. El directorio de salida debe ser nuevo; el CSV por clip queda
en la ruta privada ignorada. Los tiempos se expresan en ms.

```sh
set -e
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
P=trained_models/private_vowels_431
S=trained_models/private_uno_434/secondary
Q=trained_models/private_uno_436
PY=.venv/bin/python
mkdir -p "$Q"
"$PY" -B scripts/benchmark_uno_compression.py "$P" "$S" "$Q/new_run"
cmp "$Q/new_run/summary.csv" docs/uno_results_436.csv
"$PY" -B -m unittest discover -s tests -p test_uno_compression.py
```

Se repitió la corrida y se cotejaron ambos CSV byte a byte. Se comprobaron
los aciertos y las medianas directamente contra los intervalos de las hojas
cerradas. Las [pruebas sintéticas](../tests/test_uno_compression.py) no
necesitan audio del corpus.
