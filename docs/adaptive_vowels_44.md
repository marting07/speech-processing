# 4.4: localización adaptativa de la primera vocal

**Ninguna regla satisface el objetivo completo.** E obtuvo más aciertos en
el panel de cinco vocales, pero perdió un acierto de B en «vida» y no mantuvo
dos recuperaciones de B2/B3 en el primer lote de «uno». No se actualizó el
localizador predeterminado. Se mide localización del centro, no reconocimiento
de palabras ni exactitud de formantes.

[Protocolo y fórmulas](vowels_protocol_44.md) · [Resultados](vowels_metrics_44.csv) ·
[Objetivos por caso](vowels_objectives_44.csv)

## Comparaciones

La [implementación](../signal_lab/adaptive_vowels.py) recibe únicamente las
muestras del clip mono de 8 kHz. Usa las ventanas admisibles de las referencias
congeladas. T reduce la prioridad inicial según el contraste acústico del primer
candidato con el máximo. E adapta el exponente de energía según la periodicidad
y la estabilidad espectral. C compara los márgenes relativos de las propuestas
de B, B2 y B3. Los valores de puntuación no son probabilidades.

Los lotes se mantienen separados. Los resultados son sobre grabaciones de
desarrollo ya examinadas, con referencias visuales de agentes de IA. No hay
voces nuevas en esta etapa ni etiquetas fonéticas humanas. La aplicación
de las reglas a estas mismas grabaciones no prueba generalización.

| Método | «uno» | Error mediano (ms) | Cinco vocales | Error mediano (ms) | Macro por vocal |
|---|---:|---:|---:|---:|---:|
| B | 14/25 | 17 | 43/52 | 8,5 | 83,00 % |
| B2 | 18/25 | 8,5 | 43/52 | 7,75 | 83,67 % |
| B3 | 18/25 | 8,5 | 43/52 | 7,75 | 83,67 % |
| T | 15/25 | 13 | 43/52 | 7,75 | 83,50 % |
| E | 16/25 | 12,5 | 46/52 | 7,75 | 89,67 % |
| C | 16/25 | 12,5 | 45/52 | 8,5 | 88,00 % |

Todos devuelven ventana en los mismos 29/30 y 55/60 clips respectivamente.
Las marcas de consenso cubren 25 y 52 clips. Las dos omisiones con referencia
son de «dos» y cuentan como fallos. Las medianas de error absoluto respecto
al punto medio y de IoU solo emplean pares detectados (25 y 50).

| Panel de cinco vocales | B | B2 y B3 | T | E | C |
|---|---:|---:|---:|---:|---:|
| /a/ canción | 9/12 | 10/12 | 9/12 | 10/12 | 9/12 |
| /e/ tres | 10/10 | 8/10 | 10/10 | 10/10 | 10/10 |
| /i/ vida | 9/10 | 8/10 | 8/10 | 9/10 | 9/10 |
| /o/ dos | 9/12 | 9/12 | 9/12 | 9/12 | 9/12 |
| /u/ uno | 6/8 | 8/8 | 7/8 | 8/8 | 8/8 |

### Ganancias y pérdidas

- En el primer lote, T conserva una de las cuatro recuperaciones de /u/
  de B2/B3, E y C conservan dos. Ninguno pierde aciertos de B en este lote.
- En el segundo, T recupera dos casos y pierde dos frente a B. E recupera
  cuatro y pierde uno. C recupera tres y pierde uno.
- E y C mantienen ambas recuperaciones de /u/ del segundo lote y corrigen
  tres de las cuatro anticipaciones de «tres» y «vida». La pérdida restante
  es de «vida»: que B y E tengan 9/10 no significa que acierten los mismos
  clips. T corrige dos de las cuatro anticipaciones.
- Con las dos hojas individuales del segundo lote E pasa de 44/54 a 48/54
  y de 44/52 a 47/52 respecto a B. La primera hoja no registra pérdidas y la
  segunda registra una. No sumar estas observaciones como voces adicionales.

Próximo control: estudiar con los parámetros congelados por qué E deja de
recuperar dos ejemplos de «uno» y anticipa un caso de «vida», antes de
considerar una prueba con otros contextos iniciales y hablantes.

## Reproducir

El [comparador](../scripts/benchmark_adaptive_vowels.py) verifica las huellas
de las cohortes, los cierres de lectores y los centros de B, B2 y B3. Necesita
el corpus local y los artefactos privados de las etapas anteriores. No sustituir
las hojas ni los centros. Usar una carpeta nueva bajo el directorio ignorado.

```sh
set -e
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
K=trained_models/private_vowels_44
PY=.venv/bin/python
shasum -a 256 -c "$K/rules.sha256"
"$PY" -B scripts/benchmark_adaptive_vowels.py "$K/new_run"
cmp "$K/new_run/metrics.csv" docs/vowels_metrics_44.csv
cmp "$K/new_run/objectives.csv" docs/vowels_objectives_44.csv
cmp "$K/new_run/centers.csv" "$K/run/centers.csv"
"$PY" -B -m unittest discover -s tests -p test_adaptive_vowels.py
```

En objectives.csv, uno_u y five_u cuentan las recuperaciones de /u/
conservadas sobre cuatro y dos respectivamente; five_ei cuenta los aciertos
sobre las cuatro regresiones identificadas. meets_all también exige cero
pérdidas respecto a B en ambos consensos. El CSV detallado de centros queda
en privado. Las [pruebas sintéticas](../tests/test_adaptive_vowels.py) no
requieren acceso a los lectores ni al corpus.
