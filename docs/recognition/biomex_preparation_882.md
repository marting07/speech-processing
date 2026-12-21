# 8.8.2 | Preparación privada de BIOMEX-DB

[Adaptador](../../scripts/prepare_biomex.py) · [Pruebas](../../tests/test_prepare_biomex.py) ·
[Auditoría de versiones](biomex_headers_881.md) · [Evaluador congelado](biomex_881.md)

**Cobertura real de cabeceras, preparación probada con señales sintéticas.**
No se extrajeron voces de BIOMEX ni se calculó su WER. Los datos pautados
no sustituyen las secuencias naturales de [8.8](natural_digits_88.md).

## Regla de selección

Fuente: Moreno Rodríguez et al. (2021), [BIOMEX-DB v1](https://data.mendeley.com/datasets/s7chktmb6x/1),
DOI 10.17632/s7chktmb6x.1, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
La [tesis de Atenco Vázquez, sección 4.2.4](https://inaoe.repositorioinstitucional.mx/jspui/bitstream/1009/1604/1/AtencoVJC.pdf#page=61)
describe el campo de sesión `01`, los grupos G04 y G10 y los índices del
1 al 10. Se usa como regla local, **no** como confirmación de qué copia
es correcta. No se adopta la división histórica por longitud.

- Contar solo pares WAV/LAB de `01` sin sufijo, diez por grupo. Exigir
  correspondencia de nombres, nunca sustituir un faltante por otra sesión.
- Si hay sufijos o códigos alternativos, contar la cobertura nominal pero
  bloquear la preparación del contenedor entero. Resolver la procedencia
  y validar otro protocolo antes de habilitar excepciones.
- Un código de archivo no acredita identidad, mayoría de edad ni sesión
  global. La [gráfica demográfica](https://inaoe.repositorioinstitucional.mx/jspui/bitstream/1009/1604/1/AtencoVJC.pdf#page=58)
  no vincula edades y códigos. No inferir elegibilidad por sexo ni voz.

## Cobertura sin extracción

Usar el entorno del proyecto y definir `BIOMEX_ZIP` con la ruta al ZIP
oficial privado. Sin otras opciones, solo lee el índice del ZIP y las
cabeceras de los RAR en memoria. No extrae los miembros ni genera un panel.

```bash
python3 -B -m scripts.prepare_biomex --zip "$BIOMEX_ZIP"
```

| Concepto | Observado | Unidad |
|---|---:|---|
| Contenedores | 51 | RAR |
| G04 / G10 de sesión 01 | 510 / 510 | pares |
| Sin versiones adicionales | 960 | pares en 48 RAR |
| Con versiones por revisar | 60 | pares en 3 RAR |
| Otra sesión | 80 | archivos, no pares |
| Sufijos | 31 | archivos, no pares |

Las 1.020 posiciones esperadas están representadas. Las 960 sin incidencias
**no son un conjunto autorizado**. Las 60 restantes no se suman dos veces.
El cálculo concilia 2 × 1.020 + 80 + 31 = 2.151 entradas WAV y LAB.
No se generan métricas de precisión a partir de estos conteos.

## Plan del custodio

Requiere confirmación independiente de derechos, edad adulta al grabar,
identidades y sesiones globales, correspondencia entre voz y texto, fuentes,
duplicados e independencia de CV7 y 8.8. Conservar la evidencia fuera de
Git y fijar las particiones por persona antes de medir. Los indicadores
son declaraciones verificadas por el custodio, no inferencias del script.
Sin esta evidencia, usar únicamente cobertura y pruebas sintéticas.

Ejemplo abreviado **no ejecutable**. Sustituir los marcadores y completar
las veinte claves de `sources`: `G04_1` a `G04_10` y `G10_1` a `G10_10`.
Cada valor identifica una grabación de origen, no un nombre de archivo.
Aplican las [reglas de identificadores de 8.8.1](biomex_881.md#registro-privado).

```json
{
  "doi": "10.17632/s7chktmb6x.1",
  "authorized": true, "adults_verified": true,
  "independent_of_cv7": true, "independent_of_natural": true,
  "dev": [{
    "code": "A001", "speaker": "p01", "session": "p01-s01",
    "verified": true, "rar_sha256": "<huella privada del RAR de desarrollo>",
    "sources": {"G04_1": "r01", "G10_10": "r20"}
  }],
  "test": [{
    "speaker": "p02", "session": "p02-s01", "source": "r21",
    "pcm_sha256": "<huella PCM de exclusión>"
  }]
}
```

- Una fila por persona de desarrollo, con el código del RAR sin extensión
  y SHA-256 de los bytes completos de ese RAR dentro del ZIP, no del ZIP
  ni de los WAV. Fijarlo en origen durante la revisión. No incluir nombres
  o fechas. `verified` certifica las veinte referencias, no solo su número.
- Una fila de exclusión por toma reservada, sin código de archivo, texto,
  grupo ni ruta. El custodio aporta SHA-256 de PCM sin cabecera. Solo se
  accede a contenedores incluidos explícitamente en desarrollo en este modo.
- Todas las huellas se expresan como 64 hexadecimales en minúsculas.
  Registrar por separado la del plan revisado. No recalcular automáticamente
  para aceptar cambios. Se rechazan duplicados y solapamientos declarados;
  no se detectan necesariamente recodificaciones o alias.

## Preparar y comprobar

Se necesita `bsdtar` con soporte RAR, los [insumos de 8.3](connected_digits_83.md#reproducción)
y una carpeta privada ya existente. `PANEL` es un destino nuevo dentro de
ella. No ejecutar sin un plan autorizado. No se necesita el tar de CV7 para
este paso; solo sus metadatos de selección.

```bash
umask 077
python3 -B -m scripts.prepare_biomex --zip "$BIOMEX_ZIP" \
  --plan "$PLAN" --sha256 "$PLAN_SHA256" --output "$PANEL" \
  --models "$MODELS" --selection "$SELECTION"
shasum -a 256 "$PANEL/biomex-pinned.json"
```

El adaptador verifica versiones antes de extraer, comprueba tamaños y CRC
y conserva cada WAV completo, sin cambiar muestras ni cabecera. Solo el
evaluador anterior filtra y decima. En la copia LAB, interpreta marcas
HTK enteras de 100 ns, conserva los extremos y repeticiones, pasa las
etiquetas a minúsculas y convierte `SILENCIO` en `sil` según el
[ejemplo de la figura 4.3](https://inaoe.repositorioinstitucional.mx/jspui/bitstream/1009/1604/1/AtencoVJC.pdf#page=62).
Rechaza intervalos solapados, fuera de la señal y etiquetas desconocidas.
Los tiempos no segmentan la señal ni llegan al reconocedor.

El destino aparece tras la validación completa: pares seudónimos, `draft.json`
y `biomex-pinned.json`. La huella LAB corresponde a la copia normalizada.
No repetir `--prepare` de 8.8.1. Revisar y guardar la huella del registro
final en `LEDGER_SHA256` antes de la comprobación independiente:

```bash
python3 -B -m scripts.benchmark_biomex --preflight \
  --models "$MODELS" --selection "$SELECTION" \
  --ledger "$PANEL/biomex-pinned.json" --sha256 "$LEDGER_SHA256"
```

## Validación sintética

```bash
python3 -B -m unittest discover -s tests -p '*biomex*.py' -v
```

La prueba de extracción nativa requiere `bsdtar`. La función
`tests.test_prepare_biomex.fixture(root, long=True)` genera un ZIP de prueba
con un RAR sintético de desarrollo y 50 entradas no legibles como RAR para
detectar accesos no previstos. Devuelve la ruta y un plan ficticio. Incluye
una señal de 8 s, otra de 20 s y 18 cortas. No usar el plan fuera de la prueba.
En dos destinos nuevos, comparar los registros y los ocho agregados de
[8.8.1](biomex_881.md#reproducción). Las etiquetas de tonos no son verdad
fonética. La igualdad comprueba la cadena de procesamiento, no la calidad
del reconocimiento.

Con los insumos privados de 8.3, FFmpeg y `bsdtar`, ejecutar desde la raíz:

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -B - "$MODELS" "$SELECTION" "$ARCHIVE" <<'PY'
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from scripts import benchmark_biomex as bench
from scripts import prepare_biomex as prep
from tests.test_prepare_biomex import fixture

models, selection, cv7 = map(Path, sys.argv[1:])
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    toy, doc = fixture(root, long=True)
    plan = root/"toy.json"
    plan.write_text(json.dumps(doc))
    for name in ("a", "b"):
        out = root/name
        prep.run(toy, plan, bench.digest(plan), models, selection, out)
        ledger = out/"biomex-pinned.json"
        pin = bench.digest(ledger)
        bench.run(models, selection, ledger=ledger, sha256=pin, preflight=True)
        bench.run(models, selection, cv7, ledger, pin, out/"metrics")
    for file in ("biomex-pinned.json", "metrics/"+bench.OUTPUT):
        assert (root/"a"/file).read_bytes() == (root/"b"/file).read_bytes()
    print("Registro y agregados idénticos")
PY
```

Las huellas calculadas en el ejemplo solo se aceptan automáticamente
para sus datos ficticios temporales, nunca para una cohorte real.
