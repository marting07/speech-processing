# 8.8 | Dígitos en español pronunciados de corrido

[Protocolo previo](natural_digits_protocol_88.md) ·
[Corpus y permisos](natural_digit_corpora_88.md) ·
[Reconocimiento y métricas](../../experiments/natural_digits_88.py) ·
[Evaluador](../../scripts/benchmark_natural_digits.py) ·
[Pruebas](../../tests/test_natural_digits.py)

**Estado: evaluador disponible, medición natural pendiente.** Las pruebas
de implementación no estiman la precisión en habla continua. No se
incluyen voces, modelos, listados privados ni predicciones en el repositorio.

## ¿Hace falta otro corpus?

Para evaluar sí hacen falta **otras grabaciones**, no necesariamente otro
corpus público. El material de [8.3](connected_digits_83.md) contiene
palabras aisladas. Una toma de «seis seis tres» pronunciada de corrido
conserva las transiciones y el ritmo entre las palabras. Unir tres archivos
no reproduce ese fenómeno. El audio de evaluación puede venir de una
colección autorizada o de una recogida voluntaria independiente.
No hace falta reentrenar C con esas personas.

Antes de incluir una colección, verificar permisos de uso, idioma,
identidad estable de hablantes y procedencia. Registrar en privado quién
verificó el texto oído, la velocidad declarada y si hubo una pausa interna.
No usar solo el guion solicitado: la persona podría haber pronunciado
otro dígito. Buscar los diez dígitos, velocidades lenta, normal y rápida,
con y sin pausas y repeticiones adyacentes. Definir los formatos antes de
ver hipótesis. No usar un número de teléfono real como guion.

## Contrato de datos privado

Mantener WAV y JSON fuera del control de versiones, por ejemplo bajo
`private_experiments/`. El evaluador no graba ni descarga. El responsable de
los datos separa globalmente personas, sesiones y fuentes antes de exportar.
Enviar a 8.8 solo el audio y las referencias de desarrollo, más un registro
de exclusión para entrenamiento natural opcional y prueba obligatoria.
La prueba permanece sellada hasta la comparación final de la fase 8.

Ejemplo de estructura, no datos reales. Las huellas son marcadores que se
sustituyen en origen. El registro no admite campos adicionales.

```json
{
  "protocol": "natural-es-8.8",
  "authorized": true,
  "independent_of_cv7": true,
  "provenance": "coleccion-autorizada-v1",
  "task": "free",
  "rows": [
    {
      "split": "dev", "speaker": "p01", "session": "s01", "source": "r01",
      "pcm_sha256": "<64 hexadecimales>",
      "wav": "toma01.wav", "words": ["seis", "seis", "tres"],
      "speed": "normal", "pause": false, "verified": true
    },
    {
      "split": "test", "speaker": "p02", "session": "s02", "source": "r02",
      "pcm_sha256": "<otra huella de 64 hexadecimales>"
    }
  ]
}
```

- `speaker`, `session` y `source` son claves seudónimas globales, no
  nombres, canales ni etiquetas deducidas de carpetas. `source` identifica
  la grabación de origen, compartida por todos sus derivados. `provenance`
  remite al registro privado de derechos y procedencia. Usar solo letras
  ASCII, números, punto, guion y subrayado, inicio alfanumérico, máximo
  128 caracteres. No distinguir IDs solo por mayúsculas.
- `split`: dev, train o test. Solo dev admite los cinco campos desde
  `wav` hasta `verified`. WAV local junto al JSON, nombre simple terminado
  en .wav, mono PCM16 little-endian a 8 kHz, de 560 a 127999 muestras.
  SHA-256 en minúsculas de los bytes PCM **sin cabecera**. El custodio
  calcula las huellas de exclusión fuera del evaluador. No se copian
  aquí las reservas antiguas. El JSON UTF-8 debe ocupar como máximo 16 MiB.
- `words` contiene dos o más dígitos de cero a nueve en palabras minúsculas.
  No traducir «doce» a «uno dos». `speed`: slow, normal o fast; `pause`
  y `verified` son booleanos. No inferir etiquetas con el reconocedor.
- `task` es global. Usar `free` si no hay restricción de formato conocida.
  `wide` declara un formato de 1–6; `short`, 2–4. Aun en amplio, este
  estudio de secuencias exige dos dígitos como mínimo. Cualquier referencia
  incompatible invalida el panel completo, sin descartar filas a posteriori.
- Cruzar las huellas PCM y los identificadores con los registros locales
  de las 480 tomas de ajuste y 300 de validación de 8.3. **Límite:** una
  huella no detecta audio recodificado, y claves de corpus distintos no
  demuestran identidad ni independencia. Auditar en origen las reservas,
  los duplicados aproximados y los vínculos entre colecciones antes de
  declarar independencia y autorización. El programa no puede certificar
  consentimiento, naturalidad ni integridad de lo no declarado.

## Reproducción

Usar el entorno e [insumos privados de 8.3](connected_digits_83.md#reproducción).
Los tests unitarios son sintéticos y no requieren insumos. Para el control
local de parámetros se requiere el archivo CV7 autorizado y FFmpeg.

```bash
python3 -B -m unittest discover -s tests -p 'test_natural_digits.py' -q
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -B -m scripts.benchmark_natural_digits --check-bank \
  --models "$MODELS" --selection "$SELECTION" --archive "$ARCHIVE"
```

Guardar con antelación la huella del JSON revisado (`shasum -a 256`)
y usar ese valor como `LEDGER_SHA256`, no recalcularlo para aprobar un
cambio. `LEDGER` es la ruta local al JSON. La primera orden verifica todos
los metadatos y los WAV de desarrollo sin abrir el tar. Con autorización,
ejecutar dos veces en destinos nuevos bajo un directorio privado existente.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
evaluate() {
  python3 -B -m scripts.benchmark_natural_digits \
    --models "$MODELS" --selection "$SELECTION" \
    --ledger "$LEDGER" --sha256 "$LEDGER_SHA256" "$@"
}
evaluate --preflight
for run in a b; do
  evaluate --archive "$ARCHIVE" --output "$PRIVATE/88-$run"
done
cmp "$PRIVATE/88-a/natural_digits_88.csv" "$PRIVATE/88-b/natural_digits_88.csv"
```

## Qué se calcula

1. Comprobar la cadena de huellas hasta [8.7](connected_grammar_87.md).
   Reproducir los bancos discretos y gaussianos en memoria con el código
   histórico y solo las 480 tomas de entrenamiento. Validar los 25 casos
   de toma completa, la huella de normalización, codebook, parámetros
   acústicos y duraciones antes y después. La huella es exacta: una
   plataforma numérica distinta puede fallar. Investigar sin sustituirla.
2. Extraer MFCC v2 de toda la onda una vez por toma (30/10 ms,
   preénfasis 0,97, 15 coeficientes). Sin recorte de energía, cortes
   conocidos ni reinicios. El buscador solo recibe modelos, perfil,
   muestras y tarea. Mantener silencio digital y Viterbi exacto.
3. Comparar control y [C](connected_duration_85.md) libres en ambos HMM.
   Para amplio, añadir C de 1–6 en ambos; para corto, añadir también C de
   2–4 en el gaussiano. No puntuar pares ni corto discreto. No escoger
   el formato más favorable para cada toma.
4. Aplicar [alineación de 8.2](connected_metrics_82.md) por toma y sumar
   errores antes de dividir. WER = (S+D+I)/palabras. CER análogo sobre
   caracteres sin espacios. Las tasas son fracciones; exactas y longitud
   correcta son conteos. `no_path` y `silence` son distintos y ambos
   acumulan todas las omisiones. `recovered/regressed` comparan exactas
   con C libre de la misma familia. Sin fronteras de referencia no se
   informa error temporal.
5. Una fila por familia, búsqueda y grupo. Leer `all` como total.
   Velocidad, pausa y repetición son tres desgloses superpuestos. Las
   tasas vacías indican ausencia de ejemplos, no cero errores. Mantener
   privados los agregados de grupos pequeños. No sumar estos resultados
   con los de montajes ni usarlos para elegir parámetros de prueba.

La validación local reprodujo la misma huella de los bancos en dos
reconstrucciones y las mismas transcripciones que 8.7 en silencio y un
tono. No es una medición de habla natural.
