# 8.C8-v1 | Contrato de intercambio de dígitos en español

**Hito A: especificación documental para revisión.** Esta es la fuente
canónica única de Speech Processing y HTK-Digits. No hay aún exportador,
adaptadores, paquete de pruebas compartido ni medición real. Véanse el
[plan](../../ROADMAP.md#8c8-v1-interoperabilidad-con-htk-digits),
[Studio](corpus_studio.md) y las [garantías de 8.C7](corpus_partitions.md).

Speech Processing es el único productor del corpus, revisiones, particiones
y ejemplos de conformidad. HTK-Digits consumirá el paquete local en modo
de solo lectura, sin abrir SQLite ni duplicar captura o almacenamiento.
Cada repositorio mantiene su adaptador y sus dependencias. Ambos fijarán
la misma revisión de este documento antes de B. Un cambio incompatible
requiere otra versión, nunca reinterpretar un paquete ya producido.

## 1. Fronteras y archivos

La raíz privada elegida explícitamente por el operador contiene un juego
por protocolo y rol. No sincronizar ni subir paquetes, referencias, perfiles,
hipótesis, identificadores, rutas o huellas reales. Los dos motores leen los
mismos WAV. No necesitan copias por motor. La exportación no modifica Studio.

| Archivo | Cardinalidad y acceso |
|---|---|
| `package.json` | Un descriptor de una instantánea autorizada. Solo coordinador y validadores. |
| `manifest.jsonl` | Una fila por grabación incluida. Entrada del adaptador, no del decodificador. |
| `references.jsonl` | Una fila por grabación incluida. Solo validador y evaluador, separada de la entrada acústica. |
| `exclusions.jsonl` | Recuentos agregados de exclusión, sin audio ni identificadores. Puede estar vacío. |
| `audio/<recording_id>.wav` | Original completo por fila incluida. Ningún archivo para tomas excluidas. |
| `profile.json`, `hypotheses.jsonl` | Resultados privados en otro directorio nuevo por ejecución y motor. Nunca forman parte del paquete de entrada. |

**Separación obligatoria.** El coordinador valida, selecciona el rol y
asocia resultados por ID. Al decodificador solo le entrega la señal completa
(o sus bloques ordenados y fin de flujo) y la configuración fija de la
ejecución. No exponer IDs, rutas, rol, tarea, metadatos, consigna, referencia,
número de dígitos, pausas, cortes, duración objetivo ni perfiles por toma.
Nunca escoger gramática, umbrales ni longitud de salida usando la referencia.
El tamaño del búfer de audio no es una anotación. Reiniciar el estado entre
grabaciones. Fijar las hipótesis antes de unirlas a las referencias.

## 2. Codificación y validación

- JSON UTF-8 sin BOM. En JSONL, un objeto por línea con terminador LF,
  sin líneas vacías. Claves únicas; campos listados obligatorios y sin
  extensiones implícitas. Rechazar tipos incorrectos, valores no finitos,
  versiones desconocidas, enteros representados como booleanos y filas
  duplicadas, sobrantes o ausentes. El orden de filas no define identidad.
- Todos los objetos llevan `schema` = `"speech-digits-exchange-v1"` y
  `package_id`. Los ID son cadenas opacas ASCII que cumplen
  `[a-z0-9][a-z0-9_-]{0,63}`. No codificar nombres, rutas, texto, longitud
  hablada ni predicciones. El productor conserva la correspondencia privada
  con Studio; cada entidad mantiene su ID entre exportaciones. No regenerar
  ID por archivo, revisor, motor ni rol. Un paquete distinto usa otro ID.
- Cada `*_sha256` no nulo son 64 caracteres hexadecimales minúsculos.
  Los resúmenes de archivos se calculan sobre los bytes completos, sin
  recodificar. El operador fija por un canal local de confianza el SHA-256
  de `package.json`; no basta con que el paquete se declare válido. Una
  huella no concede acceso ni demuestra identidad o consentimiento.
- La ruta WAV debe ser exactamente `audio/<recording_id>.wav` con barra
  ASCII. Sin URI, ruta absoluta, unidad, barra inversa, escapes, enlaces
  simbólicos, componentes vacíos, `.` o `..`. Comprobar raíz y destino
  resueltos, archivo regular dentro de la raíz y unicidad de destino. Aplicar
  el mismo confinamiento a los archivos de metadatos. No buscar alternativas.
- Rechazar el lote completo ante corrupción, referencia inconsistente, permiso
  ausente o revocado, sello inválido o fuga. No omitir filas fallidas para
  mejorar el resultado. Reportar solo motivos y cantidades agregadas.

## 3. Descriptor y alcance

Campos de `package.json`, además de los dos comunes:

| Campo | Dominio |
|---|---|
| `protocol` | `personal`, `independent`, `pilot` o `synthetic`. No mezclarlos. |
| `role` | `train`, `dev` o `test`. Una exportación solo materializa el rol expresamente autorizado. |
| `seal_version`, `seal_sha256` | `studio-split-v1` y resumen completo del manifiesto verificado de 8.C7 para los dos primeros; ambos `null` para piloto y sintéticos. |
| `source_version` | `es-digits-personal-v1` para Studio; `synthetic-v1` para casos artificiales. |
| `authorization_id` | ID de la autorización privada vigente para el alcance y uso local en ambos motores; `null` solo si es sintético. |
| `created_utc` | Cadena UTC `YYYY-MM-DDTHH:MM:SSZ`. |
| `recordings`, `excluded` | Enteros: filas incluidas (> 0) y suma de exclusiones (≥ 0). |
| `manifest_sha256`, `references_sha256`, `exclusions_sha256` | Huellas de los tres JSONL respectivos, incluso para un archivo vacío. |

**Repartos reales sellados.** Antes de exportar y antes de cada uso, el
productor comprueba autorización vigente y `SplitLedger.verify()` contra el
registro privado. Comprueba igualdad exacta de miembros del rol, revisiones,
procedencia, WAV y sello. El consumidor valida la instantánea autorizada y
su huella fijada; si no puede confirmar vigencia con el productor, no usa
una copia antigua. Un sello no autoriza compartir voz ni consumir la reserva.
En modo personal conservar sesiones 1–3 para adaptación, 4 para desarrollo,
5 para prueba, con sus fechas UTC. En independiente separar personas
globalmente, no por carpeta o sesión. Comprobar conjuntamente los roles en
origen sin entregar otros roles al motor. No cruzar tomas, PCM, calibraciones,
bloques ni derivados entre conjuntos; heredar el rol de todos los padres.
Todo ajuste, incluidas normalizaciones aprendidas y codebooks, exige
`require_training`. No hay autorización de prueba real en 8.C8.

**Piloto.** El plan de 50 es exploración independiente de los repartos de
8.C7: únicamente `protocol=pilot`, `role=dev`, sin sello ni sustituto ficticio.
Verificar procedencia del plan, participantes activos, autorización específica,
última revisión e integridad. No entrenar, reclasificar como prueba ni mezclar
con un reparto sellado. **Sintéticos:** exclusivamente señales artificiales,
sin participantes ni permiso simulado; pueden simular los tres roles en
paquetes separados para comprobar aislamiento. Nunca son evidencia real.

## 4. Inventario, referencias y exclusiones

Campos de cada fila de `manifest.jsonl`, además de los comunes:

| Campo | Tipo y regla |
|---|---|
| `recording_id` | ID único de toma original; clave de unión con referencias y resultados. |
| `speaker_id`, `assignment_id`, `session_id`, `run_id`, `prompt_id` | ID seudónimos estables de persona, plan asignado, sesión planificada, bloque de calibración y consigna. Obligatorios para habla real. En sintéticos usar IDs de prueba o `null` si no aplican. |
| `session_number` | Entero desde 1 dentro del plan; 1 en piloto, 1 a 5 en plan completo. `null` si no aplica en sintéticos. |
| `origin`, `role` | `studio` o `synthetic` según descriptor; rol idéntico al del descriptor. |
| `captured_utc`, `environment` | Fecha UTC de guardado según el formato del descriptor, obligatoria en Studio; entorno `quiet`, `noisy`, `other` o `null` si no consta. Fecha `null` solo para sintéticos. |
| `wav`, `wav_sha256`, `pcm_sha256` | Ruta relativa, resumen del contenedor y resumen de las muestras PCM originales intercaladas en orden temporal, sin cabecera. |
| `sample_rate_hz`, `channels`, `bits_per_sample`, `samples` | Enteros 16000, 1, 16 y número positivo exacto de muestras, contrastados con el archivo. |

WAV RIFF PCM lineal firmado, little-endian, mono. Rechazar compresión,
flotantes, truncamiento o muestras sobrantes. Conservar silencios, amplitud
y duración: ni recorte ni filtro, normalización o remuestreo al intercambiar.
Si el motor requiere 8 kHz, derivar en memoria tras validar el original y
documentar el perfil. No asumir paridad de características entre motores.

Campos de `references.jsonl` además de los comunes: `recording_id`,
`revision` (entero ≥ 1), `verified` (booleano `true`), `kind`, `literal`,
`digits`, `speed`, `pause`, `requested_digits`, `requested_speed` y
`requested_pause`. Unir por `(package_id, recording_id)`, nunca por posición.

- Habla: `kind=isolated` si lo oído es un dígito, `connected` si son dos o
  más. `literal` es la cadena revisada; `digits` es cadena ASCII `[0-9]+`,
  nunca número. Validar con el [normalizador de Studio](../../speech_processing/data/corpus_review.py):
  separar por espacios en blanco, ignorar mayúsculas y convertir palabras
  de «cero» a «nueve» o grupos de cifras ASCII sin perder ceros. No eliminar
  tokens desconocidos. Por ejemplo, «cero cero seis» da `"006"`, no `6`.
- `speed` observada: `slow`, `normal` o `fast`. `pause` interna observada:
  `yes` o `no` en conectadas, `n/a` en aisladas. Campos `requested_*` con
  iguales dominios según la consigna original, no según el texto oído.
  La consigna puede diferir de la lectura. En habla sintética sin consigna,
  los tres solicitados son `null`. No completar ausencias por inferencia.
- Controles sin voz: `kind=silence` o `noise`, `literal=""`, `digits=""`,
  velocidad, pausa y los tres solicitados en `null`. En v1 son casos
  sintéticos explícitos. No convertir tomas rechazadas ni calibraciones
  ambientales en referencias de silencio. Una referencia vacía no es un
  dato ausente. No usar `null` fuera de los casos indicados.
- En Studio solo se admite la última revisión verificada y autorizada.
  En sintéticos `revision` es la versión del caso y `verified` indica verdad
  de diseño, no revisión humana. No comunicar al decodificador ningún campo.

Cada fila de `exclusions.jsonl` añade `reason` y `count` (entero positivo).
Un motivo primario por toma, primera coincidencia en este orden:
`not_authorized`, `withdrawn`, `out_of_scope`, `pending`, `draft`, `rejected`,
`missing_metadata`. Una fila agregada por motivo presente, sin datos
personales. Aplicar a candidatos antes de formar el paquete; una exclusión
que rompa la pertenencia exacta de un rol sellado invalida la exportación.
La corrupción y la fuga son errores, no motivos de exclusión selectiva.

## 5. Ejecución y puntuación común

Cada `profile.json` añade a los campos comunes `execution_id` (ID de
ejecución, distinto del bloque de captura), `engine`, `engine_version`, `variant`
(cadenas no vacías), `model_sha256`, `config_sha256`, `input_rate_hz`
(entero positivo), `streaming` (booleano) y `block_samples` (entero positivo
a 16 kHz o `null` en lote). Fijar de antemano el modelo y el archivo de
configuración local con preprocesamiento, remuestreo, ventanas, VAD,
gramática, búsqueda, parámetros y política de bloques. Para hipótesis
prefijadas usar `engine=fixture` y ambos hashes en `null`.

Una fila de `hypotheses.jsonl` por toma y ejecución: campos comunes,
`recording_id`, `execution_id` del perfil, `status` (`ok` o `no_path`),
`digits` (cadena ASCII de cero o más cifras), `first_partial_ms`,
`finalize_ms` y `compute_ms`. Una salida vacía válida es `ok` con `""`;
`no_path` requiere `""`, se cuenta también por separado y no se omite.
Un fallo técnico o una fila ausente invalida la corrida. No imputar aciertos.

Ejemplo sintético de dos filas **en archivos distintos**, sin audio ni
paquete real. Primero la referencia; después, una hipótesis prefijada:

```json
{"schema":"speech-digits-exchange-v1","package_id":"example","recording_id":"a1","revision":1,"verified":true,"kind":"connected","literal":"cero cero seis","digits":"006","speed":"normal","pause":"no","requested_digits":null,"requested_speed":null,"requested_pause":null}
```

```json
{"schema":"speech-digits-exchange-v1","package_id":"example","recording_id":"a1","execution_id":"fixed","status":"ok","digits":"06","first_partial_ms":null,"finalize_ms":null,"compute_ms":null}
```

**Alineación.** Una palabra es un dígito. Alinear por grabación antes de
sumar, con la convención de [sequence_metrics.align](../../speech_processing/recognition/sequence_metrics.py).
Inicializar bordes con borrados D e inserciones I. Para cada prefijo de
referencia (filas) e hipótesis (columnas), minimizar lexicográficamente
`(S+D+I, −aciertos)`. Coste unitario por S, D o I, cero por acierto C.
En empate residual preferir diagonal C/S, luego D, luego I, en cada celda.
Retroceder desde la última celda e invertir la ruta. No modificar resultados
históricos de ninguno de los motores.

| Referencia | Hipótesis | Ruta | S | D | I | Exacta hablada |
|---|---|---|---:|---:|---:|---|
| `"0"` | `"0"` | C | 0 | 0 | 0 | sí |
| `"006"` | `"06"` | DCC | 0 | 1 | 0 | no |
| `"12"` | `"21"` | ICD | 0 | 1 | 1 | no |
| `"663"` | `"673"` | CSC | 1 | 0 | 0 | no |
| `"01"` | `"001"` | ICC | 0 | 0 | 1 | no |
| `"7"` | `""` (sin ruta) | D | 0 | 1 | 0 | no |

- **WER micro** = suma de S+D+I / suma de dígitos hablados de referencia.
  **Exactas** = tomas habladas con igualdad completa / tomas habladas.
  En la tabla: S=1, D=3, I=2, N=12, WER=6/12=50 %, exactas=1/6.
  En `12` frente a `21` hay un acierto, no dos sustituciones.
- **Sin voz**, fuera de ambos denominadores: falsos dígitos/min =
  `60 × 16000 × suma de dígitos emitidos / suma de muestras sin voz`.
  Informar silencio, ruido y conjunto. Ejemplo: 10 s de silencio con
  `"09"` y 5 s de ruido con `""` dan 12, 0 y 8 dígitos/min respectivamente.
  Informar numeradores y denominadores; si el denominador es cero, usar
  `null`, no cero. No promediar porcentajes por toma.

**Tiempos.** Reloj monotónico en milisegundos, valores finitos no negativos.
`first_partial_ms`: desde la entrega del primer bloque hasta la primera
hipótesis parcial no vacía, no la definitiva. `null` si no existe o en lote.
`finalize_ms`: desde la entrega del último bloque con fin de flujo hasta
obtener el resultado definitivo, incluida la búsqueda final; `null` en lote.
Reproducir bloques incrementales a ritmo real y registrar el tamaño.
`compute_ms`: tiempo de procesamiento activo por toma desde las muestras
validadas, incluyendo conversión, extracción, decodificación y cierre, sin
esperas de reproducción, carga inicial, lectura del paquete ni puntuación.
**RTF** = suma de `compute_ms` / suma de duración original en ms.
No confundir con latencia. Informar n, mediana y p95 de latencias disponibles
por perfil (mediana de los dos centrales si n par; p95 de rango superior
`ceil(0,95 × n)`, desde 1). En hipótesis prefijadas los tres tiempos son
`null`; no comparar rendimiento entre entornos distintos.

## 6. Puerta de interoperabilidad

**B, pendiente:** adaptadores propios y un único conjunto sintético que
cubra aislados, conectados, ceros iniciales, repeticiones, pausas, silencio
y ruido. Exigir mismas muestras originales, pertenencia, referencias y
puntuación de las hipótesis prefijadas. Probar rechazo de rutas inseguras,
corrupción, permisos inválidos, duplicados entre roles y referencias
incompletas. No exigir predicciones idénticas. HTK-Digits conserva su VAD,
diagnóstico y Viterbi incremental; original, 1B y el futuro 1C se distinguen
por perfil y no cambian este contrato.

**C, pendiente:** solo tras superar B y con autorización vigente, primera
exportación y piloto de desarrollo, sin prueba ni cambios en modelos
congelados. 8.C9 y cualquier uso real de prueba requieren otra decisión.
