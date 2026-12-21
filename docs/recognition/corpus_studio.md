# Speech Corpus Studio | 8.C1 a 8.C7

[Plan de trabajo](../../ROADMAP.md#8c--speech-corpus-studio) ·
[Generador](../../speech_processing/data/corpus_plan.py) ·
[Registro](../../speech_processing/data/corpus_store.py) ·
[Pruebas](../../tests/test_corpus_studio.py)

**Pregunta del estudio personal:** ¿cuánto mejora un reconocedor para una
misma persona en días posteriores? Un participante permite investigar
cambios de sesión, ritmo y entorno. No demuestra generalización a otros
hablantes, no satisface [8.8](natural_digits_protocol_88.md) ni aporta una
reserva independiente de palabras aisladas. Permite planificar, grabar,
revisar lo oído y explorar la cobertura del corpus.
No entrena ni modifica C, el diccionario, los modelos o los controles previos.

## Probar sin micrófono

1. En la raíz, con el entorno del proyecto, ejecutar
   `python3 -m speech_processing`. Abrir **Corpus > Speech Corpus Studio**.
2. En **Preview only** elegir piloto o diseño completo y una semilla
   entera de 0 a 2147483647. Cambiar **Session** y revisar la lista.
   La primera vista no crea archivos de participantes.
3. Solo para un adulto que acepta el registro local, usar **Add speaker**.
   No dar de alta a la misma persona dos veces. Elegir su código y pulsar
   **Save plan** una vez. Se asigna el plan completo, no solo la sesión
   visible. **Plan** recupera el diseño guardado; **New design** prepara otro.
4. **Withdraw** requiere confirmación. Bloquea nuevas asignaciones sin borrar
   el historial. No equivale al borrado de datos. La confirmación inicial
   no verifica identidad ni autoriza grabar, publicar o compartir la voz.

## 8.C1 | Límites del registro

SQLite local bajo `private_experiments/corpus_studio/studio-v1.sqlite3`
desde el directorio de trabajo. Usar la raíz del proyecto, en disco local
privado, fuera de carpetas sincronizadas. Git ignora el directorio. Permisos
POSIX 0700/0600 al crearlo; **no hay cifrado de aplicación**. No publicar
identificadores, archivos auxiliares ni copias de la base.

El alta genera un UUID aleatorio y registra la fecha UTC; la retirada
marca otra fecha. No se piden nombre, correo ni fecha de nacimiento.
Cada asignación tiene UUID, hablante, fecha, protocolo
`es-digits-personal-v1`, tamaño, semilla, JSON canónico completo y SHA-256.
Una sesión planificada se identifica por asignación y ordinal desde 1;
una consigna añade el ordinal de fila desde 1. No son todavía identificadores
de sesión de captura o toma. Se comprueba el contenido al recuperar el plan.
No se sustituye un diseño duplicado para la misma persona ni se migra un
esquema desconocido. El resumen detecta discrepancias, no autentica al autor.
Cambios futuros de algoritmo requieren otra versión y conservar el lector v1.

## 8.C2 | Experimento reproducible

Primero probar 50 consignas y revisar la captura antes de comprometerse con
500. El piloto es desarrollo aparte, **no** las primeras 50 del plan completo.
Para este último, realizar una sesión por día en cinco días distintos.

| Consignas | Piloto | Por día completo | Total completo |
|---|---:|---:|---:|
| Aisladas | 20 | 40 | 200 |
| Conectadas de 2, 3, 4, 6 y 8 dígitos | 5 por longitud | 10 por longitud | 50 por longitud |
| Adicionales de 4 con repetición consecutiva | 5 | 10 | 50 |
| Total | 50 | 100 | 500 |

- Con un generador aleatorio local de Python 3.13 se permutan los diez
  dígitos. Una fila rota el alfabeto; en el piloto se avanza de dos en dos.
  Los pares usan un desplazamiento distinto cada día. En las demás longitudes
  se rechazan bloques que repitan secuencias ya presentes en ese plan.
- Las filas ordinarias usan dígitos distintos. El bloque adicional introduce
  dobles en el piloto y cinco dobles y cinco triples por día completo.
  Cada día completo contiene cuatro aisladas por dígito y 31 apariciones de
  cada dígito contando todo. Son 155 por dígito en cinco días. En el piloto,
  las 155 posiciones se reparten entre 15 y 16 por dígito.
- Se rotan tres velocidades y dos instrucciones de pausa interna. Cada cruce
  aparece cinco veces en las 30 secuencias del piloto y diez veces en las
  60 de cada día completo. Una aislada no lleva pausa interna. Finalmente
  se baraja el orden de presentación dentro de cada sesión.
- El balance es marginal, no garantiza todos los pares ni todas las
  combinaciones palabra/ritmo. Puede haber coincidencias entre planes.
  Conservar ceros iniciales. Una consigna completa como «seis seis tres uno»
  es una instrucción, **no** lo que se oyó. No pautar dígito por dígito.

Reproducir sin crear un registro de hablantes:

```bash
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg python3 -B -m unittest discover -s tests -p test_corpus_studio.py -v
python3 -B -c 'from speech_processing.data.corpus_plan import design; print(design(500, 42).digest)'
```

Para 500 y semilla 42, el SHA-256 esperado es
`6ad54c6c0c3f52f9179d94f6e2123628194dbba612a5142c0e4616382b16171f`.
Las pruebas recorren 41 semillas por diseño, incluidos los extremos,
y usan directorios temporales y Qt sin pantalla. No miden reconocimiento.

## 8.C3 | Captura guiada privada

[Ventana](../../speech_processing/app/capture_dialog.py) ·
[Micrófono](../../speech_processing/data/corpus_mic.py) ·
[Persistencia](../../speech_processing/data/corpus_capture.py)

1. Seleccionar hablante activo, plan guardado y sesión. Abrir **Guided
   recording**. Confirmar autorización específica para voz y ambiente. El
   registro del participante no abre el dispositivo ni otorga este permiso.
2. Pulsar **Calibrate (3 s)** sin hablar. Se usa el micrófono predeterminado
   en mono PCM16 a 16 kHz. Si el sistema deniega acceso o el dispositivo no
   admite el formato, revisar permisos y entrada; no hay cambio de tasa oculto.
3. Revisar el nivel del fondo. Pulsar **Record**, dejar silencio breve,
   leer la secuencia completa con el ritmo y la pausa pedidos y terminar con
   otro margen antes de **Stop**. Límite: 12 s. El medidor presenta tiempo y
   pico de los últimos 100 ms. Se descarta una captura con interrupciones
   notificadas por el dispositivo, sin muestras o con espera excesiva.
4. **Listen** reproduce el original. **Discard take** lo descarta de memoria;
   no guarda rechazos. **Save and next** es el único paso que escribe audio.
   No repetir hasta que el reconocedor acierte: no se ejecuta un reconocedor.
5. Cerrar o desmarcar el permiso descarta la toma pendiente. Al volver a
   la misma sesión se retoma la primera consigna sin guardar. Confirmar el
   permiso otra vez y recalibrar. Recalibrar también si cambia el entorno.
   **Withdraw** impide nuevas capturas, no borra registros anteriores.

La primera toma aceptada de cada calibración crea en la misma transacción
el registro de captura (`studio_runs_v1`, autorización UTC, perfil, métricas
y WAV ambiental) y la toma (`studio_takes_v1`, UUID, fecha UTC, métricas y
WAV). Los WAV son BLOB separados con SHA-256 en la base privada de 8.C1;
no se exportan. La tabla original de planes no se reescribe. Se conserva
exactamente la señal PCM entregada por el dispositivo, sin VAD destructivo,
normalización, preénfasis ni remuestreo por Studio. El dispositivo o el
sistema operativo podrían aplicar sus propios procesos. Solo una toma
guardada por asignación, sesión planificada y ordinal. No hay sobrescritura,
transcripción automática, etiqueta verificada ni partición.

## 8.C4 | Control acústico desde cero

[Cálculo](../../speech_processing/dsp/corpus_quality.py) ·
[Pruebas](../../tests/test_corpus_capture.py). Perfil `studio-energy-v1`:

- Dividir las muestras por 32768. Calcular RMS en dBFS como
  `10 log10(media(x²))` y pico como `20 log10(max |x|)`, con piso de
  −120 dBFS. Contar saturación en ambos extremos de PCM16.
- Calibrar con las 48.000 muestras de ambiente. Rechazar silencio digital,
  RMS ≥ −20 dBFS o pico ≥ −0,1 dBFS. Avisar si el RMS supera −40 dBFS o
  alguna trama supera en más de 10 dB el RMS del ambiente.
- Tramas de 20 ms sin solape, incluida la fracción final. Iniciar cada toma
  inactiva. Abrir al alcanzar `max(−55, RMS_fondo + 10)` dBFS y cerrar
  por debajo de ese umbral menos 4 dB. Umbrales constantes entre calibraciones.
  La histéresis evita alternar al cruzar repetidamente el umbral superior.
- Sumar muestras activas y guardar el inicio y el fin exclusivo de actividad.
  Contraste = RMS de las muestras de tramas activas en dBFS menos el RMS
  ambiental en dBFS. No es una estimación de SNR limpia ni de probabilidad.
- Sin actividad no se guarda. Se exige confirmación ante cualquier aviso
  de calibración o toma: saturación, pico inferior a −30 dBFS, contraste
  menor de 15 dB, actividad de menos de 100 ms o a menos de 100 ms de un
  extremo, o límite de tiempo. Revisar por escucha antes de aceptar.

Son parámetros operativos iniciales, no umbrales validados con hablantes.
Ruido impulsivo puede activar el detector y una fricativa débil puede no
activarlo. Los avisos de borde no demuestran que la palabra esté cortada.
Ejecutar sin hardware:

```bash
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg python3 -B -m unittest discover -s tests -p 'test_corpus*.py' -q
```

El control sintético de un segundo tiene 9.600 muestras activas (60 %),
pico −12,04 dBFS y contraste 48,16 dB. Las pruebas cubren tres niveles de
fondo, histéresis, pérdida de bloques, retirada, escritura fallida,
reanudación y conservación de muestras. Falta comprobar hardware y escucha.

## 8.C5 | Anotación humana con historial

[Ventana](../../speech_processing/app/review_dialog.py) ·
[Revisiones](../../speech_processing/data/corpus_review.py) ·
[Archivo privado](../../speech_processing/data/corpus_archive.py)

1. En **Corpus > Speech Corpus Studio**, elegir un hablante activo y su
   plan guardado. Abrir **Explore and review**. En **Recordings** elegir
   **Pending**, seleccionar una fila y pulsar **Review selected**.
2. Pulsar **Listen** y escribir en **Heard** lo que se oyó, no lo que se
   pidió. No escribir nombres ni otra información personal. La consigna se
   oculta inicialmente; **Compare with prompt** permite contrastarla sin
   rellenar campos. No es una lectura ciega independiente: el plan se puede
   consultar y el historial anterior es visible.
3. Registrar la velocidad observada y si hubo pausa interna. Para un solo
   dígito oído usar **N/A**, incluso si se habían pedido varios. Identificar
   al revisor con un código local `R` seguido de uno a seis dígitos, sin nombre.
4. **Draft** conserva una lectura tentativa. **Rejected** exige un motivo
   (por ejemplo, ruido, corte, solapamiento o habla no numérica). No elimina
   el WAV ni modifica el progreso de captura. **Verified** exige una cadena
   de dígitos válida, ambas condiciones y confirmación humana explícita.
   El control se habilita cuando transcurre la duración de la reproducción
   iniciada sin error; interrumpirla antes obliga a repetirla. El temporizador
   no garantiza que el dispositivo sea audible ni que el revisor haya escuchado.
5. Pulsar **Save revision**. Para corregir, reabrir la toma y guardar otra
   revisión. Cancelar no escribe cambios. Si cambió la revisión en otra
   ventana, recargar antes de volver a editar.

Se conserva el literal tal como se escribió. El normalizador acepta palabras
españolas de cero a nueve sin distinguir mayúsculas y grupos de cifras ASCII,
separados por espacios. No elimina palabras desconocidas ni puntuación para
forzar coincidencias. Se puede guardar texto incierto en un borrador. Una
lectura distinta de la consigna puede estar perfectamente verificada.

La primera escritura añade `studio_reviews_v1` a la base privada sin alterar
las tablas previas. Guarda toma, número de revisión, UTC, SHA-256 de origen,
código del revisor, literal, dígitos, condiciones, decisión y motivo. Se
comprueba el plan y la vigencia del hablante; la reproducción y el guardado
verifican el WAV seleccionado. El listado trabaja con metadatos, no audita
los bytes de todo el corpus. **Withdraw** impide volver a abrir, reproducir
o anotar desde Studio; no borra datos. No se publican voces ni anotaciones.

## 8.C6 | Explorador y cobertura observada

[Explorador](../../speech_processing/app/corpus_explorer.py) ·
[Pruebas sintéticas](../../tests/test_corpus_review.py)

- Seleccionar el hablante y el plan en Studio; elegir una sesión o **All
  sessions** en el explorador. No se mezclan planes ni se infiere cuántas
  personas distintas hay a partir de los archivos.
- El resumen muestra tomas guardadas frente a consignas planificadas,
  pendientes, borradores, verificadas, rechazadas, motivos y avisos del
  fondo o de la toma. Los descartes antes de guardar en 8.C3 no se cuentan.
- La cola se filtra por decisión, advertencias, diferencias con la consigna
  o subcadena de dígitos oídos. **Refresh** recupera las últimas revisiones.
  Los filtros de la cola no alteran los denominadores del resumen.
- **Verified coverage** cuenta solo tomas cuya última revisión es verificada.
  Si se reabre como borrador o se rechaza, la revisión anterior deja de
  contar. Se informan ocurrencias por dígito, pares ordenados (fila origen,
  columna destino), tomas con al menos una repetición consecutiva, diferencias
  de dígitos y cruces de velocidad y pausa observadas.
- Ejemplo: «cero seis seis tres» y «cero» producen `0663` y `0`, cinco
  posiciones y tres pares distintos de 100 posibles: `06`, `66` y `63`.
  No se añade `30` entre tomas. Hay una toma con repetición. Estas diferencias
  no son errores de un reconocedor ni una medición de WER.

El comando de pruebas de 8.C4 también incluye estas etapas. Usa WAV
sintéticos, reproducción simulada y bases temporales. Verifica aislamiento,
historial, escritura obsoleta, salida de audio fallida, retirada y conteos.
## 8.C7 | Particiones reproducibles

Desde **Explore and review > Partitions** se puede previsualizar, sellar
y verificar una partición privada. Consultar [reglas de separación y
prevención de fugas](corpus_partitions.md) antes de confirmar. El piloto
no se usa para prueba. La integración y la evaluación siguen pendientes.

## Coordinación con HTK-Digits | intercambio pendiente

La otra sesión informó de un Viterbi incremental con GMM-HMM, silencio
explícito, VAD adaptativo y evaluación guiada. Su entrada de entrenamiento
actual usa palabras aisladas MSWC por CSV, no sesiones naturales JSONL.
No intercambiar modelos o MFCC suponiendo que las escalas coinciden.

| Etapa | Decisión que probar en ambos sistemas |
|---|---|
| 8.C3 | Ya se conserva WAV a 16 kHz. Crear derivados trazables de 8 kHz solo cuando el perfil lo requiera. |
| 8.C4 | Se adoptaron la calibración de 3 s y los márgenes de 10 y 4 dB. No se importó código ni se replicó el seguimiento continuo del fondo de HTK-Digits. |
| 8.C5–6 | Registrar texto oído y verificado, velocidad y pausa observadas, errores de lectura y cobertura. Conservar repeticiones y rechazos con motivo, no solo aciertos. |
| 8.C7 | Verificar el sello y heredar el rol de las tomas originales antes de producir derivados para cualquiera de los motores. |
| 8.C8 | Proponer adaptadores de lectura privados. Compartir desde este proyecto el análisis de reinicios y duraciones, gramáticas finitas y controles distintos de silencio digital y fondo real. |
| 8.C9 | Alinear por toma y sumar sustituciones, omisiones e inserciones. WER = (S+D+I)/N, exactas por secuencia y falsos dígitos/minuto sin voz aparte. Para el motor incremental: revisiones, latencia mediana y p95, tiempo de proceso/duración. |
| 8.C10 | Comparar referencia fija con MAP y MLLR en copias, con 5/10/20/50/100 tomas anidadas de adaptación. Evaluar CMVN y VTLN por separado, sin aprender de prueba. |

**Contrato de intercambio pendiente:** JSONL versionado con protocolo,
IDs seudónimos de hablante/sesión/toma/consigna, ruta WAV relativa, tasa,
canales, procedencia, entorno, condición solicitada y observada por separado,
transcripción literal revisada, cadena normalizada, verificación y partición.
Separar permiso de uso y elegibilidad de cada toma. Mantener modelo, perfil
DSP, gramática, configuración del decodificador e hipótesis en otro registro.
No pasar consigna, longitud esperada, referencia o cortes al decodificador.
Distinguir habla natural, audio concatenado y controles sin voz. No hay aún
exportador, sincronización ni validación cruzada entre repositorios.
