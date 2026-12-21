# 8.C7 | Particiones de Speech Corpus Studio

[Studio](corpus_studio.md) · [Protocolo](../../speech_processing/data/corpus_split.py) ·
[Registro privado](../../speech_processing/data/corpus_ledger.py) ·
[Ventana](../../speech_processing/app/partition_dialog.py) ·
[Pruebas](../../tests/test_corpus_partitions.py)

Separar las fuentes antes de calcular características o ajustar modelos.
Esta etapa no decodifica, no entrena, no consume reservas y no modifica C
ni el protocolo 8.8. Un sello registra asignaciones; no indica que se haya
evaluado la prueba ni que la cohorte sea independiente de corpus externos.

## Uso

1. Seleccionar un hablante activo y un plan guardado en **Corpus > Speech
   Corpus Studio**. Abrir **Explore and review > Partitions**. La cola, sus
   filtros y la sesión visible no definen el alcance.
2. Elegir el protocolo. **Preview** comprueba los WAV y el inventario en
   memoria sin crear tablas. En modo independiente lee los planes de todos
   los hablantes activos. En modo personal revisa el plan elegido y los
   pilotos activos para detectar reutilización.
3. Revisar tomas, hablantes, sesiones, dígitos distintos y exclusiones.
   Resolver las pendientes y borradores. Una grabación rechazada queda en
   el inventario pero fuera de los tres conjuntos. No cambiar la semilla,
   transcripciones o rechazos para optimizar la prueba.
4. **Seal** exige confirmación explícita. Comprobar previamente permisos,
   identidad única por persona, que la colección haya terminado y que no
   haya material de otras reservas. La aplicación comprueba cobertura, no
   que se hayan grabado todas las consignas, ni un mínimo estadístico.
   No sellar una prueba de micrófono ni datos parciales por accidente.
5. **Verify seal** reconstruye y compara el manifiesto. Si ya existe un
   sello, **Preview** verifica el existente. Si falla, detener el estudio:
   no borrar el sello ni reconstruirlo con otras particiones. Un protocolo
   sucesor requiere otra versión y una revisión del historial de uso.

## Reglas fijas de studio-split-v1

Solo participa la última revisión verificada de una toma con hablante
activo. Cada conjunto debe ser no vacío y cubrir los diez dígitos oídos
entre aisladas y conectadas. La cobertura combinada no garantiza cobertura
para cada tarea, palabra, par o velocidad. Comprobarlas antes de evaluar.
El piloto de 50 es desarrollo exploratorio separado; nunca entra en el reparto.

| Protocolo | train | dev | test |
|---|---|---|---|
| Personal, un plan de 500 | Sesiones 1 a 3, adaptación | Sesión 4 | Sesión 5 |
| Independiente, global | Hablantes restantes | Segundo bloque | Primer bloque |

**Personal.** La persona es deliberadamente la misma. Debe haber tomas
verificadas en las cinco sesiones, en fechas UTC distintas y crecientes.
Por sesión, la autorización del bloque de captura y el guardado de las tomas
verificadas deben caer en un único día UTC. No dividir una sesión a medianoche
UTC. Un piloto de la misma persona debe terminar antes del primer día.
Las marcas temporales son las registradas por Studio, no una auditoría
externa del reloj ni del día local.

**Independiente.** Agrupar todas las asignaciones de una persona. Excluir
a quienes tengan grabaciones de piloto o una reserva personal previa.
Mínimo técnico: tres hablantes elegibles. Ordenar los identificadores por
SHA-256 del JSON canónico de [versión, 42, identificador], con desempate
por identificador. Para N personas, cada bloque reservado mide
`max(1, (N + 2) // 5)`. El resto es entrenamiento. La proporción aproximada
60/20/20 es por persona, no por toma. No se vuelve a sortear si falta una
clase. La reproducibilidad requiere el mismo registro y sus identificadores,
no volver a dar de alta a los participantes.

## Prevención de fugas

- Verificar la integridad del diseño, la revisión y los WAV originales y
  ambientales. Comparar también el PCM16 mono de 16 kHz sin cabecera para
  descubrir copias exactas aun si cambió el contenedor. Una sesión, una
  calibración o el mismo PCM no pueden cruzar conjuntos. Si las reglas son
  incompatibles se bloquea el reparto en vez de mover una toma suelta.
- No agrupar por texto: dos pronunciaciones de «seis» no son la misma
  grabación. Las repeticiones de una secuencia permanecen en una sola toma.
  No se detectan automáticamente copias recortadas, remuestreadas o con
  ganancia distinta. Un UUID tampoco prueba identidad física. Revisar la
  procedencia, los alias y el uso anterior fuera del registro.
- Al integrar 8.C8, obtener la partición con `SplitLedger.verify()`.
  Para cada derivado usar `role_for(*parents)` con todos los IDs de toma
  de origen. Rechazar fuentes ausentes o roles mezclados. Nunca volver a
  sortear ventanas, segmentos ni aumentos. Usar `require_training(*parents)`
  antes de ajustar CMVN, PCA, plantillas, codebooks o modelos. Solo desarrollo
  para seleccionar parámetros; prueba posterior una vez con parámetros fijos.
  Son controles para futuros adaptadores, no cambios a reconocedores existentes.
- `studio_partitions_v1` y `studio_members_v1` se añaden en una transacción
  a la base SQLite privada. El sello vincula versión, semilla, inventario,
  roles, revisiones, hashes del plan y del audio, calibraciones y fechas.
  El SHA-256 detecta cambios, no autentica al propietario. No publicar
  manifiestos, identificadores, huellas, transcripciones ni audio.
- Una reserva por persona y un sello global por registro en esta versión.
  Las revisiones posteriores siguen permitidas por motivos de corrección,
  pero un cambio del inventario en alcance invalida la verificación. Incluye
  altas de nuevas tomas, retiradas y cambios en registros excluidos del
  alcance auditado. La retirada nunca habilita reutilizar una reserva.

## Reproducción sintética

```bash
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg python3 -B -m unittest discover -s tests -p 'test_corpus_partitions.py' -v
```

El ensayo de diseño usa metadatos sintéticos y cadenas de referencia del
generador de semilla 42 como observaciones simuladas, no anotaciones reales.
Para un plan completo da 300/100/100 tomas. Para diez personas con un plan
cada una da 6/2/2 personas y 3000/1000/1000 tomas. En ambas simulaciones
hay diez dígitos por conjunto, cero cruces de origen, ambiente o bloque y
el mismo resumen al invertir el orden. Las pruebas SQLite adicionales usan
WAV sintéticos, revisiones simuladas y directorios temporales. No son una
medición de reconocimiento ni una verificación de hardware.
