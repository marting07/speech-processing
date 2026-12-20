# Auditoría funcional del reconocimiento de palabras aisladas

Nota de consolidación: la tabla recoge la auditoría histórica. En la versión
integrada, [HMM persistido](hmm_persisted.md) ya escribe de forma atómica;
la limitación de escritura sigue vigente para ANN e índices.

## Cambios por etapa

| Etapa | Qué se comprobó y corrigió | Límite |
|---|---|---|
| Audio e importación | WAV PCM mono/estéreo y normalización por tipo antes de mezclar; rechazo de muestras no finitas antes de guardar; una grabación nueva válida invalida los recortes anteriores. | Micrófono físico, permisos y saturación no verificados. La grabación aún espera en el hilo de UI; la cola en tiempo real y el reporte de desbordamientos quedan pendientes. Los topes de importación se aplican por ejecución. |
| Segmentación | Silencio digital y entradas no finitas ya no producen segmentos; control sintético de señal activa y márgenes. | Los recortes previamente encontrados en el corpus no se pueden reconstruir a partir del clip. Falta validar inicios/finales con límites anotados en voz real. El benchmark de dígitos usa clips completos: no mide este detector. |
| MFCC | Ventana simétrica de Hamming verificada contra SciPy. El guardado y las importaciones nuevos marcan MFCC v2; sin metadato se conserva el cálculo histórico v1. La app impide mezclar perfiles y calcula la consulta con el perfil del diccionario, índice o modelo. | No se corrigieron otras transformaciones con ventanas históricas. Para pasar a v2, crear un diccionario nuevo desde audio fuente y regenerar ANN/HMM e índices; no cambiar la etiqueta de matrices v1. |
| DTW e índices | Se descartan plantillas ilegibles o no finitas. El modo BK heredado usa un barrido exacto en consulta: DTW no garantiza la desigualdad triangular y la poda descartaba ganadores. Los demás índices conservan preselección aproximada. Los índices guardados sin perfil se deben reconstruir. | El modo BK puede ser más lento; todavía no se midió el costo con diccionarios grandes ni el recall de los otros índices. |
| HMM | Probabilidad cero ya no se convierte en un valor positivo artificial. El suavizado no habilita transiciones prohibidas, y el HMM persistido descarta resultados no finitos. La prueba compara la probabilidad con una enumeración independiente de rutas pequeñas. | Para aplicar la topología corregida a parámetros discretos previos, volver a entrenar. No se migró el formato de archivo de modelos. |
| Red neuronal y evaluación | Si cada entrada proporciona `speaker_id` con procedencia conocida, se reparte por grupo sin retirar una clase del entrenamiento. El modelo guarda una huella de la asignación y al evaluar rechaza cambios o cruces de grupo. Si faltan IDs, se informa que es una división por grabaciones y puede haber hablantes en común. | El importador no adivina el hablante. Un identificador de sesión no prueba una persona nueva ni una sesión separada. Faltan más datos verificados. |
| Persistencia | Diccionarios, índices, HMM y ANN cubiertos por pruebas de guardado/lectura con datos sintéticos. | Solo abrir modelos/índices de procedencia propia: los archivos locales heredados se deserializan con pickle. La escritura de los archivos de modelos/índices todavía no es atómica. |

Referencia para la ventana: [documentación de SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.windows.hamming.html).

## Controles con datos reales

- **Mismo piloto Google Speech Commands v2:** 60 casos, mismo plan y DTW; solo cambió la ventana. Sin referencias del mismo ID, **30/60 → 31/60**. Con otra toma del mismo dígito del mismo ID (y el ejemplo de otro dígito presente en ambos brazos con exposición), **49/60 → 51/60**. No se comprobó que la toma alternativa ocurriera en otra sesión.
- **Control nuevo de separación por ID del corpus:** 80 referencias y 30 consultas en diez clases balanceadas (8/3 por dígito), un clip por ID, IDs de ambos conjuntos disjuntos entre sí y excluidos del piloto anterior. Entrenamiento de la partición oficial train; consultas de la oficial test. Ningún ajuste basado en esos puntajes. Resultados de acierto: DTW **10/30**, HMM discreto **5/30**, HMM continuo **12/30**, ANN **7/30**. Son muestras pequeñas y no demuestran un ranking estable ni independencia del hablante. Los 59 clips reservados en español no se abrieron.
- Reproducción local: ejecutar `python scripts/audit_google_digits.py ARCHIVO_OFICIAL_TAR_GZ PLAN_LOCAL_DEL_PILOTO_JSON`. La salida solo muestra totales; no guardar el plan ni subir grabaciones.

Siguiente verificación: probar micrófono y segmentación con voz real anotada; resolver guardado atómico y formatos de modelo seguros; fijar un protocolo más amplio con varias sesiones por persona, reportando resultados por clase y por hablante. No presentar los porcentajes anteriores como rendimiento validado del producto.
