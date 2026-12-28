# T.8 | Explorar la atención de una palabra aislada

[Protocolo previo](transformer_t8_protocol.md) · [Cálculo](../../experiments/attention_t8.py) · [Visor Qt](../../experiments/attention_view_t8.py) · [Agregados](transformer_t8_results.json) · [Pruebas](../../tests/test_attention_t8.py)

## Abrir el visor

Desde la raíz en el entorno del proyecto, sin corpus ni entrenamiento:

```sh
python3 -B -m scripts.visualize_transformer_t8
```

En **Resumen**, elegir representación y semilla, bloque y cabeza. La matriz
muestra referencias en filas, predicciones en columnas y rechazos al final.
Cambiar de cabeza no cambia la decisión del modelo. La gráfica de concentración
resalta la cabeza seleccionada; debajo aparecen sus pesos por tercio y la
distancia media entre consulta y clave. Azul indica aciertos y naranja errores
con atención. Las escalas verticales se ajustan: comparar los valores impresos.
Añadir `--report` para imprimir solo el informe agregado incluido.

## Inspección local autorizada

Para habilitar **Palabras** hacen falta los tres insumos de [T.6](transformer_t6.md)
y ffmpeg. MODELS es el directorio del manifiesto de energía, no un Transformer
persistido. El comando reconstruye los seis modelos en memoria antes de abrir
la ventana. No se carga el corpus al iniciar la aplicación habitual.

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B -m scripts.visualize_transformer_t8 \
  --models "$MODELS" --selection "$SELECTION" --archive "$ARCHIVE"
```

1. Seleccionar **Palabras**, Log-Mel / 17, **Errores**, referencia **seis**
   y predicción **tres**. Usar Anterior y Siguiente para recorrer coincidencias.
   El contador es relativo al filtro, no identifica hablantes ni archivos.
2. Comparar el espectrograma log-Mel sin normalizar (también para el modelo
   MFCC) con el mapa. El eje horizontal es el tiempo de la clave; el vertical
   del mapa, el de la consulta. Las ventanas duran 30 ms y sus centros están
   en 15 + 10t ms desde el recorte, no desde el audio original.
3. Pulsar una fila del mapa. Abajo, la curva naranja corresponde a los pesos
   de esa consulta y la azul a la media de todas las consultas. Cambiar bloque
   o cabeza conserva la consulta. La escala de color es local al mapa.
4. Para comparar con aciertos, quitar el filtro de predicción y elegir
   **Aciertos**. Un filtro vacío no indica un fallo. No hay reproducción
   ni exportación individual. Cerrar el visor al terminar y no compartir
   capturas de esta vista. Con los tres insumos y `--report` se recalculan
   solo los agregados sin abrir Qt. No sobrescribir el informe histórico.

## Cómo se calculó

Se repiten la selección de desarrollo de T.6, el corte de energía, la
normalización por canal ajustada solo en entrenamiento y los 400 pasos
de Adam con las semillas 17, 29 y 47. Se usan 1489 ejemplos de entrenamiento
y 300 referencias de validación con hablantes disjuntos. Las 287 palabras
aceptadas se procesan sin relleno individualmente. Las 13 rechazadas
cuentan como errores de reconocimiento pero no tienen matriz de atención.

El visor lee los pesos que T.4 conserva para retropropagación, sin cambiar
el encoder. Para cada matriz A de T por T, la fila i reparte una unidad
entre las claves j. Se calcula:

- Concentración: promedio de 1 menos la entropía de la fila dividida por
  ln(T), con 0 ln(0) = 0. Uniforme da 0, una sola clave da 1. T=1 es
  indefinido y no ocurre en los cortes aceptados.
- Distancia: media sobre consultas de la suma de A[i,j] por 10 |i-j| ms.
- Masa recibida: media de A sobre las filas, sumada en cada tercio de
  los centros relativos (j+0.5)/T. Es una distribución, no energía de voz.

El JSON conserva medias por grupo, bloque y cabeza. Se promedia por
grabación, no por trama. No se corresponden las cabezas entre semillas.
Las seis matrices de confusión coincidieron con T.6. Las 1722 decisiones
individuales coincidieron con las de lote; la diferencia máxima de logits
con y sin lectura de pesos fue cero.

## Resultados de desarrollo

Media simple de las ocho cabezas (cuatro por bloque) y tres semillas por
representación, sin contar las repeticiones como participantes adicionales.

| Entrada | Grupo | Concentración | Distancia | Inicio | Centro | Final |
|---|---|---:|---:|---:|---:|---:|
| Log-Mel | Acierto | 0.242 | 210.5 ms | 37.92% | 36.40% | 25.68% |
| Log-Mel | Error | 0.246 | 240.2 ms | 38.61% | 35.82% | 25.58% |
| MFCC | Acierto | 0.262 | 209.2 ms | 39.11% | 35.48% | 25.41% |
| MFCC | Error | 0.267 | 232.7 ms | 39.62% | 35.53% | 24.85% |

En las seis ejecuciones la distancia media fue mayor en errores. No se
controló por duración ni por composición de palabras. La confusión más
frecuente sin contar rechazos fue «seis» hacia «tres»: 10 decisiones
log-Mel y 18 MFCC al sumar las tres semillas, no necesariamente clips
distintos. Los pesos no miden la contribución causal al logit: valores,
proyecciones, residuales y capas posteriores también intervienen.
No se ajustaron modelos ni se evaluaron reservas.
