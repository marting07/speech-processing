# 8.2 | Protocolo previo de evaluación de secuencias

Base af8c833. Congelar 8.1 y todos los controles anteriores. Solo observaciones
sintéticas en memoria y agregados públicos. No entrenar ni ajustar parámetros.

1. Implementar Levenshtein con coste unitario de sustitución, omisión e
   inserción. Entre caminos de distancia mínima, maximizar coincidencias;
   después preferir diagonal, omisión e inserción al retroceder. No usar
   tiempos para decidir empates. Verificar sobre todos los pares binarios
   de longitud 0 a 4 mediante enumeración de alineamientos independiente.
2. Etiquetas de palabra en NFC, sensibles a mayúsculas, acentos y puntuación.
   Calcular CER con puntos de código de las palabras concatenadas sin espacios.
   Alinear por grabación antes de sumar. WER y CER de referencias con habla:
   suma de ediciones / suma de unidades de referencia, sin recorte. Exactitud
   de frase por igualdad de las palabras. Ausencia de ruta: hipótesis vacía,
   contar por separado; no equivale a una detección correcta de silencio.
3. Tramos [inicio, fin) en la misma rejilla de tramas. Solo para palabras
   alineadas idénticas, medir error absoluto medio de inicio y fin, y ambas
   fronteras exactas. Publicar cobertura. Contar tramas de silencio de
   referencia cubiertas por palabras, incluso en pausas internas. Separar
   referencias totalmente silenciosas: secuencias con falsas alarmas,
   palabras espurias y tramas ocupadas. Denominadores nulos sin tasa.
4. Para cada tipo de emisión de 8.1 (discreta y gaussiana), reproducir las
   169 secuencias separables y exigir recuperación y tiempos exactos.
   Panel de estrés independiente: mismos 168 patrones con habla y silencios
   puros de 1 a 16 tramas. Cuatro réplicas por patrón con semillas 8201 a
   8204, generador PCG64 reiniciado por modalidad y réplica. Mantener los
   estados y duraciones de 8.1; generar cada observación desde sus emisiones
   solapadas de 8.1. No interpretar esto como ruido acústico ni comparar
   modalidades como si compartieran observaciones.
5. Viterbi 8.1 recibe solo modelos y observaciones. Control diagnóstico:
   con cortes y silencios de referencia, clasificar cada región de palabra
   por el Forward aislado de mayor puntuación, sin conocer su etiqueta.
   No atribuir la diferencia exclusivamente a los cortes: el criterio de
   puntuación también cambia. No evaluar falsos positivos ni calidad de
   límites del control que ya los conoce.
6. Exigir consistencia de denominadores, paridad exhaustiva, pruebas con
   errores conocidos y dos ejecuciones con agregados idénticos en destinos
   nuevos. No fijar metas de precisión en las emisiones solapadas.
