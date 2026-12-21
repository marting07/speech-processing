# 8.7 | Protocolo previo: autómatas de dígitos

Hipótesis: restringir formatos reduce inserciones, pero puede forzar errores
si el formato no corresponde al mensaje. No es una estimación independiente:
el diseño de los montajes de desarrollo ya es conocido.

1. Repetir la selección verificada de desarrollo CV7 de 8.3, sin prueba.
   Rehacer con train los modelos, la normalización, el codebook y el perfil
   de duración de C. Conservar el silencio digital. Medir los HMM discreto
   y gaussiano, tanto el control de 8.1 como C de 8.5. Exigir paridad de
   las 36 filas digitales de 8.6.1, incluidos fondo y bordes, de las dos
   filas de selección de 8.6 y de los controles anteriores de 8.5 y 8.3.
2. Fijar los autómatas antes de medir: libre; amplio (1 a 6 dígitos);
   corto (2 a 4); pares (2 o 4, contraste negativo, no candidato). Todos
   permiten repetición y salida vacía por silencio puro. El silencio no
   consume dígito. Usar los mismos formatos en todos los paneles y señales,
   sin suministrar referencias, longitud, hablante, pausas ni límites al
   buscador. La regla corto conoce el rango del diseño, no el largo por toma.
3. Búsqueda exacta sobre el producto de autómata y HMM. Restringir caminos
   sin renormalizar las probabilidades, sin cambiar arcos acústicos, tasas
   de salida ni costes de C. No podar ni truncar después de decodificar.
   Verificar el bucle libre contra las rutas originales y los formatos
   frente a enumeración exhaustiva en problemas pequeños.
4. Mismas observaciones por señal. Paneles separados: 65 secuencias de una
   voz y 150 pares repetidos entre voces; pausas añadidas 0, 80 y 240 ms.
   Ceros puros de 80 y 240 ms y los bloques de validación de 8.6. Medir
   WER, CER, S/D/I, exactitud y cambios pareados contra libre, tiempos,
   ocupación de pausa, bordes y falsas alarmas. Informar cobertura de
   referencia, exactitud de longitud y cambios de salida. No excluir
   referencias fuera de gramática, silencios ni fallos de camino.
5. Contraste principal: C, una voz sin pausa añadida. Candidato por familia
   solo si cubre todas las referencias, reduce WER e inserciones en el
   contraste principal, y por condición de voz no aumenta WER, no pierde
   exactas netas y no sube omisiones en más de un punto porcentual absoluto.
   Sin fallos de camino ni palabras en cero puro, sin más bloques de fondo
   con alarma. Informar también los controles sin costes; no reemplazar C.
   Congelar los formatos evaluados, sin retocar parámetros ni priorizar
   después de ver las cifras. No trasladar límites a otra tarea sin confirmar
   su formato. No afirmar generalización a voz continua natural.
6. Verificar huellas antes y después; repetir en destinos nuevos. Publicar
   solo agregados sin audio, identificadores, modelos ni predicciones por toma.
