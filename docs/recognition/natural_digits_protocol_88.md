# 8.8 | Protocolo previo de dígitos naturales en español

- Unidad: una toma completa, pronunciada de corrido, sin montaje, recorte,
  localización de silencios ni reinicios. WAV PCM16 mono, 8 kHz, 70 ms a
  menos de 16 s. Referencia verificada: dos o más palabras del vocabulario
  cerrado cero a nueve. Un término desconocido invalida el panel; no se
  eliminan tomas, silencios predichos ni fallos de camino para mejorar tasas.
- Antes de decodificar, registrar autorización, procedencia, verificación
  de independencia de CV7, formato único de la tarea y partición privada
  inmutable. Declarar IDs globales de hablante, sesión y fuente de grabación,
  y huellas del PCM. Exigir bloques disjuntos y auditar duplicados. Solo
  desarrollo natural en 8.8. Entrenamiento natural opcional para fases
  posteriores. Reservar prueba natural inédita para el cierre de la fase 8;
  no abrir audio ni recibir texto de esa reserva. No reutilizar reservas.
- Reproducir en memoria los dos bancos de 8.3 y el perfil de duración de
  8.5 solo con sus 480 tomas históricas de entrenamiento. Comprobar C y
  silencio digital congelados; nunca ajustar con datos naturales. Control
  de 8.1 y C libre en ambos HMM. Sin formato previo, solo bucle libre.
  Si la tarea declara 1–6, añadir C amplio en ambos; si declara 2–4,
  añadir además C corto solo en el gaussiano. Nunca elegir según la toma.
  No evaluar pares ni corto discreto. No entregar al buscador metadatos,
  texto, número de dígitos, límites ni pausas.
- Principal: WER de C libre por familia frente al control libre sobre
  idénticas tomas. Secundarios: S/D/I, CER sobre palabras concatenadas,
  exactas, longitud acertada, cambios pareados frente a C libre y fallos.
  Separar por velocidad declarada (lenta/normal/rápida), pausa interna
  anotada (sí/no) y repetición adyacente (sí/no). Informar estratos vacíos,
  hablantes y cobertura de los diez dígitos. Sin marcas temporales no
  estimar errores de frontera. No mezclar con los montajes de 8.3.
- No promover ni reajustar modelos. Repetir con el mismo manifiesto fijado
  y destinos nuevos. Solo agregados privados. Hasta tener cohorte autorizada,
  comprobar paridad y seguridad con sintéticos sin atribuirles precisión
  en habla natural. Ninguna captura o descarga automática.
