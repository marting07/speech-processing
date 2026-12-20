# 4.3.7: protocolo de transferencia de B2 y B3

Solo desarrollo español de MSWC. Control B; B2 y B3 son las dos hipótesis
fijadas antes de seleccionar. No cambiar parámetros, añadir métodos, entrenar
ni actualizar la aplicación. Verificar el [manifiesto](vowels_437.sha256).
Usar las [fórmulas de 4.3.6](uno_protocol_436.md), incluida la primera mitad
activa en todos los clips. Se vuelve a calcular toda la rejilla admisible,
sin usar ninguna marca o identidad al puntuar.

1. Excluir los 150 IDs y grabaciones del piloto 4.3 (incluye 4.3.1–4.3.6).
   Seleccionar 12 IDs distintos por vocal, sin reutilización entre palabras:
   canción /a/, tres /e/, vida /i/, dos /o/, uno /u/, en ese orden. Usar
   siempre la primera vocal; ciudad no sirve aquí porque su /a/ es final.
   Filtrar VALID=True, ID no desconocido y LINK único en es_dev.csv.
   Ordenar por SHA-256 de «vowels-437:» seguido del enlace NFC. Barajar
   la presentación ordenando por SHA-256 con prefijo «blind-437:».
   Verificar muestras decodificadas contra el piloto y dentro del lote.
   Abortar por duplicación, ruta inválida, duración inesperada o insuficiencia.
   No reemplazar ausencias, recortes o fallos de detección.
2. Sellar selección, centros, protocolo y láminas antes de la lectura. La
   métrica sin etiquetas es cobertura y desplazamiento contra B, no precisión.
   Para precisión, dos lectores separados reciben solo las láminas, guía
   y plantilla. Cerrar las dos hojas antes de puntuar; no adjudicar después.
3. Referencia: intersección de dos núcleos marcados con IoU ≥ 0,5 sin mínimo
   de duración. Centro en [inicio, fin); omisiones sobre referencias cuentan
   como fallo. Sin consenso no se infiere un objetivo. Informar por vocal,
   micro y macro (solo si hay referencias en las cinco), y por lector sin
   sumar los grupos. Separar ganancias y pérdidas frente a B, anticipaciones,
   retrasos y omisiones. Medianas de IoU y error absoluto frente al punto
   medio solo en pares de detecciones. Contrastar también B2 con B3.
4. Mantener el objetivo previo: recuperar al menos un caso sin perder
   ningún acierto de B en el consenso; examinar por separado /u/ y el resto.
   No elegir ganador por total, ni convertir un desplazamiento en un acierto.

Un vocablo por vocal confunde palabra, posición, contexto y vocal. Son IDs
distintos respecto al piloto de localización, no garantía de identidad real
o de novedad frente a otros trabajos. No usar como reserva de prueba.
