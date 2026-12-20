# 4.6.2: protocolo previo de evaluación ampliada

- Verificar la cadena de manifiestos hasta 4.6.1. Sólo MSWC español de
  desarrollo, sin tocar reservas. Reconstruir y verificar la firma de los
  150 clips de 4.3 y 60 de 4.3.7. Excluir sus IDs, rutas y PCM. No afirmar
  independencia respecto a proyectos distintos ni identidad real.
- Diez IDs distintos por palabra en orden: ciudad (/a/ final), canción (/a/
  inicial), tres, cero (/e/), vida, cinco (/i/), dos, ocho (/o/), uno,
  número (/u/). Primera vocal salvo ciudad. Exigir VALID=True, ID no
  desconocido y enlace único NFC de es_dev.csv. Orden SHA-256 de
  «formants-462:» + enlace; no repetir ID entre palabras. Barajar con
  «blind-462:». Rechazar duplicados PCM, duración distinta de 1 s o rutas
  inválidas. No seleccionar por calidad, predicción, duración del núcleo o
  facilidad de lectura. No sustituir clips tras inspección.
- Sellar panel, guía y láminas anónimas. Dos lecturas visuales separadas,
  sin predicciones. Aplicar la regla 4.3.1 sin adjudicación: intersección
  ≥50 ms e IoU ≥0,5; punto medio de las frecuencias sólo si ambas existen
  y difieren ≤100/150/200 Hz en F1/F2/F3. Sellar antes de estimar.
- Inferencia sobre el clip completo, sólo audio, sin marcas ni palabra.
  Comparar salidas suavizadas 4.5, A, E y F sin reajuste. Mismas tramas
  de 30/10 ms. Exigir misma máscara de detecciones. Reportar cobertura y
  saltos >350 Hz en cualquier formante entre pares válidos consecutivos.
- Referencias primarias de consenso; sensibilidad por lector por separado.
  Mediana de ternas totalmente dentro del núcleo, mínimo tres válidas y
  mayoría estricta. MAE, mediana de error absoluto y aciertos a ±100 Hz
  por formante, por vocal y agrupados. Métrica primaria conjunta: ambas
  medianas F2 y F3 a ±100 Hz entre todas las referencias dobles, contando
  abstención del estimador como fallo. No contar ausencias de referencia
  como errores. Informar cambios pareados frente a 4.5, y macro de las
  cinco vocales sólo cuando todas tengan denominador. No agregar lectores.
- No elegir una nueva versión con estos datos: contraste exploratorio,
  no prueba independiente. Publicar sólo agregados, repetir en carpeta nueva.
