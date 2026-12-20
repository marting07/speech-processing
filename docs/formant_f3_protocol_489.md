# 4.8.9: protocolo previo de competencia de polos de F3

Sólo desarrollo sintético, sin ajustes ni alternativas nuevas en inferencia.
Verificar la cadena hasta 4.8.8 antes y después. Repetir en salidas nuevas.
Reproducir las cuatro tablas de 4.8.8 sobre las 48 señales de /i/ a 10 dB.
Las ondas limpias pareadas, sus componentes y referencias sólo se consultan
en el diagnóstico. Mantener los cortes compartidos originales de 4.5 y D.

1. Partir de las 83 tramas viables por ruta. C es la mejor terna correcta
   e I la mejor incorrecta de cada método, a ±100 Hz inclusive para los
   tres roles. Casos: I elegida localmente y su F3 fuera de margen (52 en
   4.5, 51 en D). Controles: C elegida y F3 de I fuera. Excluir I con
   F3 dentro, incluyendo fallos sólo de F2. No condicionar a menor ancho.
   Subgrupos: sólo F3, F2+F3 con índice de F3 de I idéntico al F2 de C
   (11 y 9 casos conocidos), restantes dobles. Registrar por separado la
   proximidad al centro F2, el ancho y el resultado DP/final.
2. Descomponer C menos I para F3 y para el resto de la terna. Positivo
   indica menor coste en I. Verificar las sumas a 1e−8 y distinguir si
   F3 gana solo o depende de otros roles. Manteniendo F1 y F2 de I,
   comprobar si existe reemplazo admisible con F3 a ±100 Hz y su coste
   mínimo, sin introducir esa sustitución en DP. No exige acierto de F2.
3. Misma ventana Hamming 30 ms, paso 10 ms, 8 kHz, preénfasis 0,97.
   Medir en ambas frecuencias ancho, contraste ±100/±500 Hz de mezcla,
   señal limpia y ruido, soporte espectral y potencia limpia y de ruido
   en ±180 Hz; separar espectros complejos antes de cuadrar. Registrar
   SNR local y solapamiento de bandas. Recalcular votos de otros órdenes
   (suma global en 4.5, media elegible en D) y verificar coste congelado.
4. Continuidad observable: presencia en tramas inmediatamente adyacentes
   de la transición de al menos un polo admitido y elegible como F3 a
   ±100 Hz de la frecuencia central del candidato, del mismo orden y
   de cualquier orden por separado. Contar vecinos sin terna como fallos,
   no salir de la transición. No equivale a identidad de un polo ni a
   seguir una referencia móvil. Informar diferencias pareadas, conteos
   y sensibilidad a igual peso por configuración; ventanas solapadas,
   no generalización ni causalidad. Contrastar además los pares idénticos
   entre rutas para distinguir cambio de puntuación de cambio de polos.
