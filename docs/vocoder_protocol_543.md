# 5.4.3 | Protocolo previo de sonoridad en ataques

Hipótesis: exigir evidencia más local al comienzo de las rachas periódicas
puede reducir anticipaciones sin perder el inicio de las vocales.
Referencia fija: 5.4 en la rama de laboratorio hasta f2c87fc. Sólo
desarrollo, sin entrenamiento, ajustes posteriores, limitador de 5.4.2
ni cambios en la aplicación.

## Diseño fijado

- Usar el paquete original de 5.4, 8 kHz, salto de 80 muestras. Revisar
  sólo el primer bloque de **cada** racha con F0 positiva, incluido el
  inicial. Decisiones simultáneas, no encadenar vetos. Un veto pone Hz a
  cero (sordo); no cambiar las otras frecuencias, el silencio, RMS, LPC,
  longitud ni decodificador. Las tres alternativas reciben sólo muestras;
  ni tipo de ataque, ni SNR, ni frontera o tono de diseño.
- A, asimétrica: repetir el seguimiento robusto de 40 ms desplazado
  10 ms al pasado (25 ms antes del bloque, 10 propios y 5 después).
  Aceptar si el seguimiento da F0 finita. No sustituir la F0 original.
- B, corta: ventana centrada de 20 ms (5 + 10 + 5). Aceptar si la
  autocorrelación normalizada al periodo candidato es >= 0,30.
- C, adaptativa: comparar los 10 ms actuales con una copia adelantada
  un periodo candidato. Umbral 0,15 + 0,45 max(0, 1 − RMS actual /
  RMS siguiente), sin penalización si el siguiente es nulo. Aceptar si
  la correlación alcanza ese umbral. Si la energía crece bruscamente,
  exigir evidencia local más fuerte. Es procesamiento por lotes.
- En B y C usar el máximo de correlación centrada, normalizada por
  ambas normas, entre retardos de ±1 muestra respecto al periodo
  redondeado. Sin varianza, correlación cero. Rellenar bordes con ceros.

## Paneles y criterios

Reproducir las 720 señales de 4.7, con orden y semillas originales y tres
niveles emparejados. Opcional: 100 grabaciones autorizadas de desarrollo
del panel sellado 4.6.2. Sin reservas, anotaciones ni identificadores.
Verificar huellas antes y después, reproducir 18 filas sintéticas de 5.4
y las seis reales cuando corresponda (conteos exactos, tolerancia absoluta
1e-10 en niveles), y los conteos iniciales de 5.4.1 por posición y ataque.
Exigir decodificación determinista, longitud y valores finitos y no alterar
ningún campo salvo Hz en los inicios permitidos. Repetir en un destino nuevo.

- Sintéticos: contar anticipaciones en los ocho bloques previos a 80 ms,
  omisiones en los primeros dos bloques vocálicos por separado, clips que
  retrasan la primera detección desde 80 ms, demora en bloques de 10 ms
  (si no hay detección, censurar al final y contarlo aparte), cobertura
  y aciertos de F0 codificada a ±5 % sobre los 24 bloques vocálicos.
  Desglosar por nivel y fricación/explosión. Contar vetos correctos e
  indebidos según región, incluidos los posteriores al segundo bloque.
- Salida: YIN y objetivos de 5.4, ventanas 40/10 ms, con pérdidas y
  ganancias pareadas, picos > 1 nuevos/resueltos y error medio absoluto
  de nivel de bloques activos por clip. En desarrollo real sólo medir
  cambios de decisiones y concordancia con YIN de entrada; no imputar
  aciertos fonéticos ni fronteras a partir de etiquetas de palabra.
- Para pasar el criterio de inicio: reducir anticipaciones en cada nivel
  y tipo de ataque sin nuevas omisiones en el primer o segundo bloque ni
  retrasos de primera detección en ningún clip sintético. Salvaguardas
  adicionales para recomendar integración: no reducir los aciertos netos
  de F0 de salida por panel, no crear clips con excesos ni aumentar la
  mediana del error RMS por panel más de 0,1 dB. Publicar también resultados
  negativos. No promover automáticamente ni interpretar las ventanas
  solapadas como observaciones independientes o evaluación perceptual.
