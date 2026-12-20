# 4.4: protocolo de localización adaptativa en desarrollo

Reglas fijadas antes de ejecutar la comparación, sin búsqueda de parámetros.
Reutilizar sin cambios B, B2 y B3, sus ventanas admisibles de 70 ms y la
rejilla de 10 ms a 8 kHz. Nada de etiquetas, lector, palabra, vocal,
identidad, intervalo anotado ni salidas LPC como entrada. Se analiza el
clip completo, no es un detector en tiempo real. Sin candidatos, abstención
común. En empate escoger el centro más temprano.

## Reglas experimentales

Para cada centro c, sea A(c)=media(E·p) sin prioridad, P(c)=2^(-d/100)
con d en ms desde el primer centro admisible, y S_m la puntuación del
método m con prioridad. Se mantienen las [funciones de 4.3.6](uno_protocol_436.md).

- T, prioridad adaptativa: w=A(primero)/máximo A. Puntuar con
  media(E^0,25·p) · P(c)^w. Si el primer candidato ya maximiza A, equivale
  a B2. Si un candidato posterior es más fuerte, disminuir el peso temporal.
- E, compresión adaptativa: q es la media sobre candidatos de
  media(p)·(1−D), donde D es la variación total media entre las cuatro
  parejas de espectros consecutivos de 4.3.3. Exponente α=1−0,75q,
  común a todo el clip. Puntuar con media(E^α·p) · P(c). Mayor periodicidad
  y estabilidad dan más compresión; α queda entre 0,25 y 1.
- C, consenso de márgenes: proponer solo los centros ganadores de B, B2 y B3.
  Maximizar la media de 10 log10(S_m(c)/máximo S_m) entre los tres métodos.
  Cada método aporta una vez incluso si coincide el ganador. No sumar escalas
  brutas. B2 y B3 están correlacionados, no son votos independientes.

## Medición

Mantener separados los 30 «uno» de 4.3.6 y los 60 casos de cinco vocales
de 4.3.8. Comprobar los centros previos y sus cierres. En cada lote,
consenso ampliado primario y lecturas individuales secundarias. Acierto
si el centro cae en [inicio, fin); omisión con referencia cuenta como fallo.
Sin referencia no se puntúa. Comparar ganancias y pérdidas respecto a B,
errores tempranos y tardíos, mediana del error absoluto del centro e IoU en
ventanas detectadas. En el panel, informar por vocal, micro y macro.

Objetivo conjunto: conservar todos los aciertos de B en ambos consensos,
conservar las recuperaciones de /u/ comunes a B2 y B3 respecto a B
(cuatro y dos, respectivamente) y corregir las cuatro pérdidas comunes de
«tres» y «vida». Examinar también los cambios fuera de esos grupos. No
promover un método ni retocar las reglas en función de estas dos muestras.
Los dos paneles motivaron las hipótesis: no se prueba generalización.
