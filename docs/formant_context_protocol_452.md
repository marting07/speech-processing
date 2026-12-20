# 4.5.2: protocolo de contexto temporal

Diagnóstico, no ajuste. Verificar los manifiestos 4.5 y 4.5.1 y reproducir
los agregados previos. Sólo panel de desarrollo de 4.3.1 y sus lecturas
congeladas. Reutilizar la rejilla del clip, candidatos, orden de desempate,
DP y medianas de 4.5. No usar Kalman, recalcular LPC al recortar, entrenar
ni modificar modelos. Las frecuencias anotadas sólo se usan para evaluar;
los límites anotados definen el recorte diagnóstico.

- Separar pérdidas de local a DP y aciertos comunes por F2, F3 y por
  intersección de ambas etiquetas en el mismo núcleo. Mantener aparte
  abstenciones y demás decisiones. Exigir núcleo continuo, con al menos
  tres ternas válidas. No saltar huecos al extenderlo.
- Para L y R tramas conectadas a izquierda y derecha, empezar en (0,0).
  Barridos (i,0), (0,i), (min(i,L),min(i,R)), (i,R), (L,i) hasta agotar
  los lados que crecen. i cuenta saltos de 10 ms entre centros, no audio
  disjunto. Comprobar que (L,R) coincide en polos con el clip completo.
- En el núcleo medir índices de polos, tramas a ±100 Hz y acierto de la
  mediana con la misma tolerancia. En el análisis conjunto exigir ambas
  frecuencias. Comparar cada barrido con su propio paso cero. Contar primer
  cambio de polo, primera pérdida desde acierto inicial, recuperación y
  comienzo del último tramo de fallo que llega al final. Separar fallos
  iniciales y no asumir monotonía. No repetir un extremo como observación
  adicional en las curvas; informar soporte por paso y finales por núcleo.
- En la primera pérdida conjunta de cada barrido, fijar la terna completa
  del núcleo al recorrido del paso anterior y reoptimizar el exterior.
  Descomponer coste restringido menos libre en local interior, continuidad
  interna, cruces izquierdo y derecho y resto exterior. Comprobar margen
  no negativo con tolerancia 1e-8. No interpretar como margen entre clases
  ni contar recorridos solapados como independientes.
- Contrastar con controles, pruebas sintéticas, repetición y comprobación
  de integridad. Publicar sólo agregados sin audio ni identificadores.
