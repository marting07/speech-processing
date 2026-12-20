# 4.4.3: protocolo de geometría temporal de E

Análisis descriptivo en los mismos dos paneles de desarrollo, motivado por
los tres casos de [4.4.2](vowels_disjoint_442.md). No entrenar, ajustar
umbrales ni sustituir el selector. Verificar el cierre de E, las lecturas,
los centros de los seis métodos y los recuentos de 4.4.1.

1. Medir exclusivamente la serie de puntuaciones E admisibles, sin palabra,
   lector ni intervalo. Separar tramos contiguos de paso 10 ms. No interpolar,
   suavizar ni imponer umbral de prominencia. Usar el primer máximo global.
2. Agrupar mesetas exactas y representarlas por el primer centro. Un pico
   supera a los vecinos existentes a ambos lados de la meseta. Contar los
   picos de borde y distinguirlos de los internos. Un tramo plano, incluso
   unitario, tiene un solo máximo de borde.
3. Calcular pendientes entre vecinos como 10 log10(S siguiente/S actual)
   en dB por paso. Describir la entrada y salida inmediatas del centro
   ganador. Una pendiente no observable no equivale a cero.
4. En el tramo ganador, distinguir: sin historia contigua; subida sin
   descensos desde su inicio; o máximo previo y valle. Usar el pico
   inmediatamente anterior. Medir separación en ms, margen ganador/pico
   y profundidad pico/mínimo intermedio en dB. Medir también los valles
   de todas las parejas consecutivas de picos de cada tramo, respecto al
   pico menor. No inferir valles entre tramos.
5. Solo después cruzar con el consenso [inicio, fin). Separar paneles,
   aciertos y fallos de centro con ventana; desglosar los tardíos, tempranos
   y sin solapamiento. Excluir ausencias de referencia y omisiones de estas
   comparaciones, pero contarlas. Informar medianas con sus denominadores.
   Repetir por lector como sensibilidad, sin sumar lectores como nuevos clips.
6. Como control descriptivo, contar en cuántos fallos el pico previo está
   dentro de la vocal y en cuántos aciertos está fuera. No usar ese dato
   para elegir candidatos. No deducir eficacia en hablantes nuevos.
