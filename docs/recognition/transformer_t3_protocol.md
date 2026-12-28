# T.3 | Protocolo previo: posición y varias cabezas

Base 335e24d. Solo recorrido hacia delante en float64. No entrenar ni
consultar corpus. T.2 y el laboratorio permanecen congelados.

1. Señales, extracción, normalización por trama, PCG64 y orden de T.1.
   Semillas 17, 29 y 47; log-Mel y MFCC. Para cada representación,
   proyectar F a D=16 dimensiones (matriz normal / sqrt(F)); después
   generar Wq, Wk, Wv y Wo en ese orden (D×D, normal / sqrt(D)).
   Compartir esos parámetros entre H=1,2,4 cabezas, posiciones sí/no y
   modos global/causal. 72 lotes de cinco secuencias, no independientes.
2. Las posiciones de tramas válidas empiezan en cero y omiten el relleno.
   Para par i, ángulo p / 10000^(2i/D): seno en 2i y coseno en 2i+1
   si existe. Sumar la tabla una sola vez a la entrada proyectada sin
   factor adicional. Las filas inválidas quedan en cero.
3. Dividir las columnas de cada proyección en H grupos contiguos de
   ancho d=D/H entero positivo. Atención de T.2 con divisor sqrt(d)
   por cabeza; concatenar en orden y multiplicar por Wo sin sesgos.
   Devolver salida B×T×D y pesos B×H×T×T. Las máscaras son las de T.1.
4. Referencia escalar sin relleno: math.sin/cos, productos y softmax de
   referencia T.2 independientes por grupo y combinación por sumas precisas.
   Errores absolutos máximos de pesos y salidas <= 1e-10; masa de cada
   consulta válida a 1 con error <= 1e-12. Relleno y futuro prohibido
   exactamente nulos. No excluir lotes ni ajustar tolerancias.
5. Controles: una cabeza con Wo identidad reproduce T.2. Verificar
   posiciones conocidas y norma, paridad con huecos, cambio de orden de
   cabezas compensado en Wo, prefijos causales y no mutación. En global
   sin posición, invertir las tramas válidas y deshacer la inversión en la
   salida reproduce el original (1e-10). Con posiciones, exigir diferencia
   en un ejemplo fijo no simétrico; no exigirla en silencios o empates.
   Rechazar índices de cabeza inválidos, formas incompatibles, datos
   no finitos, secuencias vacías y desbordamientos. Sin gradientes
   ni inferencia de precisión o de causalidad acústica.
