# 4.8.13: comparación pareada del nivel de entrada

1. Sólo desarrollo sintético de /i/. Conservar las 24 fuentes de entrada
   0 dB de 4.8.10 y sus 20 semillas por fuente. En la rama −12 aplicar
   a la misma señal limpia el factor 10^(−12·(1−t/640)/20), para t = 0
   a 639 muestras desde el inicio vocálico. Mantener consonante, ganancia,
   fundidos, excitación, resonancias y zona estacionaria. No usar las
   mezclas antiguas de −12: diferían también en ruido y ganancia.
2. Sumar a ambas fuentes el mismo vector de ruido de 4.8.10, calibrado
   una sola vez a 10 dB sobre la vocal de 0 dB. No recortar ni renormalizar.
   Verificar igualdad exacta de las mezclas fuera de la transición, identidad
   del control de 0 dB y de los residuos aditivos salvo redondeo. Registrar
   SNR global efectiva, no suponer 10 dB en −12.
3. Analizar las seis tramas 8 a 13 por pareja (2.880 comparaciones).
   Medir SNR local de la ventana Hamming de 30 ms centrada en amplitud,
   antes y después de preénfasis 0,97, y en ±180 Hz de F3 tras preénfasis.
   Separar señal y ruido antes de calcular potencia. No alimentar las
   referencias ni los componentes limpios a la inferencia.
4. Medir las barreras de 4.8.11, incluidas ausencias de raíz estable con
   terna y huecos separados. Evaluar disponibilidad de F3 y viabilidad
   conjunta, aciertos locales, de DP y finales de 4.5 y D a ±100 Hz, y
   recuperaciones y pérdidas locales a finales. Denominador completo;
   huecos sin acierto. Reportar ganancias y pérdidas al pasar de −12 a 0,
   por posición y por configuración, sin elegir réplicas por resultado.
5. Reutilizar el emparejamiento de 4.8.12 por orden con el ancla limpia
   propia de cada nivel. Comparar Δf, Δángulo, Δradio y Δancho entre señal
   limpia y mezcla, sólo con parejas recíprocas por Hz en ambos niveles.
   Informar cobertura, casos no comparables, sensibilidad a exigir acuerdo
   también en el plano complejo y mediana de diferencias pareadas (0 menos
   −12). Sin imputar movimiento a correspondencias ambiguas.
6. Comprobar cadena de manifiestos y reproducir en 0 dB la disponibilidad
   y barreras de 4.8.11, decisiones de 4.8.10 y correspondencias de 4.8.12
   en sus cohortes. Dos ejecuciones independientes, directorios nuevos,
   comparar byte a byte. Sin alterar 4.5 ni D, sin extrapolar a voz real.
