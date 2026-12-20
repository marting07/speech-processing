# 4.9: protocolo previo de LPC robusto al ruido

1. Sólo desarrollo sintético de 4.8.13: 24 fuentes de /i/, 20 réplicas,
   la misma secuencia aditiva en las entradas −12 y 0 dB, calibrada a
   10 dB en la rama 0. Por nivel, 2.880 observaciones (tramas 8 a 13).
   Misma señal completa para todos, sin eliminar huecos ni escoger semillas.
   Verificar manifiestos y reproducir las decisiones de ambos controles por
   trama. Dos ejecuciones con distinto número de procesos en carpetas nuevas.
2. Sólo entra la mezcla al estimador, sin nivel, referencias, ruido real,
   señal limpia ni límites. Análisis offline a 8 kHz, Hamming 30 ms cada
   10 ms, preénfasis 0,97. En B, C y LPC-D estimar potencia de ruido por
   frecuencia sobre todas las ventanas: FFT propia con ceros hasta 512,
   percentil 20 (índice inferior) dividido por −ln(0,8), simetría conjugada.
   Es una hipótesis de fondo estacionario, no una medición del ruido real.
3. Calcular órdenes 6, 8, 10 y 12 sin bibliotecas de LPC. Control Burg
   original. Cuatro bancos nuevos, sin ajuste después de medir:
   - LPC-A: Burg con peso por par de errores min(1, 1,5·mediana(R)/R),
     R = raíz de la suma de cuadrados de errores directo e inverso,
     escala renovada en cada etapa con piso numérico.
   - LPC-B: autocorrelación lineal menos 0,8 veces la estimada del ruido,
     Levinson propio. Reducir a la mitad la corrección de la trama hasta
     8 veces y después usar 0 si no son válidos los 12 órdenes. Exigir
     energía positiva, error residual >10⁻¹⁰ de la energía original y
     |reflexión| <0,999999, carga diagonal 10⁻⁸ de la energía original.
   - LPC-C: sustracción de potencia, piso 5 % de la observada, mantener
     fase y reconstruir por IFFT propia; Burg sobre las 240 muestras.
   - LPC-D: Burg con carga del denominador proporcional a su energía,
     factor 0,10·(orden/12)·min(1, potencia estimada de ruido/observada).
4. Aplicar a cada banco los selectores congelados 4.5 y D de 4.8, sin
   confundir D con LPC-D. Conservar máscara periódica, soporte y contraste
   de la mezcla, MDL de cada modelo sobre la ventana original, restricciones,
   programación dinámica y suavizado. No sustituir los métodos originales.
5. Principales: aciertos finales de F3 y conjuntos (F1, F2 y F3), ±100 Hz
   inclusivos. Por selector y nivel, ganancias y pérdidas pareadas frente a
   su propio control. Secundarios: cobertura, disponibilidad F3, viabilidad
   conjunta, selección local incorrecta, DP, F1 y F2 finales, pérdidas y
   recuperaciones. Desglosar por posición, configuración y réplica. Una
   variante sólo se considera candidata general si mejora ambos resultados
   principales en los dos niveles y selectores, sin reducir detección.
   Diagnóstico de desarrollo, no prueba de generalización ni autorización
   para cambiar la aplicación. Las ventanas y réplicas no son independientes.
