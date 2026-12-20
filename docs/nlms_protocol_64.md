# 6.4 | Protocolo previo: NLMS frente a LMS

Base ceb2746. Conservar la implementación, el generador, las pruebas y los
resultados de 6.3. Verificar las huellas antes y después. Sin ajuste
posterior, grabaciones, reconocimiento ni uso de reservas.

1. Reutilizar sin cambios el panel sintético de 6.3. Los 240 diseños de
   4.7 a 8 kHz, semillas de voz 470001+i, referencia 630001+i y control
   independiente 640001+i. Mismo FIR, niveles, escala, memoria inicial
   nula y 2.560 muestras. Cada mezcla se entrega a ambos métodos con
   cada referencia. Comprobar los 240 controles de voz con auxiliar nulo.
2. NLMS causal de 12 coeficientes: predecir antes de actualizar. Paso
   efectivo 0,012/(1e-6 + uᵀu). Con RMS auxiliar uno, el valor nominal a
   energía 12 aproxima el paso 0,001 de LMS. No supone igualdad del paso
   medio ni de la velocidad de adaptación. No ajustar por tipo de ruido,
   SNR, vocal o resultados. No recortar, calentar ni suministrar la voz
   limpia, el FIR o la SNR al filtro.
3. Aplicar el protocolo de 6.3 a ambos métodos. Exigir finitud, longitud,
   identidad con referencia nula, suma de respuestas a voz e interferencia
   y paridad por bloques con error absoluto máximo de 1e-8. Cotejar las
   72 filas de LMS: mismos conteos, condiciones y objetivos; tolerancia
   absoluta de 1e-8 en las métricas. Probar además la recurrencia manual,
   energía cercana a cero, causalidad y particiones irregulares.
4. Objetivos por condición sincronizada de 240 mezclas: mediana de mejora
   de SNR positiva y al menos 75 % de mejoras frente al paso directo.
   Indicador de adaptación: mediana positiva del cambio en reducción de
   ruido de los primeros a los últimos 80 ms. Informar todos los resultados
   de 6.3 para NLMS, incluidos el control independiente y los ocho bloques.
5. Comparación pareada NLMS menos LMS: mediana de la diferencia por señal
   en mejora de SNR, reducción de ruido, cambio temporal y error vocal en
   puntos porcentuales. Contar victorias, empates y pérdidas en SNR.
   Detallar las transiciones entre mejora, empate y regresión respecto a
   la entrada, especialmente las 248 regresiones sincronizadas de LMS a
   20 dB. Separar por ruido, nivel, referencia y vocal, además del total
   por condición. No confundir ganar a LMS con mejorar la señal original.
6. Dos ejecuciones en directorios nuevos, CSV agregados idénticos byte
   a byte. No guardar ondas ni resultados individuales. No declarar
   superioridad perceptiva ni modificar el filtro predeterminado.
