# 5.4.1 | Protocolo previo de auditoría

Sólo diagnóstico. Congelar 5.4 en 405d9b5 y verificar su cadena de controles
antes y después. Reproducir todas las columnas de los agregados de 5.4
(18 filas sintéticas, 6 adicionales con desarrollo; enteros exactos,
errores en dB con tolerancia absoluta de 1e-10). Sin ajustar umbrales,
sustituir el decodificador, entrenar ni abrir reservas. Repetir la corrida
completa en un destino nuevo y comparar los CSV.

**Paneles.** Las 720 entradas de 4.7 en orden original, con tres niveles
emparejados por señal seca, y opcionalmente las 100 grabaciones autorizadas
de desarrollo selladas de 4.6.2. Agregados por condición y conjunto
sintético. Ningún identificador, audio o paquete en los resultados.

1. **Picos.** Medir |y| > 1 antes de la atenuación de escucha. Contar
   señales, muestras y rachas contiguas por señal, sin confundir los ocho
   clips previstos con ocho muestras. En cada máximo (primer índice en
   empate) distinguir entrada ya fuera de escala, tipo de bloque y distancia
   <= 10 ms a cambio de periodicidad. Reproducir exactamente la ganancia
   interpolada. Como contraste algebraico sobre la misma salida cruda,
   multiplicar por la ganancia del propio bloque sin interpolar: contar
   casos que desaparecen, persisten o aparecen, también en clips no afectados.
   Descomponer en la muestra máxima el nivel de bloque, la cresta local y
   el efecto de la interpolación. No proponer esta señal escalonada para escucha.
2. **Ataque.** Sólo sintéticos, 8 bloques previos a 80 ms, estratificados
   por fricación/explosión y posición. Medir activaciones, clips afectados,
   rachas y posibles omisiones en los dos primeros bloques vocálicos.
   Los centros de los dos últimos bloques de ataque tienen ventanas de
   40 ms que incluyen 5 y 15 ms del tramo vocálico. Repetir el seguimiento
   sin la vocal seca a partir de 80 ms, conservando el ruido emparejado,
   la ventana y la máscara de actividad originales. Contar supresiones y
   nuevas activaciones. Exigir invariancia en los seis primeros bloques.
   Esto prueba sensibilidad al contexto, no una etiqueta humana ni que
   todas las decisiones anticipadas procedan de una única causa.
3. **Continuidad.** Separar las nueve parejas dirigidas de bloques
   consecutivos (V periódico, U sordo, S silencio), incluidas las parejas
   estables. Comparar el cambio de RMS en dB entre bloques de salida con
   el cambio de entrada: mediana y percentil 95 del error absoluto, antes
   y después del control, sólo con ambos bloques activos. Para todas las
   parejas medir percentil 95 del salto absoluto entre muestras contiguas
   en la frontera de entrada y salida. Contar bloques silenciosos con
   salida no nula. No interpretar saltos de forma de onda como clics audibles.

Son resultados descriptivos, sin elegir parámetros ni considerar muestras,
ventanas, repeticiones o fronteras del mismo clip como ensayos independientes.
