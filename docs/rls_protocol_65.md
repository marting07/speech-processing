# 6.5 | Protocolo previo: RLS frente a LMS y NLMS

Base 566d554. Preservar la cadena de 6.4 y verificar sus huellas antes
y después. No ajustar tras medir. Sin voz real, reservas ni reconocimiento.

1. Panel de 6.3 sin cambios. Los mismos 240 diseños de 320 ms a 8 kHz,
   ruido blanco y coloreado a 0, 10 y 20 dB, referencia sincronizada y
   control independiente, semillas 470001+i, 630001+i y 640001+i. Misma
   mezcla y auxiliar para los tres métodos. No pasar al filtro la voz
   limpia, el ruido verdadero, el canal ni la SNR.
2. RLS causal, 12 coeficientes, memoria y pesos nulos, factor de olvido
   λ=0,9995 y regularización inicial δ=10, P inicial I/δ. Predecir antes
   de actualizar, sin calentamiento ni limitador. Actualización simétrica
   de rango uno. Reiniciar entre señales, conservar el estado entre bloques.
3. Exigir finitud, longitud, 240 identidades con auxiliar cero, respuesta
   aditiva y paridad de salida por bloques de 40 ms con error ≤ 1e-8.
   Exigir denominador positivo en cada actualización. Al final de cada
   bloque comprobar simetría y factorización de Cholesky con pivotes
   positivos de P. Reconstruir por separado las ecuaciones normales
   ponderadas A y b, con la misma regularización decreciente, y exigir
   máximos absolutos de P·A−I, A·w−b y P−Pᵀ ≤ 1e-8. Informar extremos.
4. Reproducir las 72 filas de LMS y las dos tablas de 72 filas de NLMS
   (conteos y claves exactos, tolerancia absoluta 1e-8 en métricas).
   Conservar el protocolo de 6.3 para RLS: reducción de ruido en ocho
   bloques, error de voz, cambio temporal de primeros a últimos 80 ms,
   mejora de SNR, percentil 10, ganancias, empates, pérdidas, picos,
   ventaja sobre referencia independiente y desgloses por vocal.
5. Objetivos por condición sincronizada: mediana de mejora de SNR positiva
   y al menos 75 % de mejoras frente a entrada; mediana positiva del
   cambio temporal. Comparar por señal RLS menos cada control en reducción
   de ruido durante los primeros 40 ms y en todo el clip, mejora de SNR,
   cambio temporal y error vocal. Contar victorias, empates y pérdidas
   en SNR y transiciones respecto a la mezcla, especialmente a 20 dB.
   Publicar también resultados negativos sin selección por señal.
6. Dos ejecuciones en directorios nuevos y CSV idénticos byte a byte.
   Solo agregados; no inferir calidad perceptiva o de reconocimiento.
