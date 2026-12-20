# 5.4.5 | Protocolo previo: fase latente y cierre de 5.4

Base 50864b4. No cambiar LPC1, C, rutas, protección ni interfaz. Sin
entrenamiento, escucha, ajuste o reservas. Verificar antes y después la
cadena de huellas hasta 5.4.4. Repetir en carpetas nuevas y comparar los
CSV agregados byte a byte. No exportar audio, parámetros ni identificadores.

1. Un paquete experimental **LPH1**, con la misma longitud que LPC1.
   Usar el signo de F0: positivo = permitido, negativo = vetado y sólo
   latente, cero = sin candidato. Aplicar el veto C una sola vez por inicio
   original. Decodificar sólo desde los bytes propios, sin señal, etiquetas,
   referencia, paquetes auxiliares ni estado previo. Medir bytes, tasa
   incluyendo cabecera, vetos y clips modificados.
2. Mismo panel sintético 4.7 (240 condiciones por nivel, 720 señales) y,
   con autorización local, los 100 clips de desarrollo sellados de 4.6.2.
   Exigir igualdad exacta en todas las muestras de excitación, salida cruda
   y final frente a 011; confrontar la excitación con los factores de 5.4.4
   y las dos salidas con la ruta publicada. Verificar determinismo, banco
   LPC, RMS, candidatos 5.4, permisos C y longitud. Sin tolerancia en conteos.
3. Reconciliar las filas 011 de 5.4.4 por panel, incluidos cambios pareados
   de F0 y de picos frente a 000 y 111. Reproducir los ataques de C por tipo
   y nivel. Reutilizar YIN, máscara y referencia ±5 % de 5.4.4: curva de diseño
   en sintético y YIN de entrada en desarrollo, no anotación fonética.
4. Separadamente aplicar sólo la atenuación global de 5.4.2. Exigir pico
   muestral <= 1, identidad si no hay exceso, y contar pérdidas y ganancias
   de aciertos frente a la salida sin proteger. Medir reducción máxima en
   dB y mediana del error absoluto medio de nivel por clip. No confundir
   protección con una corrección de la frecuencia o de la detección inicial.
5. Medir aparte tiempo de codificación y decodificación frente a LPC1
   con un subconjunto sintético fijo (cada décima señal), calentamiento y
   tres repeticiones alternadas. Informar mediana por clip, no exigir
   igualdad entre ejecuciones de reloj. No usar el tiempo para elegir variantes.

Cierre técnico: paridad, controles intactos y protección verificada. Incluso
si se cumple, no promover el formato ni inferir inteligibilidad, mejora
perceptual o generalización. No abrir otra iteración de 5.4.
