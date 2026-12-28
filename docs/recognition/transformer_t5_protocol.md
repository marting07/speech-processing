# T.5 | Protocolo previo de verificación y sobreajuste

Base 483ca9f. Solo float64 y señales artificiales en memoria. No abrir corpus,
modelos ni dispositivos. Sin cambios a T.1–T.4, D2.5 o HTK-Digits.

1. Repetir la red y lote pequeños de la comprobación direccional T.4
   (PCG64 73, dos bloques, máscara con huecos), ahora por cada coordenada
   de los 29 tensores y la entrada. Comparar entropía cruzada de extremo a
   extremo contra diferencias centrales de paso 1e-5 de una pérdida
   independiente con logaddexp. Informar máximos por tensor, incluidos
   ambos bloques. Error absoluto <= 1e-7 y relleno exactamente nulo.
2. Adam sin regularización, recorte ni planificación: tasa 0.003,
   betas 0.9 y 0.999, epsilon 1e-8 fuera de la raíz. Corregir ambos
   momentos desde el paso 1. Verificar contra sumas escalares explícitas
   (error <= 1e-12), gradientes cero, pequeños y de signo alternante.
   Rechazar actualizaciones inválidas sin avance parcial.
3. Diez sinusoides de 1200 muestras a 8 kHz, amplitud 0.5, fase cero,
   frecuencia 250 + 300*j Hz, etiqueta j de 0 a 9. Mismos rasgos y
   normalización por trama de T.2. Seis ejecuciones independientes:
   log-Mel y MFCC, PCG64 17, 29, 47, arquitectura T.4 por defecto.
   Lote completo fijo, 200 pasos de Adam sin parada anticipada.
   Registrar pérdida media y aciertos en 0, 1, 10, 50, 100 y 200.
   Exigir por ejecución 10/10, pérdida final <= 0.05 y menor que la inicial,
   valores finitos y modificación de ambos bloques. No seleccionar ensayos.
4. Control negativo: dos copias de la misma entrada con etiquetas distintas
   deben tener logits iguales y pérdida media >= ln(2) salvo redondeo.
   El lote se evalúa sobre sí mismo: no hay prueba de generalización.
