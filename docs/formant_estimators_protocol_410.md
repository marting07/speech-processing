# 4.10: protocolo previo de cuatro estimadores LPC

Sólo desarrollo sintético de /i/. Reutilizar fuentes, semillas, muestras de
ruido y particiones de 4.9.8. Evaluar limpia a −12 y 0 dB una vez por
configuración, ruido completo en ambas entradas y k=1,2,3,4 de ruido k/32
en entrada débil. Sin recortar ni recalibrar. Seis centros 8–13 por mezcla.
16 configuraciones de exploración y 8 de contraste interno ya conocidas.
No promediar entre niveles ni tratar tramas y réplicas como independientes.

Inferencia offline sólo desde la señal completa, sin objetivo, amplitud,
ruido real, límites ni selección de réplicas. Mantener ventanas, máscara,
órdenes 6/8/10/12, admisión, MDL sobre la señal observada, Consensus 4.5 y
D, DP y Kalman de 4.9. Controles Burg, LPC-B y LPC-C. Se congelan:

- E: autocorrelación corregida por fondo adaptativo. Inicializar el espectro
  de ruido Q con el perfil de 4.9, actualizar por ventana y frecuencia
  Q ← (1−α)Q+αP, α=0,20 si P≤Q y 0,02 en otro caso. Corregir retardos
  restando la autocorrelación de min(0,95Q, 0,98P) a la de P.
- F: Burg iterativo. Inicializar cada reflexión con Burg ordinario y hacer
  tres actualizaciones de mínimos cuadrados ponderados sobre los residuos
  directo e inverso posteriores a la reflexión. Peso Huber radial con
  corte 1,5 veces la mediana de la norma residual. Limitar |k| a 0,999999.
- G: covarianza modificada, error de predicción directo e inverso sobre
  las N−p ventanas de p+1 muestras, regularización diagonal de 0,001
  veces la media de la diagonal. Resolver cada orden con LDLᵀ propio;
  no reflejar polos fuera del círculo unitario.
- H: LPC ponderado en frecuencia. Suavizar potencia observada P y fondo Q
  de 4.9 con [1,2,1]/4 circular. Peso 0,05+0,95(Ps/(Ps+Qs))².
  Minimizar energía residual espectral ponderada sobre P original.
  E y H: FFT/IFFT del proyecto de 512 puntos, carga relativa 1e−8 en
  retardo cero y recursión Levinson. Sin librerías de estimación o ajuste.

Medir detección, F3 disponible en terna, viabilidad conjunta, selección
local y DP, aciertos finales F1/F2/F3 y terna simultánea a ±100 Hz.
Huecos son fallos. Reportar MAE sólo entre detectadas, órdenes sin resolver,
ganancias/pérdidas pareadas y desglose por configuración. Reproducir
decisiones por trama de Burg/B/C de 4.9 en ruido completo, cotejar las
señales y niveles bajos, verificar huellas y dos ejecuciones independientes.

Criterio conservador para reemplazar Burg: en contraste interno, para
ambos selectores y ambas entradas a ruido completo, mejorar estrictamente
disponibilidad F3, F3 final y terna final sin reducir detección. En cada
nivel bajo no reducir esas cuatro métricas. En limpio, no reducir además
F1 ni F2 finales en ninguna entrada o selector. Informar el mismo control
frente a B y C y el resultado en exploración. No ajustar ni promover
automáticamente ninguna variante; el panel no es validación externa.
