# 4.11: protocolo previo de adaptación de Kalman por innovaciones

Sólo desarrollo sintético de /i/ ya observado en 4.10.3. No entrenar ni
seleccionar parámetros con el resultado. Mantener Burg, LPC-E, Consensus
4.5 y D, sus trayectorias DP completas, cortes conjuntos, inicialización,
protección final y controles. No intercambiar anchos entre bancos. Los
estimadores sólo reciben mediciones, anchos y salto temporal.

## Reglas fijadas antes de medir

Adaptar F1, F2 y F3 por separado. Mantener el modelo de posición y velocidad
de 4.5, Q0 = 4·10⁹ ggᵀ, g = (dt²/2, dt), R0 = clip((BW/5)², 100, 14400).
Por tramo iniciar velocidad cero, P = diag(R0, 10⁶), energía h=1,
correlación sin centrar c=0 y factores q=r=1. No hay innovación inicial.
En cada actualización usar Q=q Q0, R=clip(r R0,100,14400). Con la innovación
dividida por su desviación predicha, z limitada a [−3,3], actualizar
h ← 0,75 h + 0,25 z² y, desde el segundo residuo, c ← 0,75 c + 0,25 z z_anterior.
Para **la siguiente** predicción:

- Fijo: q=r=1. Debe reproducir exactamente el original.
- R: q=1, r=clip(h,0,25,4).
- Q: r=1, q=clip(1+4c,0,25,16).
- QR: q como Q, r=clip(h−max(c,0),0,25,4). Descontar de la energía la
  parte persistente positiva es una hipótesis, no una identificación única
  de ambas covarianzas. Cada variante calcula sus propias innovaciones.

La pasada inversa usa la covarianza predicha de cada paso, sin readaptar.
No atravesar huecos ni saltos >350 Hz en ningún formante.

## Diseño y decisión

Repetir 24 configuraciones, dos controles limpios y seis mezclas por cada
una de 20 realizaciones (2.928 ondas). Puntuar tramas 8–13, sin truncar el
contexto. Separar exploración (longitudes 0,9 y 1,1) y contraste interno
(1,0), entradas, pasos de ruido, selectores y bancos. Incluir desglose por
inicio y mitades 8–10 y 11–13. Tolerancia inclusiva ±100 Hz; huecos como
fallos, MAE sólo sobre detectadas. Contar saltos por formante >350 Hz
entre tramas consecutivas detectadas dentro de cada región. Medir también
ganancias y pérdidas pareadas de F3 y terna, y protecciones de salida.

Comparación primaria frente al fijo en contraste, Burg, cada selector y
condición por separado, ambos inicios juntos y seis centros. Para avanzar
como candidato: en 1/32 débil mejorar estrictamente aciertos F3 y terna;
en las otras siete condiciones no perder ninguno de los dos conteos. En
todas exigir idéntica detección, sin aumentar MAE de ningún formante ni
saltos totales. Mostrar las mismas comprobaciones en exploración y LPC-E
como sensibilidad. No sustituir controles ni promover automáticamente.
No inferir resultados de voz real, de cinco vocales ni de reconocimiento.

Exigir paridad del fijo en todas las tramas y coincidencia de los errores
con 4.10, verificar huellas, repetir con distinto número de procesos y
comprobar la suite. Publicar sólo informes y agregados sintéticos nuevos.
