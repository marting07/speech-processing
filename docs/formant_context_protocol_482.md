# 4.8.2: protocolo previo del contexto de suavizado

Sólo datos sintéticos de desarrollo. Verificar la cadena de huellas de
4.8.1 antes y después. Reproducir las 1.222 filas de 4.8.1 y las 1.444
de 4.8. Mantener 4.5 y D, sus costes, las máscaras y ambos recorridos
intactos. No ajustar nada, entrenar ni leer grabaciones reales.

1. Seleccionar exactamente las 70 pérdidas y 38 ganancias conjuntas con
   dp_changed=none. Verificar índices, frecuencias, órdenes y anchos
   idénticos en el centro. Reconstruir segmentos sobre la onda completa,
   sin limitarse a transición o vocal estable. Cortar ante huecos o
   saltos estrictamente >350 Hz de cualquier rol; registrar extremos,
   roles que los provocan y distancia al cambio de observación más próximo.
2. Recuperar el estado filtrado en el centro como último estado de la
   pasada sobre el prefijo hasta el centro (sin corrección futura).
   Verificarlo con un filtro independiente. Separar la diferencia final
   D menos 4.5 en diferencia hacia adelante, diferencia de correcciones
   hacia atrás y ajuste de seguridad por terna inválida. Medir el cambio
   conjunto a ±100 Hz en la salida filtrada y en la suavizada. No tomar
   la corrección hacia atrás como efecto puro de observaciones futuras.
3. Sobre la intersección de ambos segmentos, conservar el centro y
   comparar cuatro bloques: frecuencias y anchos anteriores, frecuencias
   y anchos posteriores. Los anchos sólo intervienen por la varianza
   R=clip((B/5)²,100,14400), incluida inicialización. Otros dos bloques
   son extensiones de contexto izquierda y derecha hasta el extremo
   original de cada método, con sus propias observaciones y anchos.
   Evaluar la salida sin guarda del mismo suavizador sobre los 64 híbridos,
   manteniendo los límites impuestos, sin redetectar cortes artificiales.
   Atribuir diferencias en Hz mediante la media marginal sobre todos
   los órdenes de sustitución (Shapley). Sumar la guarda aparte. Verificar
   reconstrucción de ambos extremos e identidades aditivas a 1e−8 Hz.
4. Comparar asimismo ambos métodos recortados a la intersección, con
   guarda y sin mezclar observaciones. Distinguir si persiste el cambio
   conjunto, se invierte o ambos aciertan/fallan. No atribuir el efecto
   de la extensión sólo al umbral: incluye la información que añade.
5. Publicar trazas por trama y rol, resumen por sentido, vocal, región
   y nivel. Para magnitudes principales tomar por trama el rol de mayor
   error final del lado incorrecto (empates F1, F2, F3), sin duplicar
   cambios múltiples. Mayor contribución absoluta; empates aparte.
   Ventanas solapadas y selección por resultado: no son efectos causales
   ni una estimación de rendimiento de otro modelo. Pruebas y dos
   ejecuciones completas en salidas nuevas.
