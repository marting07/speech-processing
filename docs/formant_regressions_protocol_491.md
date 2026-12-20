# 4.9.1: protocolo previo de regresiones de F3 a −12 dB

- Sólo desarrollo sintético de /i/: las 480 mezclas débiles de 4.9,
  24 configuraciones × 20 réplicas, tramas 8 a 13. Comparar LPC-B y
  LPC-C contra Burg por separado con 4.5 y D congelados, sin elegir
  condiciones por resultado. No evaluar la rama 0 dB. Mantener la señal
  completa para el cálculo de ruido y las trayectorias. No usar referencias
  en la inferencia, no ajustar parámetros.
- Validar huellas, claves, semillas y decisiones contra 4.9. Repetir en
  directorios nuevos con distinto número de procesos. Por comparación,
  2.880 observaciones incluidas las ausencias; no combinar selectores
  como réplicas independientes. F3 correcta a ±100 Hz inclusive.
- A: F3 ocupa el tercer lugar de alguna terna admisible correcta en F3;
  no exige F1 ni F2 correctas. Separar A de Burg y variante en 00, 01,
  10 y 11. Distinguir falta de terna y de F3. L, P y F son aciertos
  locales, tras programación dinámica y finales. Descomponer el saldo
  variante menos Burg de forma telescópica: ΔA + Δ(L−A) + Δ(P−L) +
  Δ(F−P) = ΔF. No interpretar los términos como efectos causales.
- Informar ganancias y pérdidas pareadas en cada etapa, cambios dentro
  de cada ruta y trayectorias de acierto completas. En las pérdidas
  finales separar P de ambos: los dos fallaban (sólo Burg recupera),
  los dos acertaban (sólo la variante pierde), ventaja previa de Burg
  o inversión de ventaja. Hacer la comparación simétrica en ganancias.
- Recuperar frecuencias, anchos, referencia y distancia al candidato de
  F3 elegible más próximo. Para el suavizado, reconstruir intervalos
  congelados, pasada hacia delante, corrección hacia atrás y protección
  de la terna. Verificar contra la salida real. Desglosar por posición,
  configuración y réplica. Comparar especialmente 00, donde ningún
  método puede acertar localmente. Sin extrapolar a voz real.
