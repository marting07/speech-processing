# 4.8.7: protocolo previo de raíces de Burg bajo ruido

Diagnóstico sintético de desarrollo, no un nuevo filtro. Inmutables 4.5,
D, los costes, el límite de 600 Hz y todas las salidas anteriores.
Verificar cadena hasta 4.8.6 y reproducir dos veces en carpetas nuevas.

1. Mismas 240 configuraciones y misma realización de ruido escalada a
   20 y 10 dB (720 señales). Inferir desde audio con prepare y fit_bank
   Burg de órdenes 6, 8, 10, 12. Después puntuar las 6 tramas de transición
   y 14 estables por onda. Comparar cada orden sólo consigo mismo, sin
   sumar órdenes como observaciones independientes. Panel y foco previo
   de 288 tramas de transición de /i/ por nivel. Verificar disponibilidad
   F2/F3 y desplazamientos contra 4.7.2 y las 288 claves de 4.8.6.
2. Separar máscara, raíces sin resolver y polinomios resueltos. Contar
   pares complejos conjugados (|Im| > 1e−7; comprobar correspondencia
   conjugada a 1e−6) y raíces reales restantes. Por polinomio comparar
   pérdida neta, igualdad o aumento de pares y unidades perdidas. Una
   caída no identifica la desaparición de una resonancia concreta.
3. Igual que 4.7.2, ancla limpia por rol: polo admitido más próximo a la
   referencia a ±100 Hz. Pareja por vecino de frecuencia recíproco y único
   entre polos estables del mismo orden, sin forzar identidad. Separar
   anclas sin pareja. Medir Δf, Δθ, Δr, ΔB y salida angular del margen,
   cruce B > 600, ambos o ninguno. Distinguir un desplazamiento del polo
   emparejado de la pérdida de cobertura del rol. En las ausencias de la
   unión comprobar si coinciden con una caída del número de pares.
4. Foco /i/ a 10 dB: conservar los grupos de 4.8.6 (130 sin cobertura
   estable, 75 excluidas por ancho, 83 viables). En las 75 examinar por
   cada rol perdido y orden todos los polos estables a ±100 Hz, dentro de
   100–3750 Hz y B > 600, sin admitirlos. Comparar con polos admitidos
   cercanos de las 83 viables, por rol y orden; también resumir por
   trama-rol usando el más próximo de la unión (desempate ancho, orden).
   Medir soporte original (máximo a ±180 Hz respecto al máximo de la
   trama, mínimo −45 dB), contraste de potencia media ±100 frente a
   ±500 Hz, SNR local a ±180 Hz separando onda limpia y diferencia
   antes de elevar al cuadrado, y continuidad a ±100 Hz de la referencia
   dinámica en vecinos inmediatos del mismo orden dentro de la transición
   (algún polo estable, no necesariamente el mismo ni admitido).
   No ajustar umbrales ni usar las referencias o componentes para inferir.
5. Publicar denominadores, conteos, resúmenes y detalle sintético del
   foco, sin audio. Las ventanas se solapan y las comparaciones son
   descriptivas; ni identidad física ni beneficio de admitir polos anchos
   se deducen de la correspondencia.
