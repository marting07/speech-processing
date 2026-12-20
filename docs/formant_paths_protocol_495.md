# 4.9.5: protocolo previo de trayectorias coherentes con F3 errónea

1. Repetir el panel sintético de 4.9.4 (480 mezclas débiles de /i/,
   tramas 8 a 13). Mantener las 16 configuraciones de exploración y las
   8 de contraste interno separadas. No ajustar ni entrenar. Verificar
   4.5 y D con sus costes propios en LPC-B y LPC-C. Reproducir las
   detecciones e indicadores de 4.9.4 y la selección local de 4.9.1.
2. Mismo criterio de 4.9.4: dos vecinos inmediatos dentro del intervalo
   original de Kalman y diferencia absoluta respecto a su media ≤100 Hz.
   Error de DP si |F3 − referencia| >100 Hz. Conservar también los aciertos
   para el denominador. Subgrupo de errores grandes >350 Hz. Registrar
   signo, orden elegido, si Kalman recupera y, como control, si ambos
   saltos individuales son ≤100 Hz (una recta inclinada también puede
   cumplir el criterio de la media). No confundir coincidencia con verdad.
3. Para cada error, distinguir: ningún polo complejo estable a ±100 Hz
   entre órdenes 6/8/10/12; orden sin resolver que impide confirmar
   ausencia; polo presente pero descartado por filtros de candidatos;
   candidato sin terna admisible en F3; alternativa admisible que ya
   falla en Consensus local; o acierto local perdido por DP. Separar por
   causa de filtrado y contar órdenes con respaldo. No exigir F1/F2
   correctos para considerar viable F3.
4. Si hay alternativa, exigir F3 correcta sólo en el centro y reoptimizar
   sin fijar el resto de las ternas, sobre el tramo de DP completo entre
   huecos (no los cortes de Kalman). Informar exceso de coste mínimo,
   término local del centro, contexto exterior y transiciones por formante.
   Comparar con el óptimo local y distinguir empates (tolerancia 1e−8).
   Sólo diagnóstico: la verdad entra después de la inferencia congelada.
5. Racha: errores DP consecutivos del mismo signo dentro del mismo
   intervalo de Kalman y de las seis tramas de transición. Incluir
   vecinos erróneos aunque no sean centros coherentes. Contar una vez por
   ruta y mezcla cada racha con al menos un centro coherente; longitud,
   signo, alternativas correctas a lo largo de la racha y persistencia
   (≥3 tramas). No extrapolar duración fuera de los límites observados.
6. Desglosar por ruta y partición, configuración y magnitud. Contrastar
   costes con casos pequeños enumerados, verificar integridad y comparar
   dos ejecuciones byte a byte. No sumar como independientes las rutas
   ni interpretar este panel como validación en voz real.
