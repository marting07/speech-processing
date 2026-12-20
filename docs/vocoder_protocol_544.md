# 5.4.4 | Protocolo previo: salida de C

Diagnóstico de desarrollo. Congelar 5.4 y C en e70172a. Sin ajuste,
entrenamiento, promoción, limitador, reservas ni cambios a la interfaz.
Comprobar la cadena de huellas antes y después. Reproducir los agregados
de 5.4 y C de 5.4.3 por panel, tipo de ataque y posición (conteos exactos,
tolerancia absoluta 1e-10 en dB). Repetir en otro destino; sólo agregados.

- 720 señales de 4.7, mismos niveles emparejados y semillas. Opcional:
  100 grabaciones de desarrollo del panel autorizado y sellado 4.6.2.
  Mismas decisiones y paquetes de 5.4.3. Ni frontera, nominal ni etiquetas
  se pasan al diagnóstico del decodificador. Las alternativas son
  contrafactuales, no códecs independientes: requieren ambas referencias.
- Factorial 2³: elegir de 5.4 (0) o de C (1) la fase integrada del
  oscilador P, el divisor de frecuencia instantánea D y el balance
  pulso/ruido M. Mismo ruido y misma envolvente. Si C no conserva tono
  usar el oscilador de 5.4 como convención para los cruces: queda
  enmascarado en C. Exigir paridad de excitación, salida cruda y final
  en 000 y 111 con los decodificadores originales. No sumar efectos
  como si fuesen independientes.
- Manteniendo la excitación C, al terminar el soporte del cambio de
  balance (primer índice entero después del centro del bloque siguiente
  a cada veto, si existe) restaurar de 5.4: las 12 muestras de historia
  LPC previas al desénfasis, sólo el estado de desénfasis, o ambos.
  Conservar la fase de C. Validar la recurrencia sin restaurar. Recalcular
  las ganancias de cada híbrido. Control adicional: salida cruda C con
  las ganancias originales de 5.4 para separar la normalización.
- YIN con ventanas, máscara y criterio ±5 % idénticos a 5.4.3. Medir
  aciertos totales, pérdidas de C recuperadas, ganancias conservadas,
  regresiones en aciertos comunes y aciertos nuevos sobre fallos comunes.
  Desglosar cambios de C por distancia del centro al veto más próximo
  (<=20 ms, >20 a 50 ms, >50 ms) y separar ausencia de estimación de
  desacuerdo de frecuencia. La referencia real es YIN de entrada, no
  anotación. Las ventanas se solapan.
- Contar por clip picos >1, persistencias, eliminaciones y apariciones
  frente a ambos extremos. En los dos clips nuevos de C medir pico global,
  amplitud en la posición máxima original de C, y descomponer en crudo y
  ganancia. Separar paneles, sin exportar audio, rutas ni identificadores.
  No atribuir calidad perceptual o causalidad general a estos cruces.
