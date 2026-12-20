# 4.9: cuatro bancos LPC robustos con ruido pareado

**Ninguna variante cumple el criterio para sustituir Burg.** LPC-C obtuvo
el mayor número de aciertos conjuntos en las cuatro combinaciones de
entrada y selector. Sin embargo, a −12 dB perdió 37 aciertos finales de F3
con 4.5 y 36 con D. LPC-B ofreció la mayor disponibilidad de F3 a ambos
niveles y mejoró ambos resultados finales a 0 dB, no a −12. Se mantienen
4.5 y D sin cambios. No se modificó la aplicación.

## Diseño

[Protocolo previo](formant_robust_protocol_49.md) · [Experimento pareado de origen](formant_entry_4813.md).
Sólo desarrollo sintético de /i/: 24 configuraciones × 20 realizaciones de
ruido × 6 tramas de transición = **2.880 observaciones por nivel**.
Se usan las mismas muestras de ruido aditivo en −12 y 0 dB. La SNR sobre
la vocal se calibra una vez a 10 dB para 0 dB, no para −12. Sólo cambia la
envolvente limpia durante los primeros 80 ms de la vocal. No se recortan
picos ni se generan archivos de audio.

El estimador recibe únicamente la mezcla completa. No recibe señales
limpias, ruido conocido, nivel, referencia, semilla ni límites vocálicos.
Los centros sintéticos se consultan para medir después del seguimiento.
Las 960 mezclas son las mismas para cinco bancos y dos selectores, no
9.600 señales independientes. Las ventanas se solapan. No son resultados
de reconocimiento de palabras ni validación con hablantes reales.

## Cómo reimplementar

1. Aplicar el análisis de 4.5 a 8 kHz: periodicidad original, preénfasis
   0,97, centrado y Hamming de 240 muestras con saltos de 80. Mantener la
   máscara de periodicidad para todos los bancos. Estimar modelos anidados
   de órdenes 6, 8, 10 y 12.
2. Para B, C y LPC-D estimar el fondo por frecuencia. Completar cada trama
   con ceros a 512 y calcular la FFT del proyecto. Para cada bin ordenar
   las potencias de todas las ventanas, incluidas las no periódicas. Tomar
   el índice entero inferior (N−1)/5 empezando en cero, dividir por −ln(0,8)
   y promediar bins conjugados. El divisor corresponde al cuantil 20 % de
   una exponencial de media unitaria; es una aproximación para fondo
   estacionario. Puede incluir voz y usa contexto futuro: no es causal.
3. **LPC-A, Burg ponderado.** Iniciar errores directo e inverso con la
   ventana. En cada orden alinear u = directo[1:] y v = inverso[:-1].
   Con R = √(u²+v²), usar w = min(1, 1,5·mediana(R)/R) con piso numérico.
   Reflexión k = −2Σ(wuv)/Σ(wR²). Limitar a ±0,999999. Extender el
   polinomio con cero y sumarle k veces su reverso. Actualizar ambos errores
   simultáneamente con u+kv y v+ku. Recalcular los pesos en cada etapa.
4. **LPC-B, autocorrelación corregida.** Tomar los retardos 0 a 12 de la
   IFFT de las potencias de señal y fondo. El relleno evita el retorno
   circular. Restar 0,8 veces la autocorrelación de fondo y añadir al
   retardo cero 10⁻⁸ de la energía observada. Con E = r[0] y a = [1],
   calcular k = −Σ a[j]r[p−j]/E en el orden p, extender a como antes
   y actualizar E ← E(1−k²). Si |k| ≥0,999999 o E no supera 10⁻¹⁰ de
   la energía observada, repetir desde el primer orden con la mitad de
   corrección. Tras ocho reducciones intentar sin resta. Nunca combinar
   órdenes de intentos distintos.
5. **LPC-C, sustracción espectral.** Para cada potencia P y fondo Q
   conservar max(P−Q, 0,05P), multiplicar el espectro complejo por la
   raíz del cociente entre potencia conservada y P (cero si P=0).
   Aplicar IFFT, tomar las 240 muestras originales y ejecutar Burg del
   proyecto sobre esa ventana, sin enventanar una segunda vez.
6. **LPC-D, Burg regularizado.** Usar w=1 en la recursión anterior.
   Multiplicar el denominador por 1+0,10·(p/12)·min(1,Qtotal/Ptotal).
   Aumenta la carga en órdenes altos y tramas con mayor fracción estimada
   de ruido. LPC-D es un estimador; D de 4.8 es un selector distinto.
7. Resolver raíces con Durand-Kerner del proyecto, aplicar los filtros y
   separación originales y calcular MDL para los coeficientes de cada
   modelo sobre la misma ventana observada. Mantener soporte y contraste
   del espectro original incluso en LPC-C. Ejecutar por separado ambos
   costes congelados, programación dinámica y suavizado. No se usaron
   rutinas externas de LPC, filtrado, FFT ni búsqueda de raíces.

## Resultados pareados

Acierto a ±100 Hz inclusive. Terna significa F1, F2 y F3 simultáneamente.
Los huecos cuentan como no aciertos. Cada celda de las dos últimas columnas
muestra **aciertos finales de F3 / aciertos finales de la terna**. Las
primeras tres columnas numéricas son comunes a los dos selectores.

| Entrada | Banco | Con terna | F3 disponible | Terna viable | Final 4.5 | Final D |
|---|---|---:|---:|---:|---:|---:|
| −12 | Burg | 2.816 | 1.019 | 486 | 556 / 179 | 546 / 170 |
| −12 | LPC-A | 2.714 | 863 | 362 | 451 / 110 | 435 / 101 |
| −12 | LPC-B | 2.875 | 1.231 | 628 | 530 / 181 | 506 / 170 |
| −12 | LPC-C | 2.873 | 1.189 | 608 | 519 / 203 | 510 / 181 |
| −12 | LPC-D | 2.793 | 966 | 451 | 513 / 163 | 504 / 155 |
| 0 | Burg | 2.868 | 1.300 | 971 | 696 / 303 | 663 / 276 |
| 0 | LPC-A | 2.835 | 1.103 | 772 | 609 / 251 | 588 / 250 |
| 0 | LPC-B | 2.878 | 1.377 | 1.015 | 707 / 337 | 687 / 330 |
| 0 | LPC-C | 2.877 | 1.315 | 949 | 686 / 358 | 696 / 351 |
| 0 | LPC-D | 2.858 | 1.244 | 924 | 653 / 281 | 631 / 261 |

Cada variante se compara con Burg bajo el mismo selector, nivel, fuente,
réplica y posición. Para ser candidata general debía aumentar F3 y terna
finales en las cuatro combinaciones sin reducir detección. LPC-A y LPC-D
redujeron ambos resultados y la detección en todas. Para las otras dos,
cada celda muestra ganancias / pérdidas frente a Burg y el saldo:

| Entrada | Selector | Banco | F3 final | Terna final |
|---|---|---|---:|---:|
| −12 | 4.5 | LPC-B | 234 / 260 (−26) | 111 / 109 (+2) |
| −12 | 4.5 | LPC-C | 223 / 260 (−37) | 123 / 99 (+24) |
| −12 | D | LPC-B | 229 / 269 (−40) | 103 / 103 (0) |
| −12 | D | LPC-C | 242 / 278 (−36) | 122 / 111 (+11) |
| 0 | 4.5 | LPC-B | 282 / 271 (+11) | 182 / 148 (+34) |
| 0 | 4.5 | LPC-C | 272 / 282 (−10) | 186 / 131 (+55) |
| 0 | D | LPC-B | 293 / 269 (+24) | 186 / 132 (+54) |
| 0 | D | LPC-C | 298 / 265 (+33) | 196 / 121 (+75) |

Con LPC-C y D a 0 dB, la terna pasa de 9,58 % a 12,19 % (+2,60
puntos calculados sin redondear) y F3 de 23,02 % a 24,17 %. La terna
mejora en 17/24 configuraciones y 15/20 réplicas agregadas. A −12 dB
el saldo conjunto de +11 con D incluye ocho réplicas favorables, diez
desfavorables y dos empates. El saldo por sí solo no implica estabilidad.

## Dónde se pierde la ganancia

A −12 dB, LPC-B eleva la disponibilidad de 35,38 % a 42,74 %. Con 4.5,
en las 362 observaciones donde aparece una F3 antes ausente sólo 56 se
seleccionan correctamente en local y 77 aciertan al final. En otras 150
se pierde disponibilidad. Desglose exploratorio del saldo final de F3 a
−12, calculado emparejando las filas del mismo selector por clave:

| Banco y selector | Aparece F3 | Se pierde F3 | Disponible en ambos | En ninguno | Neto |
|---|---:|---:|---:|---:|---:|
| LPC-B, 4.5 | +44 | −30 | −16 | −24 | −26 |
| LPC-B, D | +50 | −31 | −10 | −49 | −40 |
| LPC-C, 4.5 | +48 | −40 | −16 | −29 | −37 |
| LPC-C, D | +55 | −45 | −12 | −34 | −36 |

La salida suavizada puede acertar sin un polo local dentro de tolerancia.
Por eso hay cambios aun en la columna «En ninguno». No se puede atribuir
todo el saldo al selector. En paralelo, LPC-C con 4.5 a −12 eleva F1 de
2.425 a 2.760 y F2 de 538 a 643. Acertar más ternas y menos F3 individuales
es compatible: importa la coincidencia de los aciertos en la misma trama.

**Siguiente experimento sugerido:** congelar LPC-B y LPC-C y descomponer
las pérdidas de F3 a −12 por paso local, DP y suavizado, separando los
cuatro grupos de disponibilidad. Antes de ajustar parámetros conviene
saber si las nuevas ternas desplazan a las correctas o si el seguimiento
pierde recuperaciones que antes conseguía.

## Reproducción y controles

Se reprodujeron los indicadores de 4.8.13 en 11.520 comparaciones de
control (ambas entradas y selectores). Las dos ejecuciones coincidieron
byte a byte. En las 22.166 ventanas periódicas de las señales completas,
LPC-B redujo la corrección en 20.247 (91,34 %); ninguna necesitó eliminar
por completo la resta. No hubo polinomios sin resolver en ningún banco.
La alta frecuencia de reducción es una limitación de la estimación de
ruido, no evidencia de que se conozca su potencia verdadera.

Desde la raíz, con directorios que no existan:

```sh
set -eu
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -q
for n in 6 5; do
  dir="trained_models/replay49_$n"
  .venv/bin/python -B scripts/benchmark_robust_lpc.py "$dir" --workers "$n"
  for f in frames summary diagnostics; do
    cmp "$dir/$f.csv" "docs/formant_robust_${f}_49.csv"
  done
done
```

- [Tramas](formant_robust_frames_49.csv): 57.600 filas; clave de comparación
  config, draw, frame, level y selector. weak = −12, zero = 0. wrong cuenta
  una selección local incorrecta de F3, no un hueco; miss_available exige
  alternativa correcta. recovered/lost comparan local con final y without
  cuenta aciertos finales sin disponibilidad local de F3.
- [Resumen](formant_robust_summary_49.csv): métricas globales y desgloses por
  posición, configuración y réplica. gain/loss indican cambio de indicador
  de 0 a 1 o de 1 a 0: para errores un aumento es desfavorable.
- [Diagnóstico numérico](formant_robust_diagnostics_49.csv): una fila por
  mezcla, número de ventanas por intensidad de corrección y polinomios
  sin resolver por banco. No son conteos exclusivos de la transición.
