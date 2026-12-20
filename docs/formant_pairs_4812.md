# 4.8.12: ¿se pierde el par complejo o cambia la frecuencia de F3?

**La reducción del número de pares complejos no basta para explicar las
ausencias de F3.** En 1.689 de las 2.043 observaciones (82,67 %) hay al
menos un orden que mantiene o aumenta el número de pares y en el que dos
criterios de correspondencia coinciden en el mismo polo ruidoso fuera de
tolerancia. Sólo en 102 observaciones (4,99 %) disminuye el número de pares
en los cuatro órdenes. Ni la coincidencia de vecinos ni el conteo de pares
prueban la identidad física de una resonancia.

## Panel y medición

[Protocolo previo](formant_pairs_protocol_4812.md) · [Selección de 4.8.11](formant_supply_4811.md)
· [Criterio de 4.8.7](formant_burg_487.md). Sólo desarrollo sintético: 48
configuraciones de /i/, 20 realizaciones a 10 dB y seis ventanas de transición
por mezcla. Se reconstruyeron las tablas de 4.8.10 y 4.8.11. Se analiza el
banco compartido por 4.5 y D, no dos copias de los mismos datos.

- **Casos:** 2.043 observaciones con alguna terna, pero sin raíz estable a
  ±100 Hz de F3 en ningún orden. Se excluyen los 32 huecos, las 1.279
  exclusiones por ancho y los 13 bloqueos de posición.
- **Controles:** 2.393 observaciones con F3 correcta en alguna terna de la
  unión. No se exige disponibilidad en cada orden, acierto conjunto ni
  selección de esa terna. No son una reserva independiente.
- **Topología:** en cada polinomio real se cuentan los pares con |Im| > 10⁻⁷,
  comprobando la conjugación a 10⁻⁶ antes de filtrar por estabilidad. Menos
  pares es una reducción neta; no identifica qué resonancia se perdió.
- **Movimiento:** tras extraer ambos bancos, el ancla es el polo limpio
  admitido más cercano a la referencia dentro de ±100 Hz. Se busca entre
  todos los polos estables del semiplano superior del mismo orden, sin
  excluir los anchos. Se exige vecino único en ambas direcciones por
  frecuencia. Se repite por distancia entre z = r·exp(i·2πf/Fs), con
  Fs = 8 kHz. La comparación en el plano complejo no sustituye la de frecuencia.
  Δf = frecuencia ruidosa menos limpia y Δθ = 360·Δf/Fs en grados.

## Pares y correspondencias

Cada fila parte de las mismas 2.043 observaciones. Las tres primeras
columnas de datos cuentan polinomios, no raíces. Las dos siguientes suman
2.043. La última es un subconjunto de las correspondencias por frecuencia.

| Orden | Menos pares | Igual | Más | Pareja por Hz | Sin reciprocidad | Coinciden Hz y plano complejo |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 1.837 | 206 | 0 | 1.713 | 330 | 1.661 |
| 8 | 1.111 | 908 | 24 | 1.826 | 217 | 1.747 |
| 10 | 467 | 1.183 | 393 | 1.419 | 624 | 1.328 |
| 12 | 489 | 1.329 | 225 | 1.256 | 787 | 1.144 |

En 2.039 casos hay pareja por frecuencia en algún orden; en 1.752 hay una
pareja en un orden que no pierde pares. Al exigir acuerdo entre métricas
quedan los 1.689 iniciales. En 1.342 de esos casos existe al menos una
correspondencia así con |Δf| >100 Hz y ancho de destino ≤600 Hz. Es un
recuento descriptivo adicional, no una nueva regla de selección.

**Orden 12.** En 1.554/2.043 casos (76,06 %) no disminuye el número de
pares. En los controles, los pares disminuyen en 674/2.393 (28,17 %),
frente a 489/2.043 (23,94 %) en los casos. Que el número se mantenga no
garantiza que las raíces sean las mismas. En las 787 correspondencias no
recíprocas por Hz, la búsqueda inversa elige otra raíz limpia; 597 ocurren
sin reducción de pares. No hay empates, ausencia de ancla, bancos vacíos
ni fallos de resolución en estas comparaciones. No se imputa movimiento
a las 787. La tasa sin reciprocidad es 38,52 % frente a 13,08 % en controles.

En las 1.256 parejas por frecuencia de orden 12, la distancia compleja
confirma 1.144, propone otro destino en 48 y no encuentra pareja recíproca
en 64. Las dos métricas son diagnósticos de sensibilidad, no dos mediciones
independientes de identidad.

## Cuánto cambian las frecuencias

Medianas calculadas sólo en las parejas recíprocas por frecuencia.
La última columna indica cuántos destinos superan además 600 Hz de ancho.

| Orden | Mediana Δf (Hz) | Mediana de la magnitud de Δf (Hz) | Mediana de la magnitud de Δθ | Magnitud de Δf en controles (Hz) | Ancho >600 Hz |
|---|---:|---:|---:|---:|---:|
| 6 | +240,7 | 336,3 | 15,13° | 173,7 | 1.606/1.713 |
| 8 | +206,8 | 279,1 | 12,56° | 120,8 | 1.098/1.826 |
| 10 | +51,5 | 242,3 | 10,90° | 84,0 | 461/1.419 |
| 12 | −169,9 | 223,2 | 10,04° | 71,8 | 216/1.256 |

Por construcción todos los destinos en los casos quedan a más de 100 Hz
de la referencia. Eso no equivale a moverse más de 100 Hz desde el ancla:
en orden 12 esto último ocurre en 1.192/1.256. Si se exige además acuerdo
entre métricas y que el número de pares no disminuya, las medianas de
|Δf| son 227,6 Hz en 856 casos y 73,7 Hz en 1.460 controles. Los distintos
órdenes no emparejan exactamente las mismas observaciones.

## Las 59 posiciones recurrentes

Una posición es una configuración y trama, no una réplica. Se consideran
recurrentes las que tuvieron al menos 10 ausencias en 20 mezclas. Las 59
posiciones corresponden a 31 configuraciones y concentran 661 ausencias
en 1.180 observaciones. Las otras 229 acumulan 1.382 en 4.580. El umbral
define los grupos, por lo que la diferencia de incidencia es esperable.

| Factor | Posiciones recurrentes por nivel |
|---|---|
| Nivel de entrada | −12 dB: 41/144 (28,47 %); 0 dB: 18/144 (12,50 %) |
| Longitud relativa | 0,9: 21/96; 1,0: 9/96; 1,1: 29/96 |
| Ancho relativo | 1,0: 24/144; 1,6: 35/144 |
| Inicio | Explosión: 32/144; fricación: 27/144 |
| F0 nominal | 115 Hz: 31/144; 205 Hz: 28/144 |
| Tramas 8 a 13 | 11, 7, 13, 8, 9 y 11 de 48, respectivamente |

Condicionado a la ausencia, el orden 12 tiene una mediana de |Δf| similar
en ambas cohortes: 226,1 Hz (408 parejas) frente a 221,8 Hz (848). Al
menos un orden presenta acuerdo sin reducción de pares en 529/661 y
1.160/1.382, respectivamente. La concentración en entradas débiles no
demuestra un mecanismo causal: la SNR global de 10 dB no fija la local,
las ventanas se solapan y las réplicas reutilizan la misma señal limpia.

**Próximo control propuesto:** emparejar condiciones que difieran sólo en
el nivel de entrada, usar la misma realización de ruido en cada pareja y
comparar SNR local, disponibilidad y desplazamiento de F3. Mantener 4.5,
D y la tolerancia congeladas. No ampliar el margen para convertir errores
en aciertos. Estas cifras no son precisión de reconocimiento de palabras.

## Reproducción

Desde la raíz con rutas que no existan:

```sh
set -eu
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -q
for n in 6 5; do
  dir="trained_models/replay4812_$n"
  .venv/bin/python -B scripts/audit_f3_pairs.py "$dir" --workers "$n"
  for f in pairs frames summary positions factors; do
    cmp "$dir/$f.csv" "docs/formant_pairs_${f}_4812.csv"
  done
done
```

- [Correspondencias](formant_pairs_pairs_4812.csv): 17.744 filas por orden.
  Campos de movimiento vacíos si no hay pareja por Hz. La semilla se recupera
  en 4.8.11 con configuración y réplica.
- [Observaciones](formant_pairs_frames_4812.csv): 4.436 claves únicas;
  cada contador de órdenes va de cero a cuatro. Para el resultado principal
  contar filas con `group=absent` y `agree_no_drop > 0`.
- [Resumen](formant_pairs_summary_4812.csv): por cohorte, recurrencia, orden
  y topología. Las filas `all` son totales, no categorías adicionales.
- [Posiciones](formant_pairs_positions_4812.csv) y [factores](formant_pairs_factors_4812.csv):
  los denominadores incluyen las 288 posiciones originales. No sumar entre
  factores.
