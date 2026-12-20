# 4.11: Kalman adaptativo para el seguimiento de formantes

**Decisión: conservar el filtro fijo.** Kalman-Q obtuvo la mayor ganancia
con ruido bajo en el contraste con Burg. Al 3,125 % de amplitud de ruido,
selector 4.5 y entrada débil pasó de 590 a 713 ternas correctas sobre 960.
Con ruido completo bajó de 65 a 59. Ninguna alternativa cumple todas las
condiciones del [protocolo previo](formant_innovation_protocol_411.md).
No se cambiaron la interfaz, los selectores 4.5 y D ni los bancos LPC.

[Motor](../signal_lab/innovation_kalman.py) · [Evaluación](../scripts/benchmark_innovation_kalman.py) ·
[Pruebas](../tests/test_innovation_kalman.py) · [Hoja de ruta](../ROADMAP.md)

## Qué cambia respecto a 4.10.3

Antes se intercambiaban anchos entre dos bancos para entender su influencia.
Aquí cada trayectoria usa sólo sus propias mediciones DP y anchos de F1,
F2 y F3. No se le entrega el otro banco, la referencia, la etiqueta de
inicio ni el ruido conocido. Se adapta el filtro de cada formante con
innovaciones pasadas. El sistema completo sigue siendo **offline** por
la DP y la corrección hacia atrás.

1. Tomar tramos válidos de frecuencias ordenadas, separación mínima 180 Hz,
   F1 ≥100 y F3 ≤3750 Hz, anchos finitos positivos. Reiniciar los tres
   formantes ante un hueco o salto >350 Hz en cualquiera de ellos.
2. Para cada formante usar posición y velocidad, x = [y inicial, 0],
   F = [[1, dt], [0, 1]], g = [dt²/2, dt], Q0 = 4·10⁹ ggᵀ, dt = 0,01 s.
   R0 = clip((ancho/5)², 100, 14400) en cada trama, P inicial =
   diag(R0 inicial, 10⁶). Inicializar h=1, c=0, q=r=1 al comenzar cada
   tramo. La primera medición no suministra una innovación.
3. Predecir x⁻ = Fx y P⁻ = FPFᵀ + qQ0. Con R = clip(rR0, 100, 14400),
   calcular ν = y−x⁻[0], S = P⁻[0,0]+R y K = P⁻[:,0]/S. Actualizar
   x = x⁻+Kν, P = P⁻−K P⁻[0,:] y simetrizar. La innovación sin limitar
   actualiza el estado. Sólo para adaptar el paso **siguiente**, obtener
   z = clip(ν/√S, −3, 3), h = 0,75h + 0,25z² y, a partir de la segunda
   innovación, c = 0,75c + 0,25 z z_anterior.
4. Actualizar los factores según la tabla. Cada política conserva sus
   propios estados y residuos. El producto retardado no es una estimación
   independiente de Q y R: estas reglas son hipótesis experimentales.
5. Guardar J = PFᵀ(P⁻ siguiente)⁻¹ antes de cada actualización, con la
   Q de ese paso e inversa explícita 2×2. Desde el penúltimo punto aplicar
   x suavizada = x filtrada + J(x siguiente suavizada − F x filtrada).
   Si la terna resultante viola límites o separación restaurar la medición
   conjunta. No hubo restauraciones en las tramas puntuadas.

| Política | Factor q | Factor r |
|---|---|---|
| Fijo | 1 | 1 |
| R | 1 | clip(h, 0,25, 4) |
| Q | clip(1+4c, 0,25, 16) | 1 |
| QR | clip(1+4c, 0,25, 16) | clip(h−max(c,0), 0,25, 4) |

Una sucesión de innovaciones del mismo signo puede indicar que la trayectoria
está cambiando más deprisa que el modelo. Q permite entonces mayor variación
del estado. R, en cambio, puede interpretar residuos grandes como mediciones
menos fiables. Los datos no demuestran que esos mecanismos identifiquen
por sí solos la fuente de cada error.

## Diseño

Se reutilizó el desarrollo sintético de /i/ de [4.10.3](formant_temporal_4103.md).
24 configuraciones × (dos controles limpios + seis mezclas × 20 realizaciones)
= 2.928 señales. Se procesó cada señal completa y se puntuaron las tramas
8–13. Dos selectores × dos bancos × cuatro políticas dan 281.088
observaciones. Contraste interno: ocho configuraciones de longitud relativa
1,0; exploración: 16 de longitudes 0,9 y 1,1. Son paneles conocidos, no
validación independiente. Las tramas se solapan y las realizaciones se
reutilizan de forma pareada.

Los porcentajes son de amplitud de ruido: paso dividido entre 32. El 100 %
es la realización calibrada a 10 dB de SNR sobre la vocal de entrada a 0 dB.
La entrada débil usa la misma realización sin recalibrar, con rampa a −12 dB.
El umbral es ±100 Hz inclusive. La terna requiere acertar los tres formantes
a la vez. Los huecos son fallos y se excluyen del MAE. Los saltos se suman
por formante entre tramas adyacentes detectadas dentro de la región, sin
conectar realizaciones, cortes de evaluación ni huecos.

## Resultados de contraste

Burg, entrada débil. Cada celda muestra **aciertos de F3 / ternas correctas**
sobre 960. Las dos últimas columnas son el MAE de F3 en Hz entre detecciones.

| Ruido | Selector | Fijo | R | Q | QR | MAE fijo | MAE Q |
|---|---|---:|---:|---:|---:|---:|---:|
| 3,125 % | 4.5 | 684 / 590 | 618 / 516 | 777 / 713 | 759 / 638 | 85,88 | 69,59 |
| 3,125 % | D | 677 / 577 | 607 / 503 | 767 / 694 | 748 / 626 | 90,73 | 74,15 |
| 100 % | 4.5 | 239 / 65 | 233 / 55 | 235 / 59 | 232 / 56 | 364,72 | 364,80 |
| 100 % | D | 249 / 65 | 237 / 49 | 243 / 57 | 239 / 53 | 359,98 | 360,24 |

### Kalman-Q a través de las ocho condiciones

Saldos pareados Q menos fijo con Burg, F3 / terna. No promediar las filas.

| Entrada | Ruido | n | 4.5 | D |
|---|---:|---:|---:|---:|
| −12 dB | limpio | 48 | +4 / +8 | +5 / +9 |
| 0 dB | limpio | 48 | +5 / +8 | +3 / +8 |
| −12 dB | 3,125 % | 960 | +93 / +123 | +90 / +117 |
| −12 dB | 6,25 % | 960 | +34 / +50 | +28 / +35 |
| −12 dB | 9,375 % | 960 | +15 / +43 | +15 / +43 |
| −12 dB | 12,5 % | 960 | +11 / +46 | +13 / +42 |
| −12 dB | 100 % | 960 | −4 / −6 | −6 / −8 |
| 0 dB | 100 % | 960 | +1 / +6 | +2 / +6 |

- Al 3,125 %, 4.5 gana 140 ternas y pierde 17; D gana 136 y pierde 19.
  En explosión 8–10 los saldos son +48 y +46. Al 100 % débil, en fricación
  8–13 los saldos son −6 y −8. Los totales no prueban una causa fonética.
- Con LPC-E en contraste, Q gana 96 y 105 ternas al 3,125 %, y pierde 6 y
  7 al 100 % débil. En exploración con Burg, sobre 1.920 por nivel, gana
  163 y 169 al 3,125 %; al 100 % débil cambia +1 y −3. La regresión con
  ruido completo no es idéntica en todas las particiones.
- En contraste con Burg, R incumple 8/8 condiciones con ambos selectores,
  Q incumple 7/8 con 4.5 y 5/8 con D, QR incumple 8/8 y 7/8. La regla de
  no aumentar ningún MAE es estricta: al 3,125 % con 4.5, Q eleva el MAE
  de F1 de 5,947786 a 5,947806 Hz. Esa diferencia es mínima; la pérdida
  de ternas con ruido completo es un incumplimiento distinto. No se
  cambiaron los criterios tras medir.

**Siguiente fase: 4.12.** Registrar una comparación de cierre en las cinco
vocales y separar la evidencia sintética de las referencias autorizadas
de voz real. El fijo sigue siendo la referencia. No interpretar estos conteos
como precisión de reconocimiento de palabras.

## Reproducción

Desde la raíz, elegir directorios que no existan. No se requiere micrófono
ni corpus externo.

```sh
set -eu
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -q
for n in 6 5; do
  d="trained_models/replay411_$n"
  .venv/bin/python -B scripts/benchmark_innovation_kalman.py "$d" --workers "$n"
  for f in summary configs acceptance; do
    cmp "$d/$f.csv" "docs/formant_innovation_${f}_411.csv"
  done
done
```

- [Resumen](formant_innovation_summary_411.csv): usar `onset=all` y
  `region=all` para los totales. Las mitades no incluyen el salto 10→11.
  Los grupos se solapan; no sumarlos. `weak` es −12 dB, `zero` es 0 dB.
- [Configuraciones](formant_innovation_configs_411.csv): una fila por
  configuración, mezcla, selector, banco y política sobre las seis tramas.
- [Aceptación](formant_innovation_acceptance_411.csv): cada fallo se codifica
  entrada:paso:motivos. El criterio primario es contraste con Burg en ambos
  selectores. Los demás grupos son controles de sensibilidad.

Las dos ejecuciones dieron tablas idénticas byte a byte. El filtro fijo
coincidió en toda la trayectoria con el suavizador anterior y se cotejaron
70.272 registros de 4.10. Se verificaron además 832 agregados históricos y
los 256 totales reconstruidos a partir de las configuraciones.
