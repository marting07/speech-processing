# 4.10.2: cómo cambia F3 dentro del suavizador

**La ventaja de LPC-E con poco ruido se concentra en la pasada hacia atrás
de los inicios explosivos.** En las tramas 8–10, con entrada débil, ruido
al 3,125 % y 4.5, ambos bancos parten de 206 aciertos de F3. Tras la
pasada directa casi empatan (133 y 134). Tras la inversa Burg queda en
40 y LPC-E en 178. El intercambio de anchos en el tramo común reproduce
gran parte de la diferencia. Con ruido completo no se sostiene esa ventaja.
Se conservan Burg, LPC-E, 4.5 y D sin cambios.

[Protocolo](formant_kalman_protocol_4102.md) · [Antecedentes](formant_transitions_4101.md) ·
[Tramas](formant_kalman_frames_4102.csv) · [Etapas](formant_kalman_stages_4102.csv) ·
[Comparación pareada](formant_kalman_paired_4102.csv)

## Qué se midió

Panel de desarrollo de 4.10: 24 configuraciones sintéticas de /i/, dos
entradas limpias y seis mezclas por cada una de 20 realizaciones emparejadas
de ruido. Total: 2.928 señales. Se reconstruye la **señal completa**, no
sólo las seis tramas evaluadas 8–13. Contraste interno: longitud relativa
1,0; exploración: 0,9 y 1,1. Estas particiones ya se conocían. Ruido en
porcentaje de amplitud respecto de la mezcla calibrada a 10 dB de SNR sobre
la vocal a 0 dB. La entrada débil usa la rampa a −12 dB, sin recalibración.

El error es estimación menos referencia en Hz. Se acierta a ±100 Hz
inclusive. Un hueco cuenta como fallo, no como cero Hz. La programación
dinámica (DP) aporta la medición. La pasada directa usa sólo el prefijo
del tramo de mediciones DP; **no** convierte el sistema offline en causal.
La inversa incorpora el resto del tramo. Una protección conjunta puede
restaurar la terna DP. No se activó en las 69.838 detecciones evaluadas
(434 huecos sobre 70.272 filas).

## Contraste: de la medición a la salida

Entrada débil, n=960 por fila. La última columna ya incluye la protección.
Recuperaciones y pérdidas se cuentan respecto del paso inmediatamente anterior.

| Ruido | Selector | Banco | DP | Directa | Inversa: recupera / pierde | Final |
|---|---|---|---:|---:|---:|---:|
| 3,125 % | 4.5 | Burg | 921 | 674 | 162 / 152 | 684 |
| 3,125 % | 4.5 | LPC-E | 905 | 720 | 189 / 70 | 839 |
| 3,125 % | D | Burg | 903 | 658 | 164 / 145 | 677 |
| 3,125 % | D | LPC-E | 895 | 679 | 220 / 71 | 828 |
| 100 % | 4.5 | Burg | 203 | 215 | 42 / 18 | 239 |
| 100 % | 4.5 | LPC-E | 184 | 184 | 51 / 39 | 196 |
| 100 % | D | Burg | 202 | 220 | 49 / 20 | 249 |
| 100 % | D | LPC-E | 195 | 187 | 48 / 39 | 196 |

Al 3,125 %, con 4.5 el saldo E menos Burg pasa de −16 a +46 y después
a +155. Con D pasa de −8 a +21 y a +151. Ambos bancos acaban por debajo
de sus aciertos DP en esta condición. Al 100 %, con 4.5 el saldo es
−19, −31 y −43; con D, −7, −33 y −53. No conviene interpretar la mejora
relativa de un banco como mejora absoluta del suavizado.

### Explosión, 3,125 %, tramas 8–10

Contraste, 240 observaciones por fila. Medias en Hz sobre detecciones,
excepto K, que excluye los reinicios. Δ→ es directa menos DP y Δ← es
inversa menos directa. El ancho corresponde al polo de F3 elegido por DP.

| Selector | Banco | Detectadas | Aciertos DP → directa → final | Ancho | K | Error DP | Δ→ | Δ← | Error final | MAE final |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4.5 | Burg | 239 | 206 → 133 → 40 | 358,0 | 0,440 | +55,6 | −73,4 | +242,7 | +224,8 | 224,8 |
| 4.5 | LPC-E | 240 | 206 → 134 → 178 | 173,3 | 0,524 | +5,6 | −61,0 | +119,7 | +64,3 | 83,4 |
| D | Burg | 239 | 199 → 122 → 50 | 358,6 | 0,432 | +68,5 | −77,1 | +238,9 | +230,2 | 230,2 |
| D | LPC-E | 240 | 202 → 120 → 183 | 183,6 | 0,507 | −1,4 | −60,6 | +125,6 | +63,6 | 81,2 |

Con 4.5 las 199 detecciones fallidas de Burg terminan **por encima** de
la tolerancia. En E son 56 por encima y 6 por debajo. No es sólo un cambio
de unos pocos Hz alrededor del umbral. La corrección media inversa es
positiva en ambos bancos, pero en Burg supera el doble de la de E.

En las **122 conservaciones de E** identificadas en 4.10.1 (ambos acertaban
en DP y sólo E acierta al final), el MAE inicial de Burg es 35,2 Hz y el de
E 36,5 Hz. La directa deja 87 y 76 aciertos, respectivamente. La inversa
desplaza en promedio +244,2 Hz y +116,5 Hz. Con D, en las 111 conservaciones,
los desplazamientos son +246,2 y +122,7 Hz. Este subconjunto se seleccionó
por el desenlace; la tabla anterior incluye todas las observaciones.

### Separar anchos y contexto

Cada banco conserva su terna DP y sus cortes originales. Para el diagnóstico
se toma la intersección de los dos tramos que contienen el centro. Sin
cruzar cortes, se vuelve a ejecutar el suavizador en el intervalo común,
primero con anchos propios, luego sustituyendo sólo la serie de anchos de
F3 por la del otro banco. Los anchos de F1 y F2 y la protección siguen
siendo del receptor. La referencia no decide ningún intercambio.

Aciertos en el tramo común, **no** totales sobre el panel sin recortar:

| Inicio, ruido, tramas | Selector | Pares | Burg propio → ancho E | E propio → ancho Burg |
|---|---|---:|---:|---:|
| Explosión, 3,125 %, 8–10 | 4.5 | 239 | 42 → 146 | 173 → 66 |
| Explosión, 3,125 %, 8–10 | D | 239 | 50 → 149 | 179 → 71 |
| Fricación, 100 %, 8–13 | 4.5 | 464 | 164 → 155 | 127 → 134 |
| Fricación, 100 %, 8–13 | D | 464 | 167 → 155 | 123 → 129 |

En la primera fila, usar los anchos de E aporta 104 aciertos sobre las
mediciones de Burg y 107 sobre las de E. Promediar los dos órdenes de
sustitución atribuye **105,5** del saldo +138 a los anchos, 25,5 al receptor,
7 al contexto exterior y 0 a detecciones no compartidas. Son contribuciones
aritméticas, no medias tramas observadas. Con D: 103,5 + 25,5 + 4 + 0 = 133.

La varianza de medición media R en la primera fila pasa de 5.578 Hz² en
Burg a 1.573 Hz² en E. K depende además de la covarianza predicha: no se
deduce a partir del ancho medio. El intercambio cambia **toda la secuencia**
de R, incluida la inicialización; no separa todavía el centro del futuro.

### Fricación, ruido completo, tramas 8–13

Con entrada débil y 4.5, en 480 observaciones hay 144 frente a 110 aciertos
DP, 149 frente a 108 directos y 170 frente a 123 finales (Burg y E).
La regresión ya existe antes del filtro. En 341 de 464 pares detectados
los límites difieren; el futuro medio disponible es 4,59 y 4,10 tramas
frente a 19,15 y 18,83 en la explosión anterior. Hay 50 y 40 tramas
aisladas sin contexto temporal. Una frontera puede venir de F1 o F2,
no sólo de F3. El saldo de −47 se descompone en −29 del receptor, −8
de los anchos, −12 del contexto y +2 no compartidos. Con D el saldo es
−62 (−35, −9, −20, +2). Recortar el tramo cambia la inicialización y el
futuro utilizado, no identifica el efecto de eliminar un corte en particular.

**Exploración:** en explosión al 3,125 % (8–10, n=480), el saldo final es
+206 / +195 con 4.5 / D y la contribución de anchos +160 / +139,5. En
fricación al 100 % (8–13, n=960), el saldo es +5 / +5, no la pérdida del
contraste. Cambian longitudes y semillas. No hay evidencia para aplicar
una corrección universal o inferir rendimiento en hablantes reales.

## Barrido de control

Contraste, 4.5 / D. Saldo de E sobre Burg al final y su componente de
anchos. No se suman niveles ni selectores. Cada limpio tiene n=48; cada
condición ruidosa n=960.

| Entrada | Amplitud de ruido | Saldo final | Componente de anchos |
|---|---:|---:|---:|
| −12 dB | 0 % | +4 / +5 | +7,5 / +4,5 |
| −12 dB | 3,125 % | +155 / +151 | +131 / +130 |
| −12 dB | 6,25 % | +58 / +60 | +48 / +49 |
| −12 dB | 9,375 % | +19 / +4 | +16 / +10 |
| −12 dB | 12,5 % | −10 / −14 | −9 / −8,5 |
| −12 dB | 100 % | −43 / −53 | −11 / −13,5 |
| 0 dB | 0 % | +2 / +1 | +5 / +6,5 |
| 0 dB | 100 % | −37 / −18 | −10 / −14 |

## Método y reproducción

1. Reconstruir las mezclas de 4.10. Repetir sólo los dos bancos y los
   selectores congelados. Las mediciones son las frecuencias DP en Hz.
   Los tramos se interrumpen por huecos o saltos estrictamente mayores de
   350 Hz en cualquier formante. No reiniciar en el borde de la evaluación.
2. Para cada tramo de F3, x = [frecuencia, velocidad], F = [[1, dt], [0, 1]],
   dt = 0,01 s, g = [dt²/2, dt], Q = 4·10⁹ ggᵀ y R = clip((ancho/5)²,
   100, 14.400). Inicializar x con la primera medición y velocidad cero,
   P = diag(R, 10⁶). Predecir x⁻ = Fx y P⁻ = FPFᵀ + Q. La innovación es
   y − x⁻[0], S = P⁻[0,0] + R, K = P⁻[:,0]/S. Actualizar x sumando K
   por la innovación y P restando K P⁻[0,:] a P⁻; simetrizar. Verificar
   que la posición directa menos y es (K[0]−1) por la innovación.
3. Usar la inversa original con ganancia J = PFᵀ(FPFᵀ+Q)⁻¹. Desde el
   penúltimo punto sumar J por la diferencia entre el estado suavizado
   siguiente y la predicción siguiente. Medir el cambio respecto de la
   directa **antes** de la protección conjunta. Comprobar la salida
   protegida exacta en toda la señal y cada prefijo puntuado de la directa
   con tolerancia 1e−8 Hz.
4. En pares detectados, XY es el número de aciertos del receptor X con
   anchos de Y en el tramo común (B = Burg). Anchos = ((BE−BB)+(EE−EB))/2;
   receptor = ((EB−BB)+(EE−BE))/2. Contexto = saldo original compartido
   menos (EE−BB). Añadir el saldo sin detección conjunta. En los CSV
   `b_swap` = BE y `e_swap` = EB. El receptor incluye la trayectoria de
   mediciones y, si interviene la protección, la terna completa.
5. Para leer totales elegir partición, entrada, paso y selector con
   `onset=region=subset=all`. Para los focos cambiar inicio y región.
   `step` es el numerador sobre 32. Los grupos se solapan. `start/end`
   cuentan centros en los extremos; `left_jump/right_jump` cuentan centros
   cuyo tramo está limitado por salto, no cortes únicos. Las columnas de
   ganancia e innovación excluyen reinicios. Las tramas no son independientes.

Desde la raíz, en directorios nuevos:

```sh
set -eu
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -q
for n in 6 5; do
  d="trained_models/replay4102_$n"
  .venv/bin/python -B scripts/audit_f3_kalman.py "$d" --workers "$n"
  .venv/bin/python -B scripts/summarize_f3_kalman.py "$d"
  for f in frames stages paired; do
    cmp "$d/$f.csv" "docs/formant_kalman_${f}_4102.csv"
  done
done
```

[Diagnóstico](../signal_lab/f3_kalman.py) · [Reproducción](../scripts/audit_f3_kalman.py) ·
[Agregación](../scripts/summarize_f3_kalman.py) · [Pruebas](../tests/test_f3_kalman.py).
Se reprodujeron las 70.272 filas de controles y 2.638 grupos de trayectorias
anteriores. Las dos ejecuciones generaron archivos idénticos: 2.782 resúmenes
por banco y 1.391 comparaciones pareadas.

**Siguiente experimento propuesto:** en los mismos intervalos comunes,
separar los anchos de F3 del pasado, centro y futuro con las ocho combinaciones
de sustitución. Medir por separado el efecto en la directa y la inversa.
El futuro no debe alterar la directa. No ajustar Q, R ni los cortes.
