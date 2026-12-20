# 4.7.4: ruido de 2 a 4 kHz y F2 de /u/

**El ruido alto sí desplaza hacia arriba los polos emparejados de F2
de LPC 12, pero el cambio es mucho mayor al aumentar el ruido bajo.**
En la región estable, aumentar 10 dB el ruido alto movió la frecuencia
media entre +21 y +25 Hz según la banda baja; aumentar el ruido bajo
la movió entre +155 y +168 Hz según la banda alta. El cambio de
frecuencia firmado no siempre empeoró la distancia al ancla limpia.

## Intervención

Se siguió el [protocolo previo](formant_highband_protocol_474.md).
Se usaron las 48 configuraciones sintéticas de /u/ de 4.7 y seis mezclas
por configuración (288), además de sus 48 ondas limpias. No hay grabaciones
ni ajustes. La referencia sólo se consulta después de la inferencia.

1. Restar la señal limpia a la versión de 20 dB. Separar la FFT propia de
   2.560 muestras en |f| < 2 kHz y 2 kHz ≤ |f| ≤ 4 kHz. Conservar ambas
   mitades conjugadas y reconstruir por FFT inversa. Se altera el ruido
   de la onda completa, no sólo la región donde se puntúa.
2. Multiplicar cada banda por 10^((20−nivel)/20) y sumar ambas a la misma
   onda limpia. Las etiquetas **20, 15, 10 significan 0, +5, +10 dB de
   ruido** respecto del original de 20 dB. No son las SNR locales ni se
   exige una SNR total fija. La ganancia, las fases y la señal no cambian.
   Se validó la DFT compleja de cada mezcla y la reconstrucción de los
   controles 20/20 y 10/10 antes de reutilizar las ondas originales.
3. Ejecutar el seguimiento multiorden 4.5 sin cambios y auditar aparte
   los polos Burg 12. Un candidato es un polo admitido dentro de ±100 Hz
   de la referencia; un acierto es la salida suavizada dentro del mismo
   margen. Las omisiones son fallos. Ambos recuentos usan todas las tramas.
4. Medir geometría sólo con vecinos mutuos únicos de la misma ancla limpia
   en ambos extremos del contraste. No forzar identidades entre raíces.
   Se compara después menos antes, incluyendo el cambio del valor absoluto
   de la desviación frente a limpio. No restar las medias de dos celdas
   con parejas diferentes.

## Región estable

672 tramas por celda (14 por configuración). La SNR local se mide tras
el preénfasis 0,97 en ±100 Hz de la F2 sintética, con Hamming 240/80 a 8 kHz.

| Baja | Alta | SNR local F2 (dB) | Candidato F2 | Acierto F2 | Candidato F3 | Acierto F3 |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 20 | 16,30 | 661 | 630 | 177 | 137 |
| 20 | 15 | 16,30 | 626 | 517 | 196 | 112 |
| 20 | 10 | 16,29 | 608 | 390 | 293 | 139 |
| 10 | 20 | 6,31 | 214 | 154 | 51 | 0 |
| 10 | 15 | 6,30 | 213 | 150 | 139 | 19 |
| 10 | 10 | 6,30 | 137 | 72 | 194 | 63 |

### Cambio de geometría de F2

En cada fila se aumenta el ruido de una banda en 10 dB con la otra fija.
La columna «+ / −» cuenta configuraciones con media positiva o negativa,
no tramas. El ángulo se expresa en grados. El radio es adimensional.

| Banda modificada | Fija | Parejas | + / − | Δf Hz | Cambio de abs(Δf) Hz | Δángulo | Δradio | Δancho Hz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Alta | 20 | 646 | 48 / 0 | +24,99 | +0,63 | +1,12 | −0,0219 | +64,78 |
| Alta | 10 | 551 | 37 / 11 | +21,15 | +22,60 | +0,95 | −0,0306 | +98,67 |
| Baja | 20 | 580 | 48 / 0 | +168,37 | +105,37 | +7,58 | −0,0760 | +236,19 |
| Baja | 15 | 594 | 48 / 0 | +154,73 | +108,63 | +6,96 | −0,0668 | +206,39 |
| Baja | 10 | 565 | 48 / 0 | +166,47 | +128,79 | +7,49 | −0,0839 | +264,58 |

Con baja 20 el desplazamiento ascendente al subir la alta no equivale
a 25 Hz de deterioro: la distancia absoluta media al ancla sólo aumenta
0,63 Hz. Aun así, el ancho aumenta y el seguimiento pierde 241 aciertos
y recupera uno. En la última celda de esa comparación sólo 64 tramas
carecen de candidato F2. Por tanto **al menos 177 de las 241 pérdidas**
ocurren con un candidato cercano (241 − 64). Es una cota, no una
atribución automática a la ruta dinámica o a Kalman. La viabilidad de
ternas, otros órdenes y otros formantes también pueden cambiar.

Con baja 10 se pierden 89 aciertos y se recuperan 7 al subir la alta.
En F3, aumentar la alta incluso eleva la disponibilidad de candidatos.
F3 está en la banda intervenida; encontrar un polo próximo no demuestra
que sea la resonancia física ni que más ruido mejore la estimación.

### Aislamiento y sensibilidad

La separación es exacta hasta redondeo en la DFT de la onda completa,
no en ventanas cortas. Al subir el ruido alto con baja 20 y 10, la SNR
medida de 2 a 4 kHz tras el filtro cae 9,98 y 9,82 dB, respectivamente.
En F2 los cambios absolutos medios son 0,025 y 0,007 dB (máximos 0,293 y
0,118). El cociente entre la norma del cambio de los coeficientes
complejos de ruido en F2 y la norma inicial promedia 2,93 % y 0,93 %.
Estas comprobaciones distinguen conservación de potencia y de fase.

Al restringir el cambio absoluto de SNR local tras el filtro a ≤0,1 dB
quedan 642 y 671 tramas. El desplazamiento es +25,12 Hz (618 parejas) y
+21,18 Hz (550 parejas). La sensibilidad no sustituye la muestra completa.

En las 288 tramas de transición el cambio de SNR local puede alcanzar
7,37 dB porque F2 se acerca al corte. El cambio de frecuencia es +35,03
y +28,34 Hz; en el subconjunto de control es +30,34 y +28,64 Hz. La
región estable permite interpretar mejor el aislamiento de bandas.

## Alcance y reproducción

La intervención mide el efecto de escalar una banda de ruido en este
generador y este sistema congelado. No mantiene fija la energía total,
no separa el efecto del preénfasis y no demuestra el mismo comportamiento
en voz real. Las ventanas se solapan y cada configuración reutiliza una
realización de ruido. El filtrado por DFT completa es offline.

Se comprobaron las [huellas de 4.7.3](formant_energy_473.sha256) y
la cadena anterior, las 95 filas de /u/ de 4.7.3 y la repetibilidad de
las 24 celdas por región y rol y 28 comparaciones. Para repetir desde la
raíz, usar directorios nuevos:

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -B -m unittest discover -s tests
.venv/bin/python -B scripts/audit_formant_highband.py trained_models/replay474
.venv/bin/python -B scripts/audit_formant_highband.py trained_models/repeat474
diff -qr trained_models/replay474 trained_models/repeat474
for f in cells comparisons; do
  cmp "trained_models/replay474/$f.csv" "docs/formant_highband_${f}_474.csv"
done
```

[Intervención](../signal_lab/formant_highband.py) ·
[Evaluador](../scripts/audit_formant_highband.py) ·
[Pruebas](../tests/test_formant_highband.py) ·
[Celdas](formant_highband_cells_474.csv) ·
[Contrastes](formant_highband_comparisons_474.csv).

En celdas, la geometría se refiere a limpio. En contrastes es el cambio
pareado entre extremos. Los campos raw_f2 y pre_f2 siempre miden SNR de
F2, incluso en las filas de F3. local restringe por SNR de F2 para ambos
roles. mean_abs_relative y max_abs_relative son razones, no porcentajes.

**Próximo diagnóstico:** seguir individualmente las 241 pérdidas de F2
con baja 20. Separar falta de polo, descarte, bloqueo de la terna,
selección local, ruta temporal y suavizado. Comprobar si el cambio en
candidatos de F3 coincide con reasignaciones de F2 antes de diseñar
otra variante.
