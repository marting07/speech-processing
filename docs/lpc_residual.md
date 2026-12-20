# Energía residual LPC dentro y fuera de F3

En transiciones sintéticas a 20 dB, cuando MDL eligió 10 y solo el orden 8
tenía un polo cercano a F3, **el orden 10 redujo la energía residual total pero
la aumentó en F3 ±100 Hz en 763 de 788 tramas (96,8 %)**. El ahorro provino
principalmente del ruido aditivo fuera de esa banda. No significa que se hayan
identificado dos coeficientes dedicados al ruido ni que el orden 8 sea siempre
mejor. Se estudian residuos de predicción, no la energía acústica de la vocal,
la calidad de una señal reconstruida ni la precisión del reconocedor.

![Energía residual y aportes de señal y ruido](lpc_residual.png)

## Comparación principal

[Reproducción](lpc_residual_replay.csv) del panel de réplica de la
[auditoría de polos](lpc_geometry.md) y [panel nuevo](lpc_residual_new.csv).
El evento de pérdida se define **en la misma trama**: existe raíz estable a
±100 Hz de la F3 verdadera con orden 8 pero no con 10. Es anterior a los
filtros de candidatos, asociación o Kalman. El grupo principal además exige que
MDL haya elegido 10 entre 6, 8, 10 y 12. Por construcción favorece una reducción
global del error con 10; el signo local, la atribución y la repetición con otro
ruido no se usan para seleccionarlo.

Cada trama usa como unidad el 1 % de la energía residual **total** de la
mezcla con orden 8. Se promedian las diferencias emparejadas, no las energías
absolutas entre señales. Positivo = ahorro con 10. El denominador común permite
sumar regiones y componentes. No es un cambio porcentual relativo a cada banda.

| Transiciones a 20 dB, pérdida con MDL=10 | Reproducción | Nuevo |
|---|---:|---:|
| Tramas seleccionadas / tramas con MDL=10 | 673/1335 | 788/1417 |
| Señales con alguna pérdida | 52/72 | 53/72 |
| Baja total y sube dentro | 656/673 | 763/788 |
| Señales donde ocurre en más de la mitad de sus pérdidas | 51/52 | 50/53 |
| Dentro con 8 / con 10 | 3,77 / 5,10 | 3,86 / 5,17 |
| Fuera con 8 / con 10 | 96,23 / 85,44 | 96,14 / 84,62 |
| Ahorro medio dentro | −1,33 | −1,31 |
| Ahorro medio fuera | +10,79 | +11,52 |
| Ahorro global medio / mediano | +9,46 / +8,92 | +10,21 / +9,48 |

El promedio de los cambios por debajo de F3 −100 Hz fue +5,00 y por encima de
F3 +100 Hz fue +6,52 en el panel nuevo. El exterior abarca mucha más banda:
la evidencia relevante es el **signo opuesto**, no que su magnitud sea mayor.

### ¿Qué aporta el ruido?

En las 788 pérdidas del panel nuevo, con los coeficientes estimados sobre la mezcla:

| Componente del residuo | Dentro | Fuera | Total |
|---|---:|---:|---:|
| Señal sintética sin ruido añadido | −0,38 | −1,64 | −2,02 |
| Ruido añadido | −1,04 | +12,79 | +11,75 |
| Término cruzado | +0,10 | +0,37 | +0,47 |
| Mezcla | −1,31 | +11,52 | +10,21 |

Las diferencias de centésimas se deben al redondeo. El filtro de orden 10
redujo el residuo del ruido fuera de F3 a costa de más residuo de la señal
limpia. La mayor parte de la reducción del ruido se mantuvo al cambiar su
realización: +11,54 fuera y −1,25 dentro. Para la segunda mezcla, el cambio
medio fue +9,80 fuera, −1,67 dentro y +8,13 en total. En 721/788 tramas bajó
el total, en 703/788 bajó el total y subió dentro, y en 691/788 este último
patrón ocurrió con **ambos** ruidos (587/673 en la reproducción).

Es una comprobación con otra realización gaussiana al mismo SNR y la misma
vocal, no otra población ni una prueba de reconocimiento. Es compatible con
una respuesta al espectro del ruido tras el preénfasis, no solo con ajuste
a muestras particulares. No se volvieron a calcular polos para seleccionar
los casos de la segunda mezcla.

### Contrastes y sensibilidad

En todas las transiciones del panel nuevo a 20 dB donde MDL seleccionó 10:

| Presencia de polo a ±100 Hz | Tramas | Ahorro dentro | Ahorro fuera | Baja global y sube dentro |
|---|---:|---:|---:|---:|
| Solo 8 | 788 | −1,31 | +11,52 | 763 |
| Ambos | 146 | +1,37 | +5,93 | 36 |
| Solo 10 | 87 | +1,66 | +6,59 | 11 |
| Ninguno | 396 | −0,58 | +10,14 | 308 |

El aumento local tampoco identifica por sí solo una pérdida: aparece sin
polo cercano en ninguno de los dos órdenes. Sobre las 3456 tramas elegibles
sin condicionar por orden ni pérdida, el ahorro dentro fue −0,26 en transiciones
y +0,27 en sostenidas a 20 dB. En sostenidas con pérdida y MDL=10 ocurrió
el patrón en 204/220; allí la señal limpia **también** contribuyó al ahorro
exterior (+5,23), a diferencia de las transiciones.

| Semiancho espectral, mismas 788 pérdidas | Ahorro dentro | Ahorro fuera | Baja global y sube dentro |
|---|---:|---:|---:|
| 100 Hz | −1,31 | +11,52 | 763/788 |
| 200 Hz | −1,33 | +11,54 | 698/788 |
| 300 Hz | +0,19 | +10,01 | 396/788 |

Al ampliar a ±300 Hz desaparece el aumento medio. No debe extenderse el
resultado al entorno completo del tercer formante. En la reproducción los
cambios interiores fueron −1,33, −1,39 y +0,003 respectivamente. Cambiar la
banda de integración no cambia la tolerancia que define la pérdida.

| Transiciones, MDL=10 y pérdida, ±100 Hz | Ahorro dentro | Ahorro fuera | Baja global y sube dentro |
|---|---:|---:|---:|
| 30 dB | −0,79 | +7,14 | 15/20 |
| 20 dB | −1,31 | +11,52 | 763/788 |
| 10 dB | −1,27 | +12,41 | 595/617 |

En limpio no se presentó ese evento; no se asigna un cero artificial. Los
20 casos a 30 dB son pocos. Cuatro de las seis trayectorias aportaron 783 de
las 788 pérdidas a 20 dB. Las tramas solapadas y las réplicas no son ensayos
independientes. La F3 verdadera se usa solo para diagnóstico; no estaría
disponible para elegir el orden durante reconocimiento.

## Método reproducible

[Implementación](../scripts/audit_lpc_residual.py) · [Pruebas](../tests/test_lpc_residual.py)
· [Gráfica](../scripts/plot_lpc_residual.py)

1. Cada panel usa seis objetivos, sostenidos y con interpolación al siguiente
   (incluido el retorno al primero), tres F0, 500 ms, 8 kHz. El nuevo usa
   (712,1360,2690), (333,2220,3090), (482,932,2430), (473,1815,2750),
   (360,866,2360), (587,1575,2860) Hz, anchos 73/104/155 Hz y F0 107/171/227 Hz.
   Una versión limpia y cuatro réplicas por SNR global 30/20/10 dB: 468 versiones,
   22 464 tramas por panel antes del filtro de periodicidad. Se comparte ruido
   entre niveles de SNR. La reproducción comprueba las muestras y referencias
   exactas y 56 agregados previos de conteos y mediana de reducción.
2. Separar señal s y ruido centrado u. Mezcla m = s + u. Para contraste,
   generar v con semilla original + 30 000 000 y la misma energía que u.
   Escalar las cinco señales m, s, s+v, u y v por el mismo pico de m, sin
   saturar. Preénfasis 0,97, quitar media, Hamming de 240 muestras, salto 80.
   Solo la máscara periódica de m selecciona tramas. Aplicar Burg y MDL
   únicamente a m. Usar los mismos coeficientes por trama y orden para todas
   las componentes. No se ajusta otro LPC a la señal limpia.
3. Para cada orden p, calcular e[t] = x[t] + suma a[j] x[t−j] para t = 12…239
   en las tramas ya preparadas. Son los mismos 228 residuos de MDL. Sin otra
   ventana ni relleno, aplicar la FFT propia de Bluestein y normalizar por
   228. Usar 115 bins no negativos (35,09 Hz por bin); duplicar la potencia
   salvo DC y Nyquist. Verificar por Parseval que su suma da la media de e²
   y reproduce MDL(10) − MDL(8) con penalización 2 ln(228).
4. Por bin, la potencia de mezcla es |S|² + |U|² + 2 Re(S U*), donde S y U
   son los espectros normalizados de los residuos de señal y ruido. El cruce
   puede ser negativo; no se descarta. Repetir para v. Integrar los bins cuyo
   centro dista como máximo el semiancho indicado de F3 en el centro de la
   trama. El complemento incluye DC y Nyquist. La resolución discreta, el
   movimiento de F3 y la ventana limitan la localización frecuencial.
5. Para cada componente y banda calcular 100 (E8_banda − E10_banda) /
   E8_total_mezcla_original. Promediar sobre las mismas tramas de cada grupo.
   Se reportan medias y conteos, no intervalos de confianza.

Desde la raíz, comparar sin reemplazar ningún resultado:

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QT_QPA_PLATFORM=offscreen
.venv/bin/python -B scripts/audit_lpc_residual.py replay | cmp - docs/lpc_residual_replay.csv
.venv/bin/python -B scripts/audit_lpc_residual.py new | cmp - docs/lpc_residual_new.csv
.venv/bin/python -B scripts/plot_lpc_residual.py > /tmp/lpc_residual_preview.png
.venv/bin/python -B -m unittest discover -s tests -p test_lpc_residual.py
```

Los subconjuntos se solapan. Usar eligible para los totales por condición;
lost no exige que MDL elija 10, chosen10_lost sí. loss_target_i desglosa este
último grupo por punto inicial desde cero. half_hz es semiancho. p8 y p10 son
niveles; mix, source, noise y cross son ahorros. transfer es el ahorro sobre
la segunda mezcla, new_noise y new_cross sus términos variables. below y above
parten el ahorro de mix_out. median_total es la mediana, no la suma de medias.
total_down_inside_up y transfer_tradeoff cuentan los dos efectos simultáneos;
both_tradeoff es su intersección. clips_majority cuenta señales con mayoría
estricta dentro del subconjunto. Sin tramas las medias se dejan vacías.
