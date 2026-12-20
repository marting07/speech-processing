# 4.7.2: desplazamiento y pérdida de polos LPC bajo ruido

**Mantener los cuatro órdenes y el seguimiento 4.5 congelados.** El orden 12
aporta casi toda la cobertura de F2 de /u/ a 10 dB, pero no resuelve su
desplazamiento. Para F3 de /u/ y /o/ hay una contribución considerable
de otros órdenes. No se evaluó ningún cambio de umbral ni de reconocedor.

## Presencia de candidatos

Número de tramas con al menos un polo admitido a ±100 Hz del objetivo
sintético. No se exige una terna ni que el seguidor lo elija. Comparar las
columnas sobre las mismas tramas, sin sumarlas. La unión cuenta cada trama
una vez. En limpio la unión cubre todas las tramas para ambos formantes.

| SNR | Vocal | Rol | Tramas | LPC 6 | LPC 8 | LPC 10 | LPC 12 | Unión |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 20 | Todas | F2 | 4.800 | 1.010 | 2.845 | 4.075 | 4.498 | 4.657 |
| 20 | Todas | F3 | 4.800 | 368 | 1.682 | 2.089 | 2.406 | 3.086 |
| 10 | Todas | F2 | 4.800 | 160 | 1.161 | 1.938 | 2.950 | 3.348 |
| 10 | Todas | F3 | 4.800 | 98 | 715 | 1.059 | 1.502 | 2.264 |
| 20 | /u/ | F2 | 960 | 1 | 8 | 445 | 847 | 869 |
| 20 | /u/ | F3 | 960 | 4 | 101 | 114 | 247 | 368 |
| 20 | /o/ | F2 | 960 | 1 | 390 | 891 | 913 | 939 |
| 20 | /o/ | F3 | 960 | 1 | 185 | 146 | 262 | 438 |
| 10 | /u/ | F2 | 960 | 1 | 4 | 9 | 188 | 190 |
| 10 | /u/ | F3 | 960 | 18 | 87 | 143 | 253 | 356 |
| 10 | /o/ | F2 | 960 | 0 | 4 | 239 | 733 | 760 |
| 10 | /o/ | F3 | 960 | 22 | 60 | 187 | 216 | 375 |

En /u/ a 10 dB, 178 de las 190 tramas cubiertas en F2 dependen
exclusivamente del orden 12. En la parte estable sólo 137 de 672
tienen candidato; 136 dependen exclusivamente de ese orden. De las
535 restantes, 499 no tienen polo estable cercano y 36 sólo tienen
polos cercanos demasiado anchos. No es sólo un problema de transición.

Para F3 a 10 dB, la unión añade 103 tramas en /u/ y 159 en /o/ respecto
de LPC 12. Que haya un candidato no garantiza su identificación correcta.

## Relación con los fallos finales de 4.7.1

La siguiente tabla condiciona a **acierto final en limpio y fallo
final en ruido**. No es el mismo denominador que perder un candidato
de un orden. Se muestran las primeras barreras de la unión. La última
columna incluye falta de terna, bloqueo del rol, asignación o suavizado.

| SNR | Vocal | Rol | Pérdidas nuevas | Máscara | Sin polo cercano | Ancho >600 Hz | Con candidato |
|---|---|---|---:|---:|---:|---:|---:|
| 20 | Todas | F2 | 410 | 0 | 47 | 37 | 326 |
| 20 | Todas | F3 | 2.178 | 2 | 742 | 613 | 821 |
| 10 | Todas | F2 | 1.936 | 17 | 946 | 248 | 725 |
| 10 | Todas | F3 | 3.480 | 45 | 1.285 | 875 | 1.275 |
| 10 | /u/ | F2 | 816 | 12 | 623 | 68 | 113 |
| 10 | /u/ | F3 | 864 | 28 | 312 | 228 | 296 |
| 10 | /o/ | F2 | 303 | 5 | 118 | 27 | 153 |
| 10 | /o/ | F3 | 838 | 17 | 257 | 271 | 293 |

Todas las pérdidas nuevas clasificadas como range_bw en 4.7.1 tenían
polos en el rango de frecuencia, pero todos los cercanos en rango
superaban 600 Hz de ancho. Ninguna se explicó por el límite inferior de
10 Hz, soporte espectral o falta de solución numérica. Admitir un polo
ancho no garantiza recuperar el acierto: también puede competir con
otros formantes. No se simuló esa modificación.

## Movimiento en el plano complejo

Se aplicó el [protocolo previo](formant_motion_protocol_472.md).
Para una raíz estable del semiplano superior, r = |z|, θ = arg(z),
f = fs θ/(2π) y B = −fs ln(r)/π. En cada orden se ancla el candidato
limpio admitido más cercano al objetivo. Se compara con el polo ruidoso
estable sin filtrar sólo si son vecinos mutuos únicos en frecuencia.
Se usa ruido menos limpio. Un radio menor corresponde a mayor ancho.

**Condicionado a perder el candidato de LPC 12 a 10 dB.** Las medias sólo
describen las parejas; el ángulo absoluto es la media de |Δθ|, no el
valor absoluto de la media. Cruces cuenta las parejas que superan 600 Hz
aunque se hayan alejado más de 100 Hz del objetivo.

| Vocal | Rol | Parejas / pérdidas | Δf Hz | Δθ grados | Media abs. Δθ | Δr | ΔB Hz | Cruces |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| /u/ | F2 | 587 / 772 | +196,8 | +8,85 | 9,23 | −0,1375 | +421,3 | 209 |
| /o/ | F2 | 161 / 217 | +102,5 | +4,61 | 7,24 | −0,1041 | +305,5 | 30 |
| /u/ | F3 | 524 / 707 | +37,5 | +1,69 | 8,39 | −0,1015 | +307,9 | 106 |
| /o/ | F3 | 600 / 744 | +12,4 | +0,56 | 7,66 | −0,1067 | +324,1 | 151 |

Para F2 de /u/ se observa desplazamiento predominantemente ascendente
incluso en la parte estable (+192,3 Hz en 434 de 535 pérdidas con pareja).
No extrapolar a las pérdidas sin pareja. En F3 de /o/ la media firmada
pequeña oculta un desplazamiento absoluto medio de 170,3 Hz.

## Indicios de convergencia

Se requieren dos anclas limpias ordenadas y distintas. Deben compartir
en ruido un único vecino más próximo, situado estrictamente entre ellas,
sin otro polo estable en el intervalo ampliado 100 Hz por lado. En una
prueba adicional su banda f ± B/2 debe contener ambas anclas.

| F1-F2 a 10 dB | LPC 6 | LPC 8 | LPC 10 | LPC 12 |
|---|---:|---:|---:|---:|
| /u/: vecino compartido / elegibles | 598/918 | 827/918 | 570/918 | 115/918 |
| /u/: además cubre ambas | 295 | 62 | 19 | 3 |
| /o/: vecino compartido / elegibles | 880/943 | 761/943 | 203/943 | 2/899 |
| /o/: además cubre ambas | 70 | 9 | 1 | 0 |

En LPC 12, ninguna de las dos vocales presentó el patrón F2-F3 a 10 dB.
Un vecino compartido puede aparecer por pérdida de una resonancia, no
necesariamente por fusión. Las parejas por cercanía tampoco establecen
identidad física entre raíces de polinomios diferentes.

## Reproducción y controles

El [módulo de geometría](../signal_lab/formant_motion.py) reconstruye
los cuatro órdenes antes de consultar los objetivos. El [evaluador](../scripts/audit_formant_motion.py)
verifica por trama la unión con 4.7.1 y coteja sus 342 filas, además de
verificar la cadena de [huellas](formant_origins_471.sha256) antes y
después. Sólo se usan las 240 configuraciones sintéticas de 4.7, con
ruido pareado, 8 kHz, 30/10 ms, 6 tramas de transición y 14 estables.
Ni las ventanas ni las condiciones de ruido son réplicas independientes.

Desde la raíz, con salidas nuevas:

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -B -m unittest discover -s tests
.venv/bin/python -B scripts/audit_formant_motion.py trained_models/replay472
.venv/bin/python -B scripts/audit_formant_motion.py trained_models/repeat472
diff -qr trained_models/replay472 trained_models/repeat472
for f in availability linked motion convergence; do
  cmp "trained_models/replay472/$f.csv" "docs/formant_motion_${f}_472.csv"
done
```

- [Disponibilidad](formant_motion_availability_472.csv): exclusive cuenta
  tramas respaldadas por un solo orden; noisy = retained + gained.
- [Pérdidas finales](formant_motion_linked_472.csv): new incluye todas las
  pérdidas nuevas, las demás columnas sólo las que no tenían candidato.
- [Desplazamientos](formant_motion_motion_472.csv): retained/lost indica
  disponibilidad en el orden, no necesariamente del mismo polo. Las medias
  se dejan vacías sin parejas. No sumar los cortes voiced y sus regiones.
- [Convergencias](formant_motion_convergence_472.csv): left_loss y
  right_loss se restringen a shared y pueden solaparse.
- [Pruebas](../tests/test_formant_motion.py): barreras, empates, geometría,
  convergencia, órdenes complementarios, paridad y protección de salidas.

**Siguiente diagnóstico:** estudiar en F2 de /u/ si los desplazamientos
ascendentes de LPC 12 coinciden con cambios en el contraste espectral
local del pico y con la relación señal/ruido en esa banda, comparando
tramas retenidas y perdidas sin tocar filtros ni órdenes.
