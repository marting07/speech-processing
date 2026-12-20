# 4.8: cuatro variantes experimentales de Consensus

**Conservar 4.5.** Ninguna variante supera el criterio de réplica del
[protocolo previo](formant_consensus_protocol_48.md). D reduce los saltos
un 10,35 % y baja el error medio de los tres formantes. Sin embargo, gana
sólo una trama conjunta de 14.400, con retrocesos en /i/, /e/ y /u/.
No se modificó la aplicación ni se seleccionaron parámetros con este panel.

## Cambios de coste

La [implementación](../signal_lab/consensus_variants.py) recibe sólo la
onda. Reconstruye las [cinco contribuciones de 4.7.6](formant_consensus_476.md)
y sustituye únicamente las especificadas. Las letras son propias de 4.8.
No se cambian los polos Burg de órdenes 6, 8, 10 y 12, la periodicidad,
las ternas de separación mínima 180 Hz, el término MDL, el rango, la
continuidad, el desempate ni el suavizador. Las decisiones de ruta sí
pueden variar porque cambia el coste de observación.

1. Preparar la onda a 8 kHz con preénfasis 0,97, Hamming de 240 muestras
   y salto de 80. Para una banda con potencias P de la FFT propia,
   normalizar p = max(P/max(P), 10⁻¹²) por bin. Definir la planitud
   Q = exp(media(log p))/media(p), limitada a [0,1], y cero en silencio.
   Es una medida de uniformidad espectral, no una SNR conocida.
2. **A, ancho adaptativo:** multiplicar el coste original B/450 por
   1−Q/2. Usar todos los bins interiores de la trama, sin DC ni Nyquist.
   Una trama plana reduce hasta la mitad la penalización de polos anchos.
3. **B, respaldo por posición:** para cada rol reunir los polos que
   aparecen en esa posición en al menos una terna válida. Cada orden
   elegible distinto del del candidato aporta el máximo de
   max(0, 1−|Δf|/150) entre sus polos elegibles. Incluir en el divisor
   los órdenes elegibles con voto cero. Sustituir la suma antigua por
   −0,6 veces la media de esos votos; sin votantes, cero. Esto modifica
   tanto la elegibilidad como la escala del respaldo.
4. **C, contraste adaptativo:** multiplicar el término original
   −0,4 × clip(P100/max(P500,10⁻³⁰),0,3) por 1−Q/2. P100 y P500 son
   medias de potencia en ±100 y ±500 Hz del polo. Aquí Q es local, en
   ±500 Hz del polo, usando sólo bins disponibles. La adaptación limita
   la recompensa de contraste en vecindarios planos.
5. **D, combinación:** sumar al coste de 4.5 las diferencias de A, B
   y C respecto a ese mismo coste, antes de resolver una única ruta.
   No se promedian las salidas ni se usan frecuencias de referencia.

## Evaluación

El [evaluador](../scripts/benchmark_consensus_variants.py) usa el factorial
completo de [4.7](formant_controlled_protocol_47.md), no sólo los errores
investigados en 4.7.6. Son 240 configuraciones × limpio, 20 y 10 dB,
incluidas las cinco vocales. Sólo después de inferir se consultan las
frecuencias instantáneas de los polos sintéticos en el centro de la trama.

Se puntúan 6 tramas de transición y 14 estables por señal. Acierto
conjunto significa que F1, F2 y F3 están simultáneamente a ±100 Hz.
Las 108 omisiones cuentan como fallos. MAE sólo sobre las 14.292
detecciones. Saltos: pares con cambio >350 Hz en algún formante, de
12.820 pares válidos sin atravesar huecos ni fronteras. Misma máscara
y denominadores para todos los métodos.

| Método | Aciertos | % | Ganancias / pérdidas | MAE F1 Hz | MAE F2 Hz | MAE F3 Hz | Saltos |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4.5 | 7.981 | 55,424 | 0 / 0 | 27,60 | 143,26 | 214,69 | 792 |
| A | 7.976 | 55,389 | 14 / 19 | 28,14 | 144,14 | 213,09 | 774 |
| B | 7.976 | 55,389 | 92 / 97 | 25,33 | 139,37 | 209,49 | 731 |
| C | 7.962 | 55,292 | 39 / 58 | 27,58 | 137,78 | 212,28 | 772 |
| D | 7.982 | 55,431 | 138 / 137 | 25,54 | 137,49 | 206,27 | 710 |

### Aciertos conjuntos por vocal y ruido

La columna de 4.5 es el recuento original. Las demás son diferencias
en tramas frente a 4.5. Los cortes por ruido y vocal se solapan.

| Panel | Tramas | 4.5 | ΔA | ΔB | ΔC | ΔD |
|---|---:|---:|---:|---:|---:|---:|
| Limpio | 4.800 | 4.592 | 0 | −1 | 0 | −1 |
| 20 dB | 4.800 | 2.413 | 0 | −15 | −6 | −3 |
| 10 dB | 4.800 | 976 | −5 | +11 | −13 | +5 |
| /a/ | 2.880 | 1.804 | 0 | +28 | −9 | +25 |
| /e/ | 2.880 | 2.121 | +3 | −2 | −7 | −6 |
| /i/ | 2.880 | 1.793 | −3 | −12 | −4 | −19 |
| /o/ | 2.880 | 1.222 | −8 | −20 | −4 | +6 |
| /u/ | 2.880 | 1.041 | +3 | +1 | +5 | −5 |

D gana 12 tramas estables y pierde 11 de transición. Al agrupar los
tres niveles por configuración, mejora en 36, empata en 149 y empeora
en 55. La reducción de saltos no implica una mejora equivalente en
aciertos; el MAE puede bajar sin cruzar el umbral de ±100 Hz.

### F2 de /u/

| Método | Limpio / 960 | 20 dB / 960 | 10 dB / 960 | Total / 2.880 | MAE Hz | Saltos F2 |
|---|---:|---:|---:|---:|---:|---:|
| 4.5 | 903 | 766 | 89 | 1.758 | 369,97 | 120 |
| A | 903 | 763 | 91 | 1.757 | 373,56 | 117 |
| B | 903 | 770 | 103 | 1.776 | 357,71 | 114 |
| C | 903 | 776 | 108 | 1.787 | 353,21 | 122 |
| D | 903 | 788 | 105 | 1.796 | 343,97 | 119 |

D recupera 44 y pierde 6 aciertos de F2 en /u/. El saldo +38 se
reparte en +22 a 20 dB y +16 a 10 dB. Sin embargo, F3 pierde 15 netos
en esa vocal y el acierto simultáneo pierde 5. Los aciertos individuales
no son aditivos ni prueban que las pérdidas ocurran en las mismas tramas.
A 10 dB incluso el mejor recuento de F2 (C) es sólo 108/960.

## Decisión y límites

La regla previa exige más aciertos globales, no aumentar saltos ni
ningún MAE global y no perder aciertos conjuntos en ningún marginal por
vocal o SNR. A, B y C no mejoran el total. D falla en tres vocales y
dos niveles. No se declara una ganadora. Son datos sintéticos de
desarrollo reutilizados, no mediciones independientes ni resultados de
reconocimiento de palabras o voz real.

Antes de proponer otros pesos, conviene cruzar las ganancias y pérdidas
por combinación de F1, F2 y F3 de D frente a 4.5, en particular en /i/
y /u/. Distinguir un error muy reducido que sigue fuera de tolerancia de
un cambio de asignación que rompe un acierto conjunto.

## Reproducción

Desde la raíz con el entorno existente y directorios nuevos:

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -B -m unittest discover -s tests
.venv/bin/python -B scripts/benchmark_consensus_variants.py trained_models/replay48
.venv/bin/python -B scripts/benchmark_consensus_variants.py trained_models/repeat48
diff -qr trained_models/replay48 trained_models/repeat48
for f in joint roles decision; do
  cmp "trained_models/replay48/$f.csv" "docs/formant_consensus_${f}_48.csv"
done
```

Se verifica la [cadena de huellas](formant_consensus_476.sha256) antes y
después, la ruta y el suavizado originales por estímulo y las 100 filas
previas de 4.5. Las [pruebas](../tests/test_consensus_variants.py) cubren
planitud, votos, cambios aislados y combinados, silencio, huecos, empates,
contabilidad y criterios de réplica.

- [Resultados conjuntos](formant_consensus_joint_48.csv): joint100 exige
  los tres roles, upper100 sólo F2 y F3. voiced suma ambas regiones.
- [Resultados por formante](formant_consensus_roles_48.csv): aciertos,
  MAE y saltos de cada rol. No sumar all con sus desgloses.
- [Decisión](formant_consensus_decision_48.csv): saldo por configuración
  y criterios. replicate indica aptitud para réplica, no adopción.
