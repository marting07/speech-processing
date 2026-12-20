# 5.4.4 | Diagnóstico del decodificador de la variante C

[Protocolo previo](vocoder_protocol_544.md) · [Huellas](vocoder_controls_544.sha256)
· [Recurrencias](../signal_lab/vocoder_paths.py) · [Evaluador](../scripts/audit_vocoder_paths.py)

## Diseño

Se comparan exactamente los paquetes de [5.4](vocoder_54.md) y de
[C en 5.4.3](vocoder_onset_543.md). No se entrena ni se cambian los
umbrales. C anula el tono de algunos inicios de racha, pero el efecto no
termina necesariamente en el bloque vetado. El oscilador interpola Hz entre
los centros que aún tienen tono, incluso a través de huecos. Su fase es
la integral acumulada de esa frecuencia. Si desaparece el primer centro
periódico, cambia también cómo se extrapola el tono hacia el pasado.

Los tres dígitos de cada ruta indican qué versión usar (0: 5.4, 1: C).

| Dígito | Componente |
|---|---|
| P | Fase integrada por trapecios, flujo Rosenberg y diferencia de flujo |
| D | Frecuencia interpolada del divisor de amplitud del pulso |
| M | Balance interpolado entre fuente periódica y ruido |

Para cada ruta, con frecuencia de muestreo Fs, nivel r, balance b y ruido z:

```text
pulso = diferencia(flujo(fase_P)) × Fs / (frecuencia_D × pi × sqrt(15/16))
excitación = r × (sqrt(b_M) × pulso + sqrt(1 - b_M) × z)
```

Se mantienen los niveles, el ruido de semilla 540001, el banco de
reflexiones y el desénfasis. Si C no conserva ningún centro con F0
positiva, su fase latente se toma de 5.4 para los cruces. Con balance
completamente sordo esa elección no afecta la salida. La ruta 000 debe
reproducir exactamente 5.4 y la 111 exactamente C en excitación, salida
cruda y salida final. Las demás son **controles**, no alternativas
listas para producción.

### Memoria y nivel

Manteniendo la excitación de C, se interviene justo después del centro
del bloque siguiente a cada veto, cuando termina la diferencia local de
balance. No hay intervención si no existe ese bloque. Antes de calcular
la muestra se sustituye por el estado de 5.4:

- `restore_lpc`: las 12 muestras previas del filtro todo polos, sin
  desénfasis, conservando la memoria del desénfasis de la trayectoria.
- `restore_de`: la última salida cruda del desénfasis, no la memoria LPC.
- `restore_both`: las dos memorias.

Las sustituciones no reescriben la señal cruda previa. Se recalcula la
ganancia RMS interpolada sobre la trayectoria completa; por ello sí puede
variar la salida final algo antes de una intervención. `gain54` combina
la salida cruda de C con las ganancias completas de 5.4. No se usa
protección de picos. Un trasplante de estado puede generar discontinuidades
y no es una propuesta de corrección.

### Reproducción

En la raíz, con destinos nuevos:

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_vocoder_paths.py'
.venv/bin/python scripts/audit_vocoder_paths.py trained_models/paths544_synthetic
# Sólo con el panel autorizado 4.6.2, MSWC español y FFmpeg:
.venv/bin/python scripts/audit_vocoder_paths.py trained_models/paths544_full --include-dev
```

- [Rutas](vocoder_paths_544.csv): cada ventana elegible se clasifica por
  acierto a ±5 % de los dos extremos. En una ruta se cuentan pérdidas de
  C recuperadas, ganancias de C conservadas, regresiones en aciertos
  compartidos y aciertos adicionales en fallos compartidos. Los primeros
  tres paneles forman el conjunto synthetic; no sumar las filas dos veces.
- [Localización](vocoder_timing_544.csv): distancia absoluta del centro
  de la ventana YIN al centro del veto más próximo, no al instante de
  inicio de la vocal. Se distingue ausencia de tono de error de frecuencia
  en el extremo que falló. Las ventanas se solapan y los niveles de ruido
  comparten señal seca.
- [Picos](vocoder_peaks_544.csv): sólo clips sin exceso en 5.4 y con
  exceso en C. Se toma el primer máximo absoluto de C en caso de empate.
  El pico de la ruta puede estar en otra muestra. En esa misma posición
  de C se verifica magnitud final = magnitud cruda × ganancia. Se publican
  agregados por panel, no identificadores ni grabaciones.

## Resultados y decisión

**La fase acumulada es el factor que más distingue las pérdidas de C en
este panel.** No basta con recuperar la historia del filtro. Se mantienen
5.4 y C intactas: ningún híbrido se instala en la aplicación. Las dos
ejecuciones completas produjeron los mismos tres CSV byte a byte y
reprodujeron los agregados congelados de ambos métodos.

### F0 en la salida

La tolerancia es ±5 %. En las 15.120 ventanas sintéticas se usa la curva
de diseño. En desarrollo sólo se evalúan las 2.515 ventanas con tono YIN
de entrada: es concordancia entre estimadores, no exactitud fonética.
C perdió 23 y ganó 6 aciertos sintéticos, perdió 14 y ganó 12 reales.

| Ruta | Sintético: aciertos | Recupera de 23 | Conserva de 6 | Real: aciertos | Recupera de 14 | Conserva de 12 |
|---|---:|---:|---:|---:|---:|---:|
| 000, referencia | 14.726 | 23 | 0 | 2.133 | 14 | 0 |
| 111, C | 14.709 | 0 | 6 | 2.131 | 0 | 12 |
| 011, fase de 5.4 | 14.727 | 23 | 1 | 2.133 | 13 | 1 |
| 101, divisor de 5.4 | 14.709 | 0 | 6 | 2.131 | 0 | 12 |
| 110, mezcla de 5.4 | 14.706 | 0 | 4 | 2.133 | 2 | 12 |
| Sólo memoria LPC de 5.4 | 14.702 | 0 | 4 | 2.125 | 1 | 12 |
| Sólo desénfasis de 5.4 | 14.710 | 2 | 6 | 2.127 | 0 | 12 |
| Ambas memorias de 5.4 | 14.708 | 1 | 5 | 2.125 | 0 | 12 |
| Sólo ganancia de 5.4 | 14.709 | 3 | 3 | 2.129 | 0 | 10 |

En 011 las 23 recuperaciones sintéticas se reparten en 13 limpias, 9 a
20 dB y 1 a 10 dB. Se pierden cinco ganancias de C sin perder aciertos
comunes. En desarrollo, 011 pierde además un acierto compartido y acierta
una ventana que ninguno de los extremos acertaba. El mismo total de 2.133
que en 5.4 no implica las mismas ventanas.

El cruce inverso 100, que sólo toma de C la fase, conserva las 23 pérdidas
sintéticas y 13 de las 14 reales. En cambio restaurar sólo la memoria
LPC introduce cinco pérdidas en aciertos comunes sintéticos y siete en
desarrollo. Estos contrastes no son efectos aditivos. No demuestran que
la memoria nunca importe: prueban una intervención en un instante concreto.

De las pérdidas sintéticas, 9 estuvieron a más de 20 y hasta 50 ms del
veto más próximo y 14 a más de 50 ms. Todas fueron errores de frecuencia,
no ausencias de detección. Por diseño, la primera ventana sintética empieza
a los 80 ms y su centro queda a unos 25 ms del último veto posible del
ataque. Por ello el cero en la franja de 0 a 20 ms no prueba robustez
inmediata. En desarrollo hubo 4, 2 y 8 pérdidas respectivamente en las
tres franjas; siete por ausencia y siete por desacuerdo de frecuencia.

### Dos excesos nuevos de C

Pico absoluto en cada uno de los dos clips que antes no excedían 1:

| Ruta | Sintético limpio | Desarrollo |
|---|---:|---:|
| 000 | 0,7921 | 0,9393 |
| 111 | 1,0066 | 1,2240 |
| 011 | 0,8135 | 0,9393 |
| 100 | 1,0122 | 1,2240 |
| Sólo memoria LPC de 5.4 | 1,0468 | 1,2240 |
| Sólo desénfasis de 5.4 | 0,8072 | 1,2240 |
| Ambas memorias de 5.4 | 0,9613 | 1,2240 |
| Sólo ganancia de 5.4 | 0,9885 | 0,9763 |

Los cuatro cruces con fase de C exceden 1 en ambos clips, mientras
que los cuatro con fase de 5.4 no. En el máximo sintético de C la
magnitud cruda 49,1605 multiplicada por 0,020475 dio 1,0066; con la
ganancia original 0,020108 queda en 0,9885. En el real, 96,0014 por
0,012749 dio 1,2240; con 0,010169 baja a 0,9763. Restaurar el estado
del desénfasis modificó el caso sintético pero no resolvió el real.

**No seleccionar sólo por esos dos clips.** La ruta 011 generó un exceso
en otro sintético limpio que ninguno de los dos extremos tenía, y volvió
a aparecer el exceso a 10 dB que C había resuelto. Quedaron 7 sintéticos
y 2 reales fuera de escala, frente a 6 y 3 con C y 6 y 2 con 5.4.
La transferencia de ganancias también produjo un exceso nuevo frente
a ambos controles. No hay evaluación perceptual ni generalización a
hablantes inéditos.

### Próxima prueba

Separar en el paquete experimental el permiso de emitir tono del dato de
F0 usado para propagar la fase. En los vetos de C conservar la frecuencia
candidata únicamente como estado latente, sin reactivar la excitación
periódica. Verificar que un decodificador autónomo reproduce 011 sin
acceder al paquete 5.4, medir el coste adicional y comparar por separado
la protección global de 5.4.2. No modificar el formato LPC1.
