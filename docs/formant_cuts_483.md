# 4.8.3: ¿conviene reiniciar cada formante por separado?

**Conservar los cortes compartidos de 4.5 y D.** Los cortes independientes
reducen los saltos de salida y mejoran F1, pero empeoran el acierto de F2
y el de la terna. Impedir únicamente que un salto exclusivo de F3 reinicie
F2 tampoco supera la referencia. Ninguna de las cuatro comparaciones cumple
los criterios previos para recomendar réplica. No se modificó el seguimiento.

## Comparación principal

720 señales sintéticas de desarrollo a 8 kHz, 240 configuraciones en limpio,
20 y 10 dB. Por señal se puntúan 6 tramas de transición y 14 estables. En
cada fila hay 14.400 tramas, 14.292 detecciones y 12.820 pares adyacentes
válidos dentro de región. Acierto conjunto: F1, F2 y F3 dentro de ±100 Hz
de las referencias, sin excluir del denominador las 108 omisiones. No es
precisión de reconocimiento de palabras.

| Ruta | Cortes | Aciertos | % | Gana | Pierde | Saldo | Saltos | Guardas |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4.5 | Compartidos | 7.981 | 55,42 | 0 | 0 | 0 | 792 | 0 |
| 4.5 | Independientes | 7.961 | 55,28 | 53 | 73 | −20 | 784 | 19 |
| 4.5 | Control F2 | 7.971 | 55,35 | 30 | 40 | −10 | 785 | 15 |
| D | Compartidos | 7.982 | 55,43 | 0 | 0 | 0 | 710 | 0 |
| D | Independientes | 7.970 | 55,35 | 52 | 64 | −12 | 704 | 22 |
| D | Control F2 | 7.972 | 55,36 | 26 | 36 | −10 | 706 | 13 |

Las ganancias y pérdidas se miden contra los cortes compartidos **de la
misma ruta DP**. Saltos cuenta pares con al menos un cambio de salida
mayor de 350 Hz, no reinicios del filtro. Guardas cuenta ternas suavizadas
inválidas que se sustituyeron completas por la medición DP; ninguna
quedó inválida. Agregando los tres niveles de ruido por configuración,
los cortes independientes mejoran/empatan/empeoran en 25/175/40 para
4.5 y 27/179/34 para D. No hay 14.400 réplicas independientes.

## Qué cambia en F2

| Ruta y política | Saldo F1 | Saldo F2 | Saldo F3 | MAE F1 (Hz) | MAE F2 (Hz) | MAE F3 (Hz) |
|---|---:|---:|---:|---:|---:|---:|
| 4.5 compartida | 0 | 0 | 0 | 27,60 | 143,26 | 214,69 |
| 4.5 independiente | +41 | −34 | +5 | 27,29 | 143,30 | 214,58 |
| 4.5 control F2 | 0 | −27 | 0 | 27,60 | 143,32 | 214,69 |
| D compartida | 0 | 0 | 0 | 25,54 | 137,49 | 206,27 |
| D independiente | +33 | −14 | +9 | 25,21 | 137,61 | 206,14 |
| D control F2 | 0 | −11 | 0 | 25,54 | 137,63 | 206,27 |

Los saldos por formante no se suman para obtener aciertos conjuntos.
El MAE sólo usa detecciones. En el control se evitan 573 reinicios de F2
en 4.5 y 493 en D. En 4.5 F2 gana 130 tramas y pierde 157; sólo 30 y
40 respectivamente cambian la terna de fallo a acierto o al revés.
En D son 116 y 127, con 26 y 36 cambios conjuntos. En este control F1
y F3 conservan exactamente sus aciertos por trama. Sus valores pueden
variar tras la guarda, aunque no cambien antes de ella.

| Saldo de aciertos conjuntos | /a/ | /e/ | /i/ | /o/ | /u/ | Limpio | 20 dB | 10 dB | Transición | Estable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4.5 independiente | −5 | −7 | −15 | +2 | +5 | −3 | +4 | −21 | −17 | −3 |
| 4.5 control F2 | −6 | −2 | −6 | +4 | 0 | +2 | +3 | −15 | −8 | −2 |
| D independiente | −5 | 0 | −17 | +5 | +5 | −2 | +5 | −15 | −13 | +1 |
| D control F2 | −6 | 0 | −10 | +4 | +2 | +2 | +4 | −16 | −7 | −3 |

Vocal, ruido y región son tres desgloses del mismo saldo, no grupos
que deban sumarse entre sí. La mayor regresión por vocal es /i/. A
10 dB en /i/ los cortes independientes pierden en saldo 12 aciertos
conjuntos para 4.5 y 15 para D, aun cuando el MAE de F2 baja de 370,14
a 368,26 Hz y de 385,99 a 384,55 Hz respectivamente. Menor error medio
no garantiza más tramas dentro del margen.

## Volver a los 108 casos de 4.8.2

Sólo aquí se compara **D frente a 4.5 con la misma política**. Los casos
se seleccionaron previamente por el resultado compartido y la igualdad
de la terna central, no son una muestra nueva.

| Evento original | Política | Persiste | Ambos aciertan | Ambos fallan | Se invierte |
|---|---|---:|---:|---:|---:|
| 70 pérdidas | Independiente | 63 | 4 | 3 | 0 |
| 70 pérdidas | Control F2 | 64 | 3 | 3 | 0 |
| 38 ganancias | Independiente | 33 | 3 | 2 | 0 |
| 38 ganancias | Control F2 | 34 | 2 | 2 | 0 |

En /i/, configuración 124 a 10 dB, ambas alternativas recuperan para D
las tramas 16 a 18: el salto de F3 ya no corta el historial de F2. Pero
en las configuraciones 130 (trama 13) y 133 (trama 8) a 20 dB desaparece
la diferencia porque ahora **también falla 4.5**. En /u/ persisten las
ocho pérdidas y las dos ganancias. Los cinco aciertos netos adicionales
por ruta en /u/ con cortes independientes se obtienen fuera de esos casos.

**Siguiente contraste recomendado:** investigar en las transiciones de /i/
a 10 dB cuándo el historial de F2 anterior a un salto exclusivo de F3
ayuda y cuándo perjudica. Comparar medición DP, predicción, innovación
y corrección hacia atrás en ganancias, pérdidas y controles sin cambio,
sin ajustar umbrales. No asumir que basta con suprimir el reinicio.

## Reproducción

[Protocolo previo](formant_cuts_protocol_483.md) · [Huellas de 4.8.2](formant_context_482.sha256) ·
[Módulo](../signal_lab/formant_cuts.py) · [Evaluador](../scripts/benchmark_formant_cuts.py) ·
[Pruebas](../tests/test_formant_cuts.py).

1. Inferir sobre la onda completa con la ventana de 30 ms y paso de 10 ms.
   Recuperar la trayectoria DP y sus anchos, sin conocer las referencias.
2. En cada intervalo sin huecos marcar saltos estrictamente mayores de
   350 Hz entre mediciones. En shared usar la unión para los tres canales;
   en independent usar la máscara propia; en spare_f2 conservar la unión
   para F1 y F3 y usar sólo la unión de F1 y F2 para reiniciar F2.
3. Ejecutar el mismo filtro de Kalman y la pasada hacia atrás en cada
   intervalo, tomar la columna del formante y recombinar. Verificar
   separación mínima de 180 Hz, finitud y límites de 100 y 3750 Hz.
   Comparar shared exactamente con la salida anterior antes de puntuar.
4. Ejecutar desde la raíz con dos directorios nuevos:

```sh
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests
.venv/bin/python -B scripts/benchmark_formant_cuts.py trained_models/replay483
.venv/bin/python -B scripts/benchmark_formant_cuts.py trained_models/repeat483
diff -qr trained_models/replay483 trained_models/repeat483
for f in joint roles decision events; do
  cmp "trained_models/replay483/$f.csv" "docs/formant_cuts_${f}_483.csv"
done
```

Dos ejecuciones idénticas, con cotejo de las 1.444 filas de 4.8 y los
108 eventos de 4.8.2. Pasaron las 488 pruebas. Sólo se utilizó el panel
sintético de desarrollo; no se infiere generalización a voz real.

- [Conjuntos](formant_cuts_joint_483.csv): 432 filas. Voiced suma las dos
  regiones sin crear un par entre ellas.
- [Formantes](formant_cuts_roles_483.csv): 1.296 filas. Resets cuenta
  cortes de entrada y jumps saltos de salida dentro de cada región.
- [Criterios](formant_cuts_decision_483.csv): cuatro comparaciones con
  su propio control compartido, sin redondear para decidir.
- [Eventos](formant_cuts_events_483.csv): 108 claves de la etapa anterior.
  Kept significa que ambos aciertan y miss que ambos fallan.
