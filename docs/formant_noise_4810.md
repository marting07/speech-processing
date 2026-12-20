# 4.8.10: ¿se repite el error de F3 al cambiar el ruido?

**Se repite el error de F3, pero no suele repetirse su frecuencia.** En
las 52 tramas problemáticas originales de 4.5 y las 51 de D, cada trama
volvió a elegir una F3 incorrecta al menos 10 de 20 veces. Ninguna eligió
una F3 incorrecta a ±100 Hz del polo equivocado original en 10 o más
réplicas. La dificultad tampoco es exclusiva de esa cohorte: en todo el
panel, 283 de 288 tramas por método fallaron localmente en al menos la
mitad de las réplicas.

El principal límite precede a la puntuación de Consensus. De las 5.760
observaciones por método, 32 no tienen terna y 3.335 tienen ternas pero
ninguna con F3 correcta. Estas últimas explican el **70,2 % de las 4.750
selecciones incorrectas de 4.5 y el 70,3 % de las 4.741 de D**. Cambiar
sólo los pesos locales no puede seleccionar un candidato que no existe.

## Diseño

[Protocolo y nota de ejecución](formant_noise_protocol_4810.md) ·
[Diagnóstico anterior](formant_f3_489.md). Sólo desarrollo sintético:
48 ondas limpias de /i/ sin modificar, 20 bloques pseudoaleatorios nuevos
por señal, 10 dB desde el inicio vocálico y seis tramas de transición por
mezcla. El nivel de 10 dB no es necesariamente el de cada trama ni el de
la banda de F3. Ambas rutas reciben la misma mezcla; sólo después se usan
la señal limpia y las referencias para medir. Los 50 picos mayores que 1
(máximo 1,15702) se conservaron en coma flotante, sin recorte ni exportación
de audio. Los resultados no incluyen el ruido original.

El criterio de acierto es un error absoluto ≤100 Hz, por separado para F3
y simultáneo para los tres formantes. Disponibilidad de F3 significa que
alguna terna admisible acierta F3, aunque falle otro formante. Viabilidad
conjunta exige una terna enteramente correcta. Un hueco no da acierto ni
cuenta como selección errónea.

## Disponibilidad y selección

| Situación local excluyente | 4.5 | D |
|---|---:|---:|
| Sin terna | 32 | 32 |
| Hay terna, ninguna acierta F3 | 3.335 | 3.335 |
| F3 disponible, sin terna conjunta correcta, falla F3 | 443 | 448 |
| Hay terna conjunta correcta, falla F3 | 972 | 958 |
| Acierta F3 | 978 | 987 |
| Total | 5.760 | 5.760 |

F3 está disponible en 2.393/5.760 (41,5 %) y la terna conjunta en
1.650/5.760 (28,6 %). La viabilidad varía entre 69 y 92 de las 288
tramas por réplica. No se deben conservar únicamente las 83 viables
bajo el ruido original: ahora otras tramas pueden ser viables.

Dentro de las 1.650 viables, la selección local falla F3 en 58,9 % y
58,1 %. En esos 972 y 958 casos se comparó la terna correcta de menor
coste C con la ganadora incorrecta I, sin modificar la trayectoria.

| Propiedad en los nuevos errores viables | 4.5 | D |
|---|---:|---:|
| El término completo de F3 cuesta menos en I que en C | 935/972 | 926/958 |
| Contraste limpio favorece C y el de mezcla favorece I | 649/972 | 637/958 |
| F3 de I usa el índice exacto de F2 de C | 159/972 | 170/958 |
| Coinciden inversión y reasignación | 45/972 | 44/958 |

Los mecanismos se solapan. La inversión se mide en las frecuencias de C
e I de cada nueva mezcla: contraste en dB entre potencias medias a ±100
y ±500 Hz. No equivale al coste ponderado. Las inversiones frecuentes
entre ganadores seleccionados no prueban causalidad.

## Seguimiento de la cohorte de 4.8.9

| Medida | 4.5 | D |
|---|---:|---:|
| Tramas originales con error viable × 20 | 52 × 20 | 51 × 20 |
| Selección F3 errónea, con o sin alternativa | 874/1.040 | 853/1.020 |
| De esos errores, a ±100 Hz del polo erróneo original | 138/874 | 134/853 |
| Vuelve a haber terna conjunta correcta | 349/1.040 | 346/1.020 |
| Vuelve a fallar F3 cuando la terna es viable | 228/349 | 222/346 |
| Mismo criterio entre los controles originales viables de nuevo | 62/101 | 65/109 |
| Tramas que repiten un error viable al menos 10 veces | 2/52 | 2/51 |
| Máximo de selecciones erróneas cerca del polo original por trama | 7/20 | 8/20 |

La proximidad sólo compara frecuencias, no identifica raíces entre mezclas.
Ponderando por igual las configuraciones de la cohorte, las tasas de error
local de F3 son 83,8 % y 83,4 %, frente a 84,0 % y 83,6 % por observación.

**Contraste a frecuencias fijas.** En las 31 tramas con inversión original
por método, se volvieron a medir las frecuencias originales de C e I,
incluso si ya no había polos allí. En ambas rutas la inversión reapareció
312/620 veces (50,3 %). En 18/31 tramas se repitió al menos 10 veces.
Esto responde a una pregunta distinta de medir los polos ganadores nuevos.

**Reasignación.** En las 11 y 9 tramas con reasignación original, volvió a
existir una terna conjunta correcta en 61/220 y 47/180 observaciones. Se
repitió la reasignación en 13/61 y 9/47, respectivamente. No se comparan
índices entre realizaciones: se comprueba la identidad de F2 de C y F3
de I dentro de cada realización.

## Del coste local al resultado final

Aciertos sobre las 5.760 observaciones por ruta. Ganancias y pérdidas de
D respecto de 4.5 sobre la misma mezcla, configuración y trama.

| Etapa | 4.5 | D | Gana D | Pierde D | Neto D |
|---|---:|---:|---:|---:|---:|
| F3 local | 978 | 987 | 57 | 48 | +9 |
| F3 por programación dinámica | 1.132 | 1.113 | 62 | 81 | −19 |
| F3 final | 1.288 | 1.236 | 95 | 147 | −52 |
| Terna local | 409 | 407 | 34 | 36 | −2 |
| Terna por programación dinámica | 492 | 478 | 35 | 49 | −14 |
| Terna final | 513 | 484 | 54 | 83 | −29 |

El suavizado puede acertar entre frecuencias que no eran candidatas locales:
352 y 348 aciertos finales de F3 ocurren sin F3 correcta disponible.
La tasa final de F3 es 22,36 % frente a 21,46 %. En 13 de 20 réplicas D
queda por debajo de 4.5 en F3 final, en cuatro por encima y en tres empata.
Son transiciones sintéticas difíciles, no precisión de reconocimiento
de palabras ni una comparación general en voz real. Las ventanas se
solapan y las réplicas reutilizan las mismas fuentes. No se ajustó 4.5 ni D.

## Reproducción y salidas

Desde la raíz con directorios inexistentes. El auditor verifica la cadena de
manifiestos y reproduce las cuatro tablas de 4.8.9 antes de evaluar. Las
dos ejecuciones coincidieron byte a byte. Pasaron 548 pruebas.

```sh
set -eu
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -q
for n in 6 5; do
  dir="trained_models/replay4810_$n"
  .venv/bin/python -B scripts/audit_f3_noise.py "$dir" --workers "$n"
  for f in observations frames summary draws paired; do
    cmp "$dir/$f.csv" "docs/formant_noise_${f}_4810.csv"
  done
done
```

- [Observaciones](formant_noise_observations_4810.csv): semilla, pico,
  decisiones y métricas por réplica. Vacío = no aplicable.
- [Tramas](formant_noise_frames_4810.csv): conteos sobre 20 realizaciones.
- [Resumen](formant_noise_summary_4810.csv): grupos originales solapados;
  `wrong` cuenta selecciones F3 incorrectas, `case` exige además viabilidad.
  `near` y `fixed_flip` sólo se definen con ancla original, `flip` y
  `reassigned` sólo en casos nuevos. Las sumas cuentan eventos, no
  imputan mediciones donde no se pudieron hacer. `_half` cuenta tramas
  con al menos 10 eventos sobre 20 réplicas, sin condicionar a viabilidad.
- [Réplicas](formant_noise_draws_4810.csv): totales por bloque de 48 señales.
- [Comparación pareada](formant_noise_paired_4810.csv): acuerdos y cambios.

**Siguiente paso:** descomponer las 3.335 ausencias de F3 correcta con
terna disponible según la primera etapa en que se pierde: raíces estables
de Burg, rango o ancho, soporte espectral y restricciones de la terna.
Separar los 32 huecos y comparar por orden y posición temporal antes de
plantear cambios en Consensus.
