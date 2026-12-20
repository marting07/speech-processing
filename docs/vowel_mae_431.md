# 4.3.1: MAE de formantes frente a dos lecturas visuales

**No hay evidencia suficiente para elegir un método para /u/.** Hay un caso
común en F1, dos en F2 y ninguna referencia para F3. Los valores son
discrepancias en Hz frente al consenso de dos agentes de IA, no errores
frente a anotaciones fonéticas humanas ni frecuencias físicas conocidas.

## Lectura ciega y cobertura

Se mantuvo el [protocolo previo](vowel_readings.md), incluido el orden de
selección del desarrollo español de MSWC. Sin ruido añadido, sin sustituir
casos y sin alterar el localizador ni los estimadores. Dos sesiones de agente
sin historial recibieron por separado la misma guía, plantilla y diez láminas
anónimas con palabra objetivo, no predicciones ni marcas de la otra sesión.
Cada una marcó 28 casos y declaró 22 dudosos. El cegamiento no elimina sesgos
compartidos de interpretación o de resolución espectral.

| Vocal | Clips | Marcados A/B | Ambos | Acuerdo temporal | Centro automático dentro | Referencias F1/F2/F3 |
|---|---:|---:|---:|---:|---:|---:|
| /u/ | 30 | 10/9 | 8 | 4 | 1 | 2/3/0 |
| /a/ | 5 | 5/5 | 5 | 5 | 4 | 5/5/4 |
| /e/ | 5 | 4/5 | 4 | 4 | 2 | 4/4/4 |
| /i/ | 5 | 5/4 | 4 | 3 | 2 | 2/3/3 |
| /o/ | 5 | 4/5 | 4 | 4 | 4 | 3/3/1 |
| Total | 50 | 28/28 | 25 | 20 | 13 | 16/18/12 |

En /u/, de ocho pares marcados, cuatro no alcanzaron la intersección de 50 ms
y/o el solapamiento del 50 %. En los cuatro restantes no hubo ninguna pareja
de lecturas de F3, ni siquiera antes del umbral de 200 Hz. Para F1 y F2, todos
los pares de frecuencias disponibles de /u/ pasaron el umbral. No se relajaron
los criterios. Solo diez núcleos del conjunto aportaron las tres referencias.

El localizador encontró una ventana en los 20 acuerdos temporales, pero su
centro estuvo en el intervalo compartido solo en 13. El dato de /u/ (1/4)
justifica revisar la localización, no demuestra confusión con la nasal o con
la /o/. Los errores siguientes se calcularon **sobre el intervalo acordado**,
no sobre la ventana automática. No son errores de la cadena completa.

## Comparación primaria

MAE en Hz en los mismos clips para los tres métodos, por formante.
N/R = clips medidos por los tres / referencias de esa banda. Una omisión
no se cuenta como acierto ni como error cero. Cada clip contribuye una vez.

| Muestra | N/R | Fusion | Hybrid | LPC 8 |
|---|---:|---:|---:|---:|
| /u/ F1 | 1/2 | 15,01 | 14,04 | 10,13 |
| /u/ F2 | 2/3 | 41,61 | 44,37 | 754,95 |
| /u/ F3 | 0/0 | sin datos | sin datos | sin datos |
| Todas F1 | 12/16 | 22,12 | 17,67 | 179,50 |
| Todas F2 | 13/18 | 132,28 | 107,80 | 184,47 |
| Todas F3 | 10/12 | 256,45 | 210,09 | 107,93 |

Al excluir una grabación común por vez, en /u/ F2 el menor MAE cambia de
Fusion a LPC 8 según el caso que queda. Para F1 es imposible repetir la
comparación quitando un caso. En el conjunto completo, Hybrid obtuvo el menor
MAE en 12/12 exclusiones de F1 y 11/13 de F2, y LPC 8 en 9/10 de F3.
Es una comprobación descriptiva, no una prueba de significación.

## Efecto de las omisiones

Fusion e Hybrid cubrieron todas las referencias aceptadas. En su comparación
directa se recuperan los casos sin estimación de LPC 8:

| Muestra | N/R | Fusion | Hybrid |
|---|---:|---:|---:|
| /u/ F1 | 2/2 | 24,63 | 23,21 |
| /u/ F2 | 3/3 | 319,38 | 581,16 |
| Todas F1 | 16/16 | 24,77 | 53,66 |
| Todas F2 | 18/18 | 178,08 | 279,65 |
| Todas F3 | 12/12 | 227,96 | 189,25 |

En /u/ F2 ambos métodos quedaron a ±100 Hz en dos de tres casos. El caso
adicional eleva mucho las medias; las medianas absolutas en los tres son
76,76 y 80,10 Hz. La cobertura también cambia la conclusión global sobre
F1 y F2: al exigir LPC 8 el MAE favorece a Hybrid; sin esa restricción,
a Fusion. No comparar directamente medias sobre poblaciones distintas.

**Próximo control:** obtener lecturas humanas independientes de «uno» con
escucha local autorizada y ampliación temporal, sin mostrar predicciones ni
estas marcas. Usar otro lote de anotación, revisar primero si se conserva la
/u/ y si se puede separar de /n/. No ajustar LPC con esta muestra.

## Reproducción local

Los CSV de lectores y resultados detallados quedan en la carpeta privada
ignorada. No recrear el cierre ni sobrescribir las hojas. Con los mismos
datos y entorno, desde la raíz:

```sh
set -o pipefail
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 QT_QPA_PLATFORM=offscreen
P=trained_models/private_vowels_431
PY=.venv/bin/python
"$PY" -B scripts/score_vowel_readings.py "$P/a.csv" "$P/b.csv" "$P/lock.json" | cmp - "$P/summary.csv"
"$PY" -B scripts/check_vowel_mae.py "$P" | cmp - "$P/sensitivity.csv"
"$PY" -B -m unittest discover -s tests
```

La [comprobación](../scripts/check_vowel_mae.py) reutiliza estimaciones y
criterios congelados, recalcula los MAE comunes con medias escalares y
verifica denominadores. Las victorias por exclusión requieren un mínimo
único sin redondear. Las dos lecturas y la cohorte se verifican contra el
cierre antes de medir. [Pruebas de la auditoría](../tests/test_vowel_mae_audit.py).
