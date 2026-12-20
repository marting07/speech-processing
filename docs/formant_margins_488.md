# 4.8.8: por qué Consensus prefiere una terna incorrecta en /i/

**F3 concentra el 74,4 % del margen acumulado en los fallos de 4.5 y el
71,7 % en D.** En 4.5, ancho y respaldo entre órdenes aportan casi lo
mismo en promedio. D reduce especialmente el peso del respaldo, pero el
ancho sigue penalizando a la alternativa correcta. D consigue un acierto
local adicional y ninguno adicional al final. No se modificó el seguidor.

## Alcance y signo del margen

Se reconstruyeron las 48 ondas sintéticas de /i/ a 10 dB, con 288 tramas
de transición por ruta. De ellas, las mismas 83 de [4.8.7](formant_burg_487.md)
tienen al menos una terna admisible con los tres formantes simultáneamente
a ±100 Hz de la referencia. Proceden de 37 configuraciones. Hay de 1 a 24
ternas correctas por trama (mediana 4). Todas tienen alternativas incorrectas.

Se puntúan las ternas con los costes congelados antes de usar referencias.
Para cada método, C es la correcta de menor coste local e I la incorrecta
de menor coste. **Margen = coste(C) − coste(I)**. Positivo indica un fallo
local, negativo un acierto. En un fallo, I es la terna elegida; en un
acierto lo es C, y se compara con I para no obtener siempre cero. No hubo
empates al coste de C a 1e−8. DP añade continuidad a su propia optimización;
no se suma ese término a este margen. C nunca sustituye la salida real.

| Resultado dentro de las 83 viables | 4.5 | D |
|---|---:|---:|
| Acierto local | 18 | 19 |
| Fallo local | 65 | 64 |
| DP recupera / pierde frente al local | 8 / 9 | 9 / 10 |
| Acierto de DP | 17 | 18 |
| Acierto final | 10 | 10 |

No son los totales de las 288 tramas: [4.8.6](formant_bottlenecks_486.md)
también contó 5 y 3 aciertos del suavizador sin terna correcta disponible.

## Los cinco componentes

Promedios por **fallo local**, en unidades de coste. Mayor cuenta en
cuántas tramas fue el aporte positivo más grande. Un signo positivo de
contraste o respaldo significa que la terna correcta recibe menos
recompensa, no que tenga más contraste o más respaldo.

| Término | 4.5 media | Mayor de 65 | D media | Mayor de 64 |
|---|---:|---:|---:|---:|
| Ancho de banda | +0,2580 | 24 | +0,2080 | 25 |
| Contraste espectral | +0,2100 | 15 | +0,1562 | 16 |
| MDL | +0,0908 | 4 | +0,0960 | 12 |
| Rango de frecuencia | −0,0219 | 0 | −0,0205 | 0 |
| Respaldo entre órdenes | +0,2574 | 22 | +0,1352 | 11 |
| **Margen medio** | **+0,7943** | | **+0,5749** | |

El ancho favorece la incorrecta en 59/65 y 57/64 casos. El rango nunca
es positivo: favorece a C en cinco tramas por método y en el resto vale
cero. MDL no cambia de fórmula en D; puede liderar más veces al reducirse
otros componentes. Que un término lidere no implica que suprimirlo haga
ganar a C frente a todas las ternas.

La mediana del margen es +0,6507 y +0,4534. Dando igual peso a cada una
de las 34 configuraciones con fallos por ruta, las medias son +0,7656
y +0,5534. En los **aciertos locales**, el margen medio es −0,2712 y
−0,1933. Allí el ancho favorece la correcta en 13 tramas por método;
un descuento indiscriminado también podría debilitar aciertos.

### Desglose por rol y DP

| Ruta y rol | Ancho | Contraste | MDL | Rango | Respaldo | Total medio |
|---|---:|---:|---:|---:|---:|---:|
| 4.5 F2 | +0,0678 | +0,0716 | +0,0200 | 0 | +0,0437 | +0,2030 |
| 4.5 F3 | +0,1903 | +0,1384 | +0,0709 | −0,0219 | +0,2137 | +0,5913 |
| D F2 | +0,0532 | +0,0588 | +0,0260 | 0 | +0,0247 | +0,1627 |
| D F3 | +0,1548 | +0,0974 | +0,0699 | −0,0205 | +0,1105 | +0,4121 |

En todos los fallos F1 conserva el polo y aporta cero. Promediando
todos los fallos, incluidos los roles sin cambio, F3 en C es 85,62 Hz
más ancho que en I para 4.5 y 84,61 Hz para D. En F2 son 30,49 y 29,86 Hz.
En esta comparación todos los polos ya pasaron el límite de 600 Hz.

| Fallo local | 4.5: n / margen medio | D: n / margen medio |
|---|---:|---:|
| Sólo F2 | 13 / +0,4698 | 13 / +0,3589 |
| Sólo F3 | 23 / +0,8275 | 25 / +0,5679 |
| F2 y F3 | 29 / +0,9134 | 26 / +0,6896 |
| DP lo recupera | 8 / +0,4876 | 9 / +0,2992 |
| DP sigue fallando | 57 / +0,8373 | 55 / +0,6200 |

Las tres primeras filas y las dos últimas son particiones distintas.
Cuando DP recupera, el aporte medio del ancho es +0,0891 y +0,0039;
cuando sigue fallando, +0,2817 y +0,2414. DP escoge exactamente C en
6 de 8 y 7 de 9 recuperaciones. Sólo 2 y 5 recuperaciones respectivamente
siguen siendo aciertos tras suavizar. En ambos métodos la mediana de la
posición de C entre todas las ternas ordenadas por coste en los fallos es
9. Sólo aparece entre las tres primeras en 8/65 y 9/64.

## Qué cambia realmente en D

Para no confundir peso y selección, se puntúa primero con D el par C e I
de 4.5. A ese cambio se suma el ahorro al volver a minimizar sobre las
correctas y se resta el ahorro al minimizar sobre las incorrectas. En
promedio sobre las mismas 83 tramas:

| Componente del cambio D menos 4.5 | Cambio del margen |
|---|---:|
| Ancho en el par fijo | −0,03352 |
| Contraste en el par fijo | −0,03599 |
| Respaldo en el par fijo | −0,09647 |
| MDL y rango en el par fijo | 0 |
| Reemplazo de C | −0,00350 |
| Reemplazo de I, con signo invertido | +0,00528 |
| **Cambio medio total** | **−0,16420** |

D cambia la terna local en 16 tramas, pero conserva los 18 aciertos de
4.5, recupera sólo uno y comparte 64 fallos. En 62 de esos 64 el margen
se reduce sin cambiar de signo. No es una mejora uniforme: en los 18
aciertos comunes el margen medio cambia +0,06927, acercándose a cero.

**Configuración 99, trama 12.** Ambos métodos comparan las mismas dos
ternas. La incorrecta coloca 1185,16 y 2443,71 Hz en F2 y F3; la correcta,
2443,71 y 3300,50 Hz, frente a referencias de 2388,38 y 3351,68 Hz.
El margen pasa de +0,01145 a −0,03951. La reducción por ancho (−0,02290)
casi se cancela con el contraste (+0,02228); el respaldo aporta −0,05033.
DP corrige a 4.5 y pierde el acierto de D. Ambos terminan fallando.

**Hallazgo exploratorio:** en 11/29 errores locales dobles de 4.5 y
9/26 de D, I usa como F3 el mismo índice de polo que C usa como F2.
Se comprueba uniendo las filas F2 y F3 de roles por path, config y frame,
filtrando outside = F2+F3 y comparando correct_pole de F2 con local_pole
de F3. El resto de errores dobles no presenta ese desplazamiento exacto.

**Siguiente contraste:** en las mismas tramas viables analizar los polos
admitidos de F3 que ganan por ser más estrechos. Comparar contraste,
respaldo, energía limpia frente a ruido y continuidad temporal entre el
polo correcto y el elegido, separando las reasignaciones de F2. No
reducir aún la penalización de ancho. Son ventanas solapadas de desarrollo
seleccionadas por viabilidad, no una prueba de generalización.

## Reproducción

[Protocolo](formant_margins_protocol_488.md) · [Manifiesto de 4.8.7](formant_burg_487.sha256) ·
[Descomposición](../signal_lab/consensus_margins.py) · [Evaluador](../scripts/audit_consensus_margins.py) ·
[Pruebas](../tests/test_consensus_margins.py).

1. Usar las ondas completas de 4.7, el banco Burg y la regla original de
   desempate. Para cada polo de ancho B, 4.5 suma B/450, −0,4 veces el
   cociente de potencia media ±100/±500 Hz limitado a [0,3], 0,4 veces
   (MDL del orden − mínimo MDL)/20 limitado antes de multiplicar a [0,2],
   distancia fuera del intervalo del rol dividida por 100 y −0,6 veces
   la suma de votos de otros órdenes. Cada voto es el máximo de
   max(0,1−distancia/150) para ese orden.
2. En D multiplicar ancho y contraste por 1−Q/2 con planitud espectral
   global y local respectivamente. Sustituir el respaldo por la media de
   votos de los otros órdenes elegibles en la posición, con factor −0,6.
   Verificar cada cambio contra A, B o C y la suma contra D. Comprobar
   todas las ternas a tolerancia absoluta 1e−8 sin redondear para elegir.
3. Reproducir 576 filas de 4.8.6 y los 288 grupos de 4.8.7. Puntuar C
   e I sólo para las 83 viables. Ejecutar desde la raíz, en carpetas nuevas:

```sh
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests
for dir in trained_models/replay488 trained_models/repeat488; do
  .venv/bin/python -B scripts/audit_consensus_margins.py "$dir"
  for f in frames roles paired summary; do
    cmp "$dir/$f.csv" "docs/formant_margins_${f}_488.csv"
  done
done
diff -qr trained_models/replay488 trained_models/repeat488
```

Dos ejecuciones idénticas y 535 pruebas aprobadas. Una prueba artificial
con un polo a 400 Hz mostró que las rejillas congeladas de pool y
components pueden representar el extremo de 500 Hz como 500 o
500,00000000000006 Hz. La verificación rechaza la discrepancia del
contraste en vez de admitir costes distintos. No se observó en el panel;
no se modificaron las rejillas previas.

- [Tramas](formant_margins_frames_488.csv): 166 filas. Índices de ternas
  desde cero, posición de coste desde uno; local_gap = coste(C) − mínimo
  local, distinto del margen firmado gap en aciertos.
- [Roles](formant_margins_roles_488.csv): 498 filas con términos por
  candidato y rol, frecuencias, órdenes y anchos. Índices de polos locales
  a la trama. dp_cost en tramas es sólo el coste local de la elección DP.
- [Comparación pareada](formant_margins_paired_488.csv): 83 filas. Gain
  y loss son cambios locales de D respecto a 4.5, no aciertos finales.
- [Resumen](formant_margins_summary_488.csv): 336 filas. Leader cuenta
  el mayor aporte positivo en fallos o el más negativo en aciertos.
  Config_mean da el mismo peso a cada configuración presente en el grupo.
