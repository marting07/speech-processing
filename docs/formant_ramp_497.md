# 4.9.7: evolución de las raíces de F3 al aumentar el ruido

**El cambio empieza antes del primer nivel intermedio medido o en él.**
Con sólo el 12,5 % de la amplitud del ruido de 4.9.6, la unión de órdenes
ya pierde 298 de 960 candidatos en LPC-B y 313 en LPC-C en el contraste
interno. En los ocho cruces de banco y orden es más frecuente observar
primero la salida de ±100 Hz que observar primero un ancho >600 Hz.
Un salto de amplitud puede ocultar el orden de los dos eventos. No se
modificó el estimador ni se midió reconocimiento de palabras.

## Diseño

[Protocolo previo](formant_ramp_protocol_497.md) · [Extremos de 4.9.6](formant_roots_496.md).
Se mantuvieron las mismas 24 fuentes de /i/ sintética, sus 20 realizaciones
de ruido y las tramas 8–13. La fuente limpia conserva la entrada desde
−12 dB. Para cada realización se mantuvieron fijas las muestras de ruido
y se analizó la señal completa limpia + (k/8) × ruido, k de 0 a 8. Se
comprobó igualdad exacta en el extremo ruidoso. Es un barrido de **amplitud**,
no de potencia ni de tiempo. El nivel 100 % corresponde al ruido calibrado
a 10 dB sobre la fuente de 0 dB, sin reajustar la rampa ni las tramas.
La estimación interna de ruido de cada banco se recalcula normalmente.

Exploración: 16 configuraciones de longitud relativa 0,9 y 1,1. Contraste
interno: 8 de longitud 1,0. Por banco hay 1.920 y 960 comparaciones,
respectivamente; sólo 96 y 48 centros limpios distintos. Son datos
sintéticos de desarrollo ya usados, no una validación independiente.
Las realizaciones comparten fuente, los niveles comparten ruido y las
rutas comparten candidatos. No sumar niveles ni rutas como ensayos nuevos.

## Disponibilidad en el banco

Cada celda cuenta centros con **algún** candidato admitido a ±100 Hz de F3
en 6, 8, 10 o 12, no necesariamente el mismo polo ni el mismo orden.

| Amplitud del ruido | LPC-B / 960 | LPC-C / 960 |
|---:|---:|---:|
| 0 % | 960 | 960 |
| 12,5 % | 662 | 647 |
| 25 % | 504 | 486 |
| 37,5 % | 473 | 437 |
| 50 % | 452 | 426 |
| 62,5 % | 449 | 419 |
| 75 % | 459 | 414 |
| 87,5 % | 450 | 417 |
| 100 % | 448 | 422 |

La cobertura no disminuye de forma monótona. En B, 284 centros tienen
cobertura en los nueve niveles y otros 164 la recuperan al final después
de alguna ausencia. En C son 255 y 167. De los 298 y 313 que pierden
cobertura en el primer paso, 95 y 97 vuelven a tenerla al menos una vez.
En exploración también hay caída temprana: 1.339 y 1.297 de 1.920
conservan cobertura al 12,5 %; al final quedan 788 y 776.

## Qué ocurre primero

Se toma el candidato limpio admitido más próximo a F3 por orden y centro
sin empates. Se sigue por vecindad recíproca única en frecuencia entre
niveles consecutivos, considerando todos los polos estables, incluso si
se ensanchan o dejan de ser admisibles. No se usa F3 para emparejar.
Sin correspondencia única se detiene la ruta sin reconectarla. Una
correspondencia geométrica no prueba identidad física de la resonancia.

Frecuencia = primer paso observado fuera de ±100 Hz de F3. Ancho =
primer paso por encima de 600 Hz. Si ambos umbrales se cruzan en el mismo
paso no se infiere precedencia. «Sin cruce» exige llegar al final. «Censura»
significa que la ruta se interrumpió antes de observar un cruce. Los cinco
resultados suman las anclas, no necesariamente los 960 centros.

| Banco / orden | Anclas | Frecuencia primero | Ancho primero | Mismo paso | Sin cruce | Censura |
|---|---:|---:|---:|---:|---:|---:|
| B/6 | 960 | 518 | 20 | 299 | 5 | 118 |
| B/8 | 960 | 477 | 152 | 226 | 69 | 36 |
| B/10 | 960 | 590 | 74 | 92 | 146 | 58 |
| B/12 | 900 | 546 | 49 | 42 | 144 | 119 |
| C/6 | 820 | 450 | 17 | 235 | 4 | 114 |
| C/8 | 860 | 372 | 148 | 251 | 60 | 29 |
| C/10 | 960 | 536 | 81 | 145 | 130 | 68 |
| C/12 | 920 | 538 | 69 | 64 | 151 | 98 |

En B/12, de los 546 casos de frecuencia primero, 264 se observan al 12,5 %.
En C/12 son 240 de 538. Esto difiere de moverse más de 100 Hz respecto
**al polo limpio**: ese movimiento ya ocurre en 269/809 y 279/855 enlaces
válidos en el primer paso, con medianas de desplazamiento absoluto de
61,4 y 58,0 Hz. El ancla puede estar descentrada respecto a F3 desde
el principio. No se puede localizar el instante exacto dentro del paso.

## Continuidad de la raíz

Para comparar justamente, aquí sólo se incluyen centros con ancla válida
en los cuatro órdenes del mismo banco. «Enlazadas» llega al extremo
final, «válidas al final» además cumple admisión y tolerancia en ese nivel,
y «sin interrupción» lo hace en todos los niveles muestreados. Los conteos
de reentrada y posible sustitución pueden solaparse: puede dejar de servir
el polo seguido, existir otro candidato del mismo orden y volver después
el primero. Una ruta rota no se considera sustitución.

| Ruta | Anclas comunes | Enlazadas | Válidas al final | Sin interrupción | Reentrada | Posible sustitución |
|---|---:|---:|---:|---:|---:|---:|
| B/6 | 900 | 619 | 57 | 5 | 64 | 1 |
| B/8 | 900 | 791 | 143 | 68 | 100 | 7 |
| B/10 | 900 | 785 | 216 | 144 | 107 | 17 |
| B/12 | 900 | 720 | 222 | 130 | 127 | 32 |
| C/6 | 780 | 503 | 52 | 4 | 54 | 0 |
| C/8 | 780 | 683 | 122 | 60 | 88 | 6 |
| C/10 | 780 | 678 | 190 | 125 | 89 | 8 |
| C/12 | 780 | 629 | 201 | 143 | 67 | 22 |

El orden 12 conserva más anclas válidas al final en ambos bancos. Para
continuidad ininterrumpida gana 10 en B y 12 en C en contraste. En
exploración, 12 supera a 10 en ambos: 258 frente a 229 de 1.820 en B y
237 frente a 205 de 1.540 en C. No hay un ganador universal. No cruzar
los dos umbrales no garantiza admisión: siguen vigentes los otros filtros.

## Sensibilidad al paso

Se repitió la asociación sobre los mismos polos con incrementos del
25 % y con el salto directo de 0 a 100 %. La primera columna numérica
compara los extremos del paso de 12,5 % con el salto directo cuando ambos
llegan al final. La segunda compara los dos barridos progresivos cuando
ambos llegan al final. La última restringe la segunda a destinos idénticos.

| Ruta | Destino distinto: fino frente a directo | Cambia categoría del primer cruce: fino frente a grueso | Cambia aun con mismo destino |
|---|---:|---:|---:|
| B/6 | 41/623 | 141/621 | 140/614 |
| B/8 | 85/798 | 209/813 | 191/790 |
| B/10 | 79/770 | 104/776 | 82/745 |
| B/12 | 85/615 | 44/645 | 30/616 |
| C/6 | 30/505 | 84/499 | 83/494 |
| C/8 | 66/715 | 183/728 | 176/715 |
| C/10 | 81/764 | 139/788 | 125/766 |
| C/12 | 97/646 | 67/682 | 51/651 |

Sólo el barrido fino llega al final en 105 casos B/12 y 111 C/12 frente
al salto directo. Sólo el directo llega en otros 96 y 97. En contraste
todas las interrupciones del barrido fino fueron ambigüedades. Para B/12
la primera aparece ya al 12,5 % en 91 de 900 anclas y para C/12 en
65 de 920. Las diferencias no demuestran cuál recorrido es verdadero.

Como control descriptivo, en los centros coherentes de 4.9.5 la raíz de
orden 12 permanece válida sin interrupción en 38/80, 41/74, 40/85 y
44/89 anclas de los aciertos DP (4.5/B, 4.5/C, D/B y D/C). En los errores
son 27/275, 19/271, 24/300 y 25/303. La cohorte depende del resultado
ruidoso y no implica que DP eligiera el orden 12. No se ajustó el seguidor.

## Reproducción

- [Trayectorias](formant_ramp_paths_497.csv): 23.040 filas. `state0…8`
  representa oferta del orden aun tras perder el enlace; `hz`, `bw` y
  `valid` pertenecen al polo seguido en el barrido fino. Vacío no significa
  cero. Los primeros pasos se expresan como k en ambas cuadrículas.
  Para reconstruir la unión agrupar por banco, configuración, réplica y
  trama y comprobar si algún `state` de ese nivel vale `accepted`.
- [Curvas](formant_ramp_curves_497.csv): 1.044 filas. `linked` excluye
  interrupciones; `moved`, `first_frequency`, `first_width`, `broken` y
  `replaced` cuentan el primer evento en ese paso, no el acumulado.
- [Resumen](formant_ramp_summary_497.csv) y [concordancia](formant_ramp_agreement_497.csv):
  `panel` para todos los centros, `common` para cuatro anclas, `hit` y
  `errors` para las cohortes archivadas. `first_only` indica que sólo el
  primer método nombrado llegó al final.

Se comprobaron los 28.800 registros de extremos de 4.9.6, los primeros
cruces y la cobertura de la unión en los nueve niveles. Dos ejecuciones
con distinto número de procesos produjeron tablas idénticas byte a byte.
Desde la raíz, con el entorno existente y directorios de salida nuevos:

```sh
set -eu
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -q
for n in 6 5; do
  dir="trained_models/replay497_$n"
  .venv/bin/python -B scripts/audit_f3_ramp.py "$dir" --workers "$n"
  for f in paths curves summary agreement; do
    cmp "$dir/$f.csv" "docs/formant_ramp_${f}_497.csv"
  done
done
```

**Siguiente control propuesto:** subdividir sólo el intervalo de 0 a 25 %
para medir si se estabiliza la precedencia de los cruces y cuántas
ambigüedades se resuelven. Comparar en puntos comunes y mantener los
cuatro órdenes. Si persiste la sensibilidad al paso, no usar esta
correspondencia como etiqueta de identidad física.
