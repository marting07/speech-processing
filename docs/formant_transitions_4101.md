# 4.10.1: dónde cambia el acierto de F3

**Con poco ruido, LPC-E destaca por conservar aciertos al suavizar, no
por encontrar más candidatos.** Con ruido completo y entrada débil sí
ofrece más candidatos correctos, pero la ventaja ya se pierde en la
selección local y no se recupera al final. No hay motivo para sustituir
Burg ni ajustar globalmente el suavizado con estos datos.

[Protocolo](formant_transitions_protocol_4101.md) ·
[Resultados de 4.10](formant_estimators_410.md) ·
[Desglose](formant_transitions_summary_4101.csv) ·
[Trayectorias cruzadas](formant_transitions_paths_4101.csv)

## Qué se compara

Se releyeron las mismas decisiones de /i/ sintética de desarrollo, sin
nueva inferencia. A = existe una terna admisible con F3 correcta, L =
acierto de Consensus local, P = acierto de la terna seleccionada por
programación dinámica (DP), S = acierto tras el suavizado Kalman con
pasada hacia atrás y las protecciones originales. Umbral inclusivo de
100 Hz. Una salida suavizada puede acertar aun sin candidato correcto en
esa trama. No se excluyen los huecos.

Cada columna A, L, P, S es un **saldo de aciertos**, variante menos Burg
en las mismas tramas. La descomposición S = A + (L−A) + (P−L) + (S−P)
se verifica con las recuperaciones y pérdidas de cada banco. Es una
identidad contable, no una ablación: el suavizador es idéntico pero
recibe trayectorias y anchos de banda distintos. No se conocen sus
ganancias internas a partir de estos indicadores binarios.

## Contraste interno: LPC-E

Cada celda muestra **4.5 / D**. Ocho configuraciones de longitud relativa
1,0, seis tramas, 20 realizaciones emparejadas por nivel ruidoso (n=960);
cada control limpio se cuenta una vez (n=48). Los porcentajes son de
amplitud del ruido, no de potencia. Los dB son de entrada, no SNR.

| Entrada | Ruido | A | L | P | S | S−P |
|---|---:|---:|---:|---:|---:|---:|
| −12 dB | limpio | 0 / 0 | −2 / −5 | −3 / −5 | +4 / +5 | +7 / +10 |
| −12 dB | 3,125 % | −2 / −2 | −22 / −30 | −16 / −8 | +155 / +151 | +171 / +159 |
| −12 dB | 6,25 % | −15 / −15 | −63 / −55 | −35 / −26 | +58 / +60 | +93 / +86 |
| −12 dB | 9,375 % | −15 / −15 | −53 / −66 | −42 / −42 | +19 / +4 | +61 / +46 |
| −12 dB | 12,5 % | −9 / −9 | −42 / −52 | −18 / −9 | −10 / −14 | +8 / −5 |
| −12 dB | 100 % | +43 / +43 | −9 / −19 | −19 / −7 | −43 / −53 | −24 / −46 |
| 0 dB | limpio | 0 / 0 | −3 / −4 | 0 / −4 | +2 / +1 | +2 / +5 |
| 0 dB | 100 % | −14 / −14 | −29 / −32 | −24 / −8 | −37 / −18 | −13 / −10 |

El saldo final cambia de signo entre los dos niveles medidos 9,375 % y
12,5 %. No se ha estimado un umbral ni se ha intervenido en esa región.

### Menos aciertos perdidos, no una mejora absoluta al suavizar

Entrada débil. Recuperaciones y pérdidas son cambios P→S dentro de cada
banco; un saldo positivo de E frente a Burg no implica que S supere a P.

| Ruido | Selector | Banco | P | Recuperaciones | Pérdidas | S |
|---|---|---|---:|---:|---:|---:|
| 3,125 % | 4.5 | Burg | 921 | 6 | 243 | 684 |
| 3,125 % | 4.5 | E | 905 | 31 | 97 | 839 |
| 3,125 % | D | Burg | 903 | 11 | 237 | 677 |
| 3,125 % | D | E | 895 | 43 | 110 | 828 |
| 100 % | 4.5 | Burg | 203 | 76 | 40 | 239 |
| 100 % | 4.5 | E | 184 | 68 | 56 | 196 |
| 100 % | D | Burg | 202 | 84 | 37 | 249 |
| 100 % | D | E | 195 | 58 | 57 | 196 |

Al 3,125 % con 4.5, el cambio diferencial de +171 se divide en 146
pérdidas menos y 25 recuperaciones más. **Ambos bancos pierden aciertos**
al suavizar. Al 100 %, ambos ganan, pero Burg gana 36 y E sólo 12.
Con D sucede algo similar: +47 y +1. A ruido completo, 61 aciertos finales
de Burg y 46 de E con 4.5 ocurren sin F3 disponible en la trama; con D,
68 y 43. Esos casos ya están incluidos, no se suman de nuevo.

### ¿Quién tenía razón antes del suavizado?

Se clasifica cada desacuerdo final una vez según P. En las columnas
«ganancias» sólo E acierta al final; en «pérdidas» sólo Burg. En cada
celda, 4.5 / D. Una inversión cambia el saldo en dos unidades, pero cuenta
como un solo desacuerdo.

| Situación en P | Ganancias 3,125 % | Pérdidas 3,125 % | Ganancias 100 % | Pérdidas 100 % |
|---|---:|---:|---:|---:|
| Ya ganaba quien gana al final | 10 / 17 | 4 / 3 | 24 / 36 | 47 / 50 |
| Ambos fallaban | 8 / 8 | 1 / 1 | 23 / 17 | 38 / 48 |
| Ambos acertaban | 155 / 154 | 17 / 29 | 8 / 8 | 13 / 15 |
| Se invirtió el ganador | 4 / 6 | 0 / 1 | 2 / 1 | 2 / 2 |
| Total | 177 / 185 | 22 / 34 | 57 / 62 | 100 / 115 |

Las 155 ganancias por conservación con 4.5 al 3,125 % coinciden
numéricamente con el saldo de +155, pero son conceptos distintos:
el saldo es 177−22. Con D son 154 conservaciones y saldo +151.

## Inicio y región temporal

Contraste débil, n=480 por fila y selector. Cada inicio comprende cuatro
configuraciones. Las columnas son saldos de E frente a Burg, 4.5 / D.

| Ruido | Inicio | A | L | P | S |
|---|---|---:|---:|---:|---:|
| 3,125 % | explosión | +5 / +5 | −1 / −3 | −2 / +1 | +143 / +126 |
| 3,125 % | fricación | −7 / −7 | −21 / −27 | −14 / −9 | +12 / +25 |
| 100 % | explosión | +36 / +36 | +4 / +1 | +15 / +19 | +4 / +9 |
| 100 % | fricación | +7 / +7 | −13 / −20 | −34 / −26 | −47 / −62 |

- **Explosión al 3,125 %:** las tramas 8, 9 y 10 aportan +45, +46 y +47
  con 4.5; +44, +44 y +45 con D. En esas tres tramas se concentran 122 de
  las 155 ganancias por conservación de 4.5 y 111 de las 154 de D del
  contraste completo. Las cuatro configuraciones explosivas mejoran.
- **Fricación al 100 %:** E pierde en las cuatro configuraciones y en
  cada una de las seis posiciones temporales agregadas. Con 4.5, el mayor
  descenso entre etapas ocurre en DP (−21), muy cerca del local (−20).
  Con D, el mayor descenso es al suavizar (−36); las tramas 12 y 13
  aportan −12 y −9 de ese cambio. No basta una explicación basada en
  la escasez de candidatos.
- **Exploración:** al 3,125 % la explosión también favorece a E con
  longitudes 0,9 (+100 / +91) y 1,1 (+92 / +84), sobre 480 por longitud.
  Al 100 % la fricación cambia de signo: −10 / −9 y +15 / +14. No se
  generaliza el resultado del contraste a cualquier longitud o semilla.

## Control LPC-H y F2

Con entrada débil al 3,125 %, H cambia de −1 / +21 en P a +53 / +70
en S. Al 100 % cambia de −1 / +14 a −36 / −33. El deterioro relativo en
el último paso no es exclusivo de E.

A 0 dB y ruido completo, H gana 74 / 72 aciertos netos de F2 y pierde
27 / 23 de F3. Sólo 15 de 98 pérdidas de F3 con 4.5 y 18 de 104 con D
coinciden con una ganancia de F2 en la misma trama. El cambio inverso
ocurre en 3 / 4 tramas. El saldo de ternas es +13 / +19. No es un
intercambio uno a uno entre formantes.

## Reproducción

Desde la raíz, elegir dos directorios inexistentes. No se necesitan
muestras, entrenamiento ni nuevos modelos.

```sh
set -eu
export QT_QPA_PLATFORM=offscreen
.venv/bin/python -B -m unittest discover -s tests -p test_f3_transitions.py -v
for n in 1 2; do
  d="trained_models/replay4101_$n"
  .venv/bin/python -B scripts/audit_f3_transitions.py "$d"
  for f in paths summary; do
    cmp "$d/$f.csv" "docs/formant_transitions_${f}_4101.csv"
  done
done
```

El [script](../scripts/audit_f3_transitions.py) verifica las huellas antes
y después y contrasta 864 grupos con 4.10. La [descomposición](../signal_lab/f3_transitions.py)
y sus [pruebas](../tests/test_f3_transitions.py) cubren los cruces binarios,
huecos, inversiones, pares dañados y rechazo de sobrescrituras.

- En `summary`, para totales usar `config=length_ratio=onset=frame=all`
  y elegir una partición, entrada, paso, selector y banco. Para un inicio
  cambiar sólo `onset`; luego elegir una longitud **o** una trama. Las
  configuraciones individuales llevan inicio y longitud explícitos.
  No sumar filas de distinto nivel de agregación. `step` es el numerador
  sobre 32. `*_recover/drop` son cambios internos; `*_gain/loss` son
  diferencias pareadas entre bancos. `*_without` cuenta S=1 con A=0.
- En `paths`, cada código pALPS contiene los cuatro indicadores binarios
  en ese orden. Por ejemplo p1110 frente a p1111 es una pérdida de Burg
  evitada por la variante. Hay 70.272 pares y 5.140 combinaciones observadas
  con sus conteos. No son ensayos independientes ni validación con personas.

**Siguiente paso:** reconstruir sin ajustes las trayectorias en Hz de Burg y
E en las explosiones al 3,125 %, tramas 8–10. Separar error firmado antes de
suavizar, desplazamiento hacia adelante y corrección de la pasada hacia
atrás; revisar anchos de banda y cortes de trayectoria. Contrastar con
fricación al 100 %. Primero exigir paridad exacta con la salida congelada.
Así se podrá distinguir un efecto de proximidad al umbral de un cambio en
el seguimiento temporal.
