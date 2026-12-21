# 8.7 | Gramáticas de dígitos y autómatas finitos

[Protocolo previo](connected_grammar_protocol_87.md) ·
[Controles](connected_grammar_controls_87.sha256) ·
[Agregados](connected_grammar_87.csv) ·
[Autómatas](../../experiments/connected_grammar_87.py) ·
[Evaluación](../../scripts/benchmark_connected_grammar.py) ·
[Pruebas](../../tests/test_connected_grammar.py)

## Decisión

**Las restricciones reducen las inserciones, pero apenas recuperan mensajes
completos.** Conservar C digital libre como referencia. Para una tarea cuyo
formato se conozca de antemano, pasan los criterios el formato amplio en
ambos HMM y el corto solo en el gaussiano. No cambiar la aplicación ni
escoger formato según la duración o el resultado de una toma.

Panel principal: 65 secuencias de una voz, 141 dígitos, sin pausa añadida.
S/D/I son sustituciones, omisiones e inserciones. WER = 100 × (S+D+I)/141;
puede superar el 100 %. «Largo» y «Exactas» cuentan secuencias con el
número correcto de dígitos y con toda la transcripción correcta.

| HMM con C | Formato | S / D / I | WER | CER | Largo | Exactas |
|---|---|---:|---:|---:|---:|---:|
| Discreto | Libre | 56 / 1 / 80 | 97,16 % | 80,79 % | 23 | 9 |
| Discreto | Amplio | 57 / 1 / 72 | 92,20 % | 76,35 % | 23 | 9 |
| Discreto | Corto | 56 / 2 / 56 | 80,85 % | 66,67 % | 24 | 9 |
| Discreto | Pares | 53 / 2 / 61 | 82,27 % | 68,31 % | 31 | 13 |
| Gaussiano | Libre | 41 / 1 / 67 | 77,30 % | 65,19 % | 29 | 16 |
| Gaussiano | Amplio | 41 / 1 / 61 | 73,05 % | 61,41 % | 29 | 16 |
| Gaussiano | Corto | 44 / 0 / 47 | 64,54 % | 54,52 % | 30 | 16 |
| Gaussiano | Pares | 42 / 0 / 47 | 63,12 % | 52,87 % | 37 | 22 |

En el gaussiano corto cambian ocho transcripciones. Hay 20 inserciones
menos, una omisión menos y tres sustituciones más. Ninguna secuencia pasa
de incorrecta a exacta. El formato de pares parece mejor en este panel,
pero excluye las nueve secuencias de tres dígitos: cubre solo 56/65.
Recupera siete exactas y pierde una. Es un contraste negativo, no una
opción para este conjunto. Las referencias incompatibles siguen en el
denominador. Amplio y corto cubren 65/65. Todos cubren los 150 pares.

### Controles y pausas

Sin los costes de C, el WER del panel principal en libre, amplio, corto
y pares es 188,65 / 165,96 / 119,15 / 123,40 % en el discreto y
95,74 / 89,36 / 75,89 / 76,60 % en el gaussiano. A continuación, WER (%)
de C. Las repeticiones son pares entre voces diferentes (300 dígitos).
Solo el corto discreto sin pausa recupera una exacta en repeticiones;
en las otras condiciones amplio y corto conservan el número de exactas.

| Panel | HMM | Pausa | Libre | Amplio | Corto | Pares |
|---|---|---:|---:|---:|---:|---:|
| Una voz | Discreto | 0 ms | 97,16 | 92,20 | 80,85 | 82,27 |
| Una voz | Gaussiano | 0 ms | 77,30 | 73,05 | 64,54 | 63,12 |
| Una voz | Discreto | 80 ms | 106,38 | 100,71 | 89,36 | 93,62 |
| Una voz | Gaussiano | 80 ms | 73,76 | 69,50 | 59,57 | 60,28 |
| Una voz | Discreto | 240 ms | 112,77 | 106,38 | 91,49 | 94,33 |
| Una voz | Gaussiano | 240 ms | 73,76 | 69,50 | 60,28 | 60,99 |
| Repetición | Discreto | 0 ms | 111,00 | 104,33 | 95,00 | 93,67 |
| Repetición | Gaussiano | 0 ms | 77,00 | 73,33 | 66,33 | 61,67 |
| Repetición | Discreto | 80 ms | 114,00 | 106,67 | 97,33 | 102,67 |
| Repetición | Gaussiano | 80 ms | 79,00 | 74,00 | 66,00 | 63,00 |
| Repetición | Discreto | 240 ms | 116,33 | 109,00 | 99,00 | 102,00 |
| Repetición | Gaussiano | 240 ms | 79,00 | 74,00 | 66,00 | 63,00 |

### Fondo y caminos imposibles

No hubo fallos de camino en voz ni palabras o fallos en ceros de 80 y
240 ms. En los 450 bloques candidatos a fondo de 100 ms, con o sin C:

- Libre y amplio producen palabras en 450 bloques discretos y 449 gaussianos.
- Corto y pares necesitan al menos dos dígitos o solo silencio. Cada
  dígito necesita cinco tramas y el bloque solo tiene ocho. El gaussiano
  puede emitir todo como silencio: cero alarmas. Esto no demuestra rechazo
  de ruido en grabaciones más largas.
- En el discreto, el silencio solo emite el símbolo de cero digital.
  **Los 450 bloques quedan sin camino** con corto y pares. No son 450
  silencios detectados. Este fallo descalifica al corto discreto.

## Reimplementación

1. Repetir [8.3](connected_digits_83.md) con las 480 tomas de entrenamiento
   y 300 de validación de desarrollo, sin prueba. Ajustar normalización,
   codebook, HMM y perfil de duración solo en entrenamiento. Mantener el
   silencio digital, no la mezcla. Las mismas observaciones se usan para
   todos los formatos. Los montajes reutilizan tomas de palabras reales
   aisladas. No sumar paneles y réplicas como observaciones independientes
   ni extrapolar a voz continua natural.
2. Usar un estado inicial 0. En libre cada dígito vuelve a 0. En la
   cadena acotada cada dígito, incluso repetido, pasa de q a q+1 hasta 6.
   El silencio consume tramas pero mantiene q. Estados finales: 0 siempre
   (solo silencio en la cadena), más 1–6 en amplio, 2–4 en corto o 2 y 4
   en pares. No añadir arcos sin consumo ni renormalizar transiciones.
3. Para cada inicio s y palabra w, acumular el mejor camino interno
   L(s,t,w) desde el primer estado hasta el último, con fin exclusivo t.
   Sea E(s,q,w) la mejor entrada tras q dígitos. Inicializar E(0,0,w)
   a −ln(número de modelos), el resto a −∞. Al terminar w calcular
   el máximo sobre s de E(s,q,w) + L(s,t,w) − coste(w,t−s) y enviarlo
   al estado alcanzado por w. El control no paga coste. Para [C](connected_duration_85.md)
   cada dígito paga ln(1000) más la mitad del cuadrado de su desviación
   tipificada en log duración. Silencio no paga. No fusionar los inicios
   antes de aplicar este coste.
4. Para la entrada siguiente maximizar sobre las palabras terminadas
   sumando el arco de reinicio de [8.1](connected_hmm_81.md). Guardar
   inicio y predecesor. Al consumir toda la señal, maximizar solo en
   finales admitidos, sumar ln(0,4) + ln(0,25) y reconstruir hacia atrás.
   Si el óptimo libre es válido, ya es óptimo restringido y se conserva
   su desempate. Si no, buscar en el producto completo, sin truncar.
   Comprobar puntuaciones y reconstrucción con enumeración independiente
   sobre 252 entradas binarias de una a seis tramas entre ambas familias.
5. Puntuar después de buscar con [8.2](connected_metrics_82.md). Las tasas
   del CSV son fracciones. Los tiempos son tramas de salto 10 ms para
   aciertos alineados. `covered` y `length_correct` cuentan secuencias de
   voz. `changed` cuenta cambios de texto o de existencia de camino frente
   a libre. `recovered/regressed` cuentan exactas ganadas/perdidas frente a
   libre; `gained/lost`, frente al control del mismo formato. Separar
   `no_path_quiet` de `quiet_false`. Bordes y pausas son solo métricas.

## Reproducción

Las dos ejecuciones locales dieron 144 filas idénticas byte a byte.
Paridad con 36 filas digitales de 8.6.1, dos de selección de 8.6, 32
de 8.5 y 16 de 8.3. Las [huellas de 8.7](connected_grammar_freeze_87.sha256)
fijan las reglas, el código y los resultados, no pesos de modelos privados.

Usar los [insumos autorizados de 8.3](connected_digits_83.md#reproducción).
Las pruebas no requieren corpus. El evaluador exige destinos nuevos y
comprueba los controles antes y después. Solo escribe agregados.

```bash
shasum -a 256 -c docs/recognition/connected_grammar_freeze_87.sha256
python3 -B -m unittest discover -s tests -p 'test_connected_grammar.py' -q
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
tmp=$(mktemp -d)
for run in a b; do
  python3 -B -m scripts.benchmark_connected_grammar \
    --models "$MODELS" --selection "$SELECTION" --archive "$ARCHIVE" \
    --output "$tmp/$run" || exit 1
done
diff -r "$tmp/a" "$tmp/b"
cmp "$tmp/a/connected_grammar_87.csv" docs/recognition/connected_grammar_87.csv
```
