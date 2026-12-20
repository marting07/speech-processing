# 4.3.3: localización adaptativa de la primera vocal de «uno»

La prioridad temporal B recuperó los tres centros tardíos sin perder el
acierto anterior **en los cuatro acuerdos de 4.3.1**. No hay 30 referencias.
Los 26 restantes no son fallos ni aciertos en esa comparación. Las mismas
marcas motivaron la investigación, por lo que esto no valida un modelo nuevo
en voces independientes. El localizador original sigue siendo el predeterminado.

[Protocolo fijado antes de puntuar](uno_protocol_433.md) ·
[Resultados agregados](uno_results_433.csv) · [Diagnóstico anterior](uno_timing_432.md)

## Comparación

Cada celda de aciertos cuenta centros en la referencia semiabierta. La última
pareja de columnas muestra las medianas del error absoluto respecto del punto
medio y de la intersección/unión de los intervalos en los cuatro acuerdos.
Los lectores A y B son las dos lecturas visuales de IA originales. Sus
muestras se solapan y no se suman.

| Método | Acuerdo | Lector A | Lector B | Error (ms) | IoU |
|---|---:|---:|---:|---:|---:|
| Original 70 ms | 1/4 | 7/10 | 5/9 | 47 | 0,1882 |
| A: energía logarítmica | 1/4 | 6/10 | 4/9 | 42 | 0,2099 |
| B: prioridad inicial | 4/4 | 7/10 | 8/9 | 7 | 0,7339 |
| C: estabilidad espectral | 1/4 | 6/10 | 4/9 | 47 | 0,1882 |
| D: duración adaptativa | 1/4 | 6/10 | 5/9 | 47 | 0,1882 |
| Control fijo 50 ms | 1/4 | 5/10 | 5/9 | 47 | 0,1506 |
| Control fijo 60 ms | 2/4 | 7/10 | 6/9 | 47 | 0,2108 |

Los siete métodos localizaron los mismos 29/30 clips. En el omitido las
rachas válidas de tres o cuatro tramas solo daban centros en la segunda
mitad, y no hubo cinco tramas admisibles consecutivas. La variante D eligió
50 ms en siete, 60 ms en siete y 70 ms en quince. Cambiar solo la duración
no resolvió la selección tardía.

Con B, el error absoluto mediano bajó de 21 a 8,25 ms para A y de 15 a
5 ms para B. Frente al lector A se recuperaron dos aciertos, pero dos
ventanas antes correctas quedaron demasiado temprano. Frente al lector B
se recuperaron tres sin pérdidas. No equivale a una mejora demostrada de
formantes ni de reconocimiento: **no se ejecuta LPC ni se modifica la app**.
Conviene contrastar B con nuevas marcas independientes, en particular donde
la primera vocal sea corta o dudosa, antes de ajustar su penalización.

## Reproducción

El [comparador](../scripts/benchmark_uno_adaptive.py) verifica el cierre
privado de 4.3.1, conserva el orden de 4.3.2 y comprueba la paridad exacta de
la búsqueda base por grabación. El [DSP](../signal_lab/uno_adaptive.py)
solo recibe muestras. No se sobrescriben archivos. Usar una ruta de salida
nueva. Sin la cohorte local se pueden ejecutar las [pruebas](../tests/test_uno_adaptive.py).

```sh
set -e
umask 077
P=trained_models/private_vowels_431
V=trained_models/private_uno_433
PY=.venv/bin/python
mkdir -p "$V"
"$PY" -B scripts/benchmark_uno_adaptive.py "$P" "$V/reproduce.csv"
cmp "$V/reproduce.csv" docs/uno_results_433.csv
"$PY" -B -m unittest discover -s tests -p test_uno_adaptive.py
```

En el CSV, clips y ventanas corresponden a toda la muestra y se repiten por
grupo. refs, hits, gained, lost, missing, early y late solo cuentan casos con
referencia. Las medianas usan detecciones comunes con el original (paired).
No hay anotaciones de /n/ ni /o/ en las hojas de 4.3.1.

## Control secundario opcional

Dos lectores separados pueden completar las hojas ampliadas conforme a la
[guía](uno_reader_432.md), sin consultar este informe. Conservar la plantilla,
una fila por código, notas ante regiones faltantes y tiempos no superpuestos.
El coordinador debe asegurar que recibieron las láminas originales en el orden
de 4.3.2. Guardar los CSV privados como a.csv y b.csv en una carpeta nueva
S, sin tocar el cierre anterior. No mezclar modalidad visual y escucha.

```sh
S="$V/secondary"
"$PY" -B scripts/uno_secondary.py "$P" "$S"
"$PY" -B scripts/benchmark_uno_adaptive.py "$P" "$V/extended.csv" --secondary "$S"
```

El [cierre adicional](../scripts/uno_secondary.py) comprueba las dos hojas
y las muestras ordenadas. No acredita independencia humana. El grupo zoom
separa el consenso ampliado del original y zoom_short es su subconjunto
inferior a 50 ms. Los conteos miss_in_n y miss_in_o indican centros fallidos
que caen en una de esas regiones anotadas, no inferencias de fonemas.
