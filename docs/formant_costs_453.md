# 4.5.3: coste exterior y continuidad de los formantes

**Dos regresiones, dos mecanismos.** Con tres tramas derechas, la ruta
previa pierde sobre todo por la puntuación local de F2 en el exterior.
Con cinco, mantener la asignación anterior exigiría saltos simultáneos
de F2 y F3 **entre las tramas exteriores 2 y 3**, no en el límite del
núcleo ni en la última trama añadida. No se modificó 4.5.

## Diseño

[Protocolo](formant_costs_protocol_453.md) y [análisis previo](formant_context_452.md).
Se verificaron los manifiestos hasta [4.5.2](formant_context_452.sha256)
y se reprodujeron sus cinco tablas. Panel congelado de 50 clips de desarrollo
de MSWC español: de 12 núcleos con ambas referencias, cuatro no medibles,
dos regresiones y seis controles conjuntos. Las lecturas visuales se usan
para definir el núcleo y evaluar las medianas, no para asignar polos.
No hay Kalman, nuevos hablantes ni ajustes de parámetros.

En cada primera pérdida de 4.5.2 se amplía la ventana un paso y se calculan
dos rutas sobre los mismos candidatos Burg. La libre minimiza el coste
original. La restringida conserva **toda la terna del núcleo del paso anterior**
y reoptimiza el exterior. Se informa restringida menos libre: una diferencia
positiva encarece mantener la ruta anterior. Las unidades de coste no son Hz
ni probabilidades. Los pasos se separan 10 ms entre centros; las ventanas
de 30 ms se solapan.

## Sólo contexto derecho

| Paso | Local exterior F1 | F2 | F3 | Total local | Continuidad exterior F1 | F2 | F3 | Total continuidad |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 0 | +4,439 | −1,049 | +3,390 | 0 | +0,477 | −0,598 | −0,121 |
| 5 | 0 | −3,471 | +1,927 | −1,544 | 0 | +2,502 | +3,060 | +5,562 |

### Paso 3: domina el coste local de F2

| Término exterior | F2 | F3 | Suma con F1 |
|---|---:|---:|---:|
| Ancho de banda | +1,533 | −0,033 | +1,500 |
| Contraste espectral | +1,142 | −0,231 | +0,911 |
| MDL | +0,071 | +0,279 | +0,350 |
| Rango | 0 | 0 | 0 |
| Apoyo entre órdenes | +1,693 | −1,064 | +0,629 |

El apoyo entre órdenes es el mayor término de F2, pero al sumar formantes
domina el ancho. F3 compensa parte de la diferencia. El coste local de F2
sube en las tres tramas exteriores (+1,700, +1,527 y +1,212). Con interior
y cruce incluidos, el margen final es **+0,415**. No puede atribuirse la
pérdida sólo al último polo incorporado.

### Paso 5: continuidad en dos posiciones

En el paso 5 el coste local favorece mantener la ruta anterior. Sin embargo,
el enlace 2→3 aporta +2,720 en F2 y +2,715 en F3, un total de +5,435 de
los +5,562 netos de continuidad exterior. Los enlaces 3→4 y 4→5 no aportan
diferencia. El margen global, con interior y cruce, es **+1,589**.

| Salto absoluto 2→3 | Ruta libre | Ruta restringida | Media libre de seis controles |
|---|---:|---:|---:|
| F2 | 42,0 Hz | 561,7 Hz | 22,6 Hz |
| F3 | 42,8 Hz | 594,7 Hz | 33,3 Hz |

Los Hz se añadieron como contraste exploratorio. Ambos saltos restringidos
superan los 450 Hz donde la penalización se satura. Son movimientos entre
polos elegidos en rutas hipotéticas, no saltos físicos medidos del tracto
vocal. F3 aporta ligeramente más en la suma exterior, pero el enlace
dominante afecta a ambos. La atribución depende de la ventana: al extender
ambos lados hasta el paso 5, F2 aporta +5,291 y F3 +0,509.

## Controles y evidencia acústica

Los seis controles conservaron la terna central en cada paso equiparado.
Por construcción sus diferencias de coste son cero, no sus costes absolutos.
En el barrido bilateral al paso 5, sólo cuatro controles pudieron crecer
por la izquierda; los seis crecieron por la derecha. Los seis contrastes
de pérdidas reproducen dos núcleos, no seis observaciones independientes.

Se comparó la variación total (TV) entre espectros de potencia normalizados
de tramas vecinas, y 10 log10 del cociente de sus energías. Se duplican los
bins interiores del espectro unilateral, no DC ni Nyquist. Son medidas de
la señal preenfatizada con Hamming, sin consultar la trayectoria.

| Paso de pérdida | Enlace exterior | TV | Rango TV controles | Cambio dB | Rango dB controles |
|---|---|---:|---:|---:|---:|
| 3 | 2→3 | 0,418 | 0,263 a 0,630 | −6,58 | −5,68 a −0,79 |
| 5 | 2→3 | 0,214 | 0,263 a 0,630 | +0,29 | −5,68 a −0,79 |
| 5 | 4→5 | 0,217 | 0,358 a 0,528 | +0,28 | −7,80 a +0,38 |

La primera regresión coincide con una caída de energía mayor que las seis
de control en ese paso. En la segunda, la variación espectral del enlace
dominante es **menor**, no mayor, que en esos controles. Los rangos son
descriptivos, no umbrales. Las marcas adicionales de «uno» de 4.3.4,
verificadas y enlazadas por igualdad exacta del audio, no aportaron
intervalos anotados para los ocho núcleos analizados. No se puede afirmar
ni descartar una frontera fonética. Ceros en las columnas fonéticas sin
cobertura no significan ausencia de transición.

## Cálculo y reproducción

Para cada polo y posición se reconstruyen cinco términos del Consensus de
4.2: ancho/450; −0,4 por contraste de potencia media ±100 frente a ±500 Hz
limitado a [0,3]; +0,4 por exceso MDL respecto del mínimo dividido por 20
y limitado a [0,2]; distancia fuera del rango de la posición dividida por
100; y −0,6 por el apoyo de los otros órdenes. Cada orden aporta como máximo
un voto triangular de radio 150 Hz. Para cada enlace y posición se usa
min(|salto en Hz|/150, 3). Se comprueban los costes locales y los márgenes
con tolerancia 1e-8, y los CSV previos a seis decimales.

Desde la raíz, con los paneles privados 4.3.1 y 4.3.4 y destinos nuevos:

```sh
.venv/bin/python -B scripts/audit_formant_context.py trained_models/recheck452
for f in paired coverage summary curves margins; do
  cmp "trained_models/recheck452/$f.csv" "docs/formant_context_${f}_452.csv" || exit 1
done
.venv/bin/python -B scripts/audit_formant_costs.py trained_models/recheck453
QT_QPA_PLATFORM=offscreen .venv/bin/python -B -m unittest discover -s tests
```

[Implementación](../signal_lab/formant_costs.py), [CLI](../scripts/audit_formant_costs.py)
y [pruebas](../tests/test_formant_costs.py). Agregados:

- [Márgenes](formant_costs_margins_453.csv): medias y recuentos por paso y dirección.
- [Formantes](formant_costs_roles_453.csv): términos exteriores por posición, interior y cruces.
- [Trayectoria](formant_costs_trace_453.csv): distancia 1 = cruce, 2 = enlace 1→2, etc.;
  `free_local` y `free_edge` son costes de la ruta libre, no diferencias.
- [Acústica](formant_costs_acoustic_453.csv): medias, extremos y cobertura de marcas.

**Decisión:** cerrar este diagnóstico sin reducir globalmente la continuidad.
La siguiente comparación puede probar contexto limitado y continuidad
adaptativa por separado contra 4.5, sin límites anotados durante inferencia
y sin elegir sus parámetros a partir de estas dos pérdidas.
