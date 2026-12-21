# 7.1.2 | ¿Cuánto se gana cambiando el estimador de F3?

**Recomendación: conservar 4.5 y cerrar las iteraciones 7.1.x.** De las
cuatro alternativas congeladas, ninguna mejoró F3 en /o/ o /u/ y ninguna
ganó aciertos a 10 dB. No cambió el audio generado. El resultado no mide
naturalidad, inteligibilidad ni reconocimiento de palabras.

[Protocolo previo](transformation_margins_protocol_712.md) ·
[Huellas](transformation_margins_controls_712.sha256) ·
[Aciertos y pérdidas](transformation_gains_712.csv) ·
[Costes](transformation_margins_712.csv) ·
[Diagnóstico](../signal_lab/transformation_margins.py) ·
[Evaluador](../scripts/audit_transformation_margins.py)

## Rendimiento observable

Cada columna tiene los mismos 240 diseños sintéticos (48 por vocal).
Aplicar [7.1](transformation_71.md) con tono y duración originales y escala
0,90. Sobre la misma onda comparar [4.5](formant_tracking_45.md) y las
[variantes de 4.8](formant_consensus_48.md). Desde la muestra 1280 a 8 kHz
hay 14 tramas de 30 ms cada 10 ms. Por señal, tomar la mediana temporal de
las ternas finitas por coordenada. Acertar F3 exige quedar a ±100 Hz del
centro de diseño multiplicado por 0,90. Una ausencia no suma aciertos.

| Estimador | Limpio | 20 dB | Cambio en puntos | 10 dB | Cambio en puntos |
|---|---:|---:|---:|---:|---:|
| 4.5 | 240 | 76 | 0 | 18 | 0 |
| A: ancho | 240 | 76 | 0 | 18 | 0 |
| B: apoyo por posición | 240 | 82 | +2,50 | 18 | 0 |
| C: contraste | 240 | 77 | +0,42 | 16 | −0,83 |
| D: combinación | 240 | 83 | +2,92 | 17 | −0,42 |

A 20 dB, D pasa de 31,67 % a 34,58 %: gana dos /a/, cuatro /e/ y una
/i/ sin pérdidas. A 10 dB pasa de 7,50 % a 7,08 % al perder una /e/.
En limpio baja de 232 a 228 aciertos de F2. Los cinco métodos aciertan
F3 en 1/48 de /o/ y 0/48 de /u/ a 20 dB, y en 0/48 de cada una a 10 dB.
El CSV publica además F1, F2, acierto simultáneo de los tres, mediana
del error absoluto de F3 y cambios emparejados (`gain`, `loss`).

El criterio previo exige a la misma alternativa al menos +5 puntos
(12 señales netas) en cada nivel ruidoso, mejora en ambas vocales en
cada nivel y ausencia de regresiones globales en F1/F2 y F3 limpia.
Es un criterio práctico para invertir otra iteración, no significación
estadística. Ninguna lo cumple. No hay evidencia para promover otra
configuración ni para esperar una ganancia de reconocimiento.

## Margen con información privilegiada

Hay dos preguntas diferentes. **Por trama**, la unión de ternas
legales con F3 próxima pone un techo a la selección antes de suavizar.
**Por señal**, el control `oracle` filtra las ternas con la referencia solo
donde existe una opción próxima, reoptimiza toda la trayectoria por
programación dinámica (DP) y aplica el suavizado original. No optimiza
la mediana final, por lo que no es un máximo garantizado.

| Nivel | Aciertos DP / 3360 | Tramas viables / 3360 | Señales 4.5 / 240 | Señales con referencia / 240 |
|---|---:|---:|---:|---:|
| Limpio | 3326 | 3360 | 240 | 240 |
| 20 dB | 1032 | 2578 | 76 | 199 |
| 10 dB | 199 | 2032 | 18 | 168 |

No interpretar 199 y 168 como metas pronosticadas. En /u/ a 10 dB,
el control recupera F3 en 30/48 pero F2 sigue en 0/48. Incluso conocer
la zona de F3 no resuelve la terna. Las frecuencias de diseño no están
disponibles en voz real y un polo cercano puede coincidir por azar.

## Costes de selección

Para cada fallo de DP con alternativa viable se hacen dos comparaciones.
Se usan los mismos polos y orden de desempate. Las cifras son medias por
trama afectada, en unidades de coste, no porcentajes ni Hz.

1. Comparar la mejor terna local con F3 próxima contra la mejor sin
   restricción. Restar por posición F1, F2 y F3. La contribución de F3
   se desglosa en ancho, contraste, MDL, rango y apoyo entre órdenes.
   Un valor positivo encarece la elección cercana.
2. Por separado, exigir F3 próxima en una sola trama y volver a resolver
   la ruta completa, dejando las demás libres. El sobrecoste de ruta es
   la diferencia local en esa trama más la diferencia local exterior
   y las diferencias de continuidad de F1, F2 y F3 en todos los enlaces.
   Cada enlace aporta min(|salto en Hz|/150, 3) por posición. No se suman
   estos ensayos para simular la intervención simultánea.

| Vocal y nivel | Fallos con opción | Margen local | Parte local F2 | Parte local F3 | Sobrecoste de ruta | Continuidad F3 de la ruta |
|---|---:|---:|---:|---:|---:|---:|
| /o/ 20 dB | 378 | 1,16 | 0,08 | 1,08 | 4,76 | 3,68 |
| /u/ 20 dB | 373 | 1,47 | 0,52 | 0,95 | 5,69 | 3,92 |
| /o/ 10 dB | 344 | 1,58 | 0,59 | 0,99 | 6,69 | 4,21 |
| /u/ 10 dB | 352 | 1,57 | 0,60 | 0,96 | 7,22 | 4,48 |

En las cuatro filas, la continuidad de F3 es el mayor componente medio
del sobrecoste de ruta. Esto describe la penalización por apartarse de
una trayectoria ya establecida, no demuestra que reducir esa penalización
mejore la señal. El margen local y el sobrecoste de ruta usan óptimos
diferentes. No deben sumarse. Las tramas se solapan; no son observaciones
independientes. En el CSV los costes quedan vacíos si no hay fallos viables.

## Reproducir

Desde la raíz con el entorno del proyecto, sin dispositivos ni corpus:

```bash
tmp=$(mktemp -d)
git show b5a7c95:docs/transformation_f3_711.csv > "$tmp/ref.csv" &&
python3 -B -m scripts.audit_transformation_margins "$tmp/a" --workers 7 --reference "$tmp/ref.csv" &&
python3 -B -m scripts.audit_transformation_margins "$tmp/b" --workers 4 --reference "$tmp/ref.csv" &&
diff -r "$tmp/a" "$tmp/b"
for f in "$tmp/a"/*.csv; do cmp "$f" "docs/$(basename "$f")"; done
python3 -B -m unittest discover -s tests -p 'test_transformation_margins.py' -q
```

La referencia de [7.1.1](https://github.com/marting07/speech-processing/pull/28)
se verifica por SHA-256. Si ese commit no está disponible, omitir la
extracción y el argumento `--reference` para ejecutar solo el contraste
con 7.1. Localmente se comprobaron los 18 grupos contra ambas referencias
y las dos ejecuciones produjeron CSV idénticos. No se ajustaron parámetros.
