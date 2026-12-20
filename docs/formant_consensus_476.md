# 4.7.6: cinco componentes del coste local Consensus

**El contraste y el respaldo entre órdenes encarecen la alternativa con
F2 correcta en ambos grupos. El ancho de banda es el término que más
separa sus medias por trama.** No se probaron coeficientes nuevos ni se
cambió el seguidor. Las diferencias son descriptivas y se refieren a
ternas concretas, no al rendimiento de una variante.

## Qué se comparó

Se reprodujeron las 891 filas de [4.7.5](formant_reassignment_475.md).
Entre las 672 tramas estables sintéticas de /u/, con ruido bajo fijo y
ruido alto aumentado 10 dB (20/20 → 20/10), se usaron dos grupos
[definidos antes del análisis](formant_consensus_protocol_476.md):

- **Fallos (missed):** 181 aciertos finales que se pierden. En 20/10
  había una terna viable, pero fallaron tanto el mínimo local como la
  ruta de programación dinámica (DP).
- **Correcciones (rescued):** 154 aciertos finales mantenidos en ambas
  mezclas. En 20/10 el mínimo local falla y la ruta DP acierta. No son
  ganancias entre mezclas ni incluyen la única recuperación de 4.7.5.

En 20/10 se compara la terna de menor coste local con la de menor coste
local entre las que sitúan F2 a ±100 Hz del centro sintético. Esta segunda
terna sólo es una referencia diagnóstica: no se exige acierto de F1 o F3.
No se utiliza la referencia en la inferencia. La terna elegida por DP
se registra aparte. No hay coste de continuidad en el margen local.

## Resultados

Diferencia = coste de la alternativa menos el del mínimo local, sumando
F1, F2 y F3. Positivo perjudica la alternativa; negativo la favorece.
«Mayor» cuenta veces que fue el término positivo más grande de la terna.

| Término | Media fallos | Media correcciones | Mayor en fallos | Mayor en correcciones |
|---|---:|---:|---:|---:|
| Ancho | +0,0931 | −0,0777 | 21 | 6 |
| Contraste | +0,3042 | +0,2551 | 79 | 61 |
| MDL | +0,0404 | −0,0129 | 5 | 3 |
| Rango | −0,0195 | −0,0254 | 0 | 0 |
| Respaldo | +0,3210 | +0,3537 | 76 | 84 |
| **Margen total medio** | **+0,7392** | **+0,4928** | **181** | **154** |

Las medianas del margen fueron 0,6204 y 0,3856; no hubo empates. Contraste
o respaldo lideraron en 155/181 fallos y 145/154 correcciones. Que un
término sea el mayor no lo convierte en causa suficiente. Por ejemplo,
el ancho explica aritméticamente +0,1708 de la diferencia de medias de
+0,2464, pero por sí solo supera el margen en una sola trama de cada
grupo. Al menos un término supera el margen en 40/181 y 77/154 tramas.
Es una comparación entre los mismos dos candidatos, no una reevaluación
del mínimo entre todas las ternas.

### Por posición

| Contribución media | Fallos | Correcciones |
|---|---:|---:|
| F1 | −0,0009 | +0,0022 |
| F2 | +1,2090 | +0,9362 |
| F3 | −0,4689 | −0,4456 |

En las 335 alternativas, el polo de F2 es de orden 12. El ancho de ese
polo supera al elegido localmente en 112,34 Hz de media en los fallos y
32,61 Hz en las correcciones. La penalización de rango de F2 no distingue
las dos opciones en ninguna trama. El respaldo aporta +0,5236 y +0,5419
en F2; el contraste, +0,3891 y +0,3495. Un aporte positivo de respaldo
indica que el polo alternativo recibe **menos** recompensa entre órdenes.

La alternativa cambia F3 en 118/181 y 100/154 tramas, mientras F1 cambia
sólo una vez en cada grupo. El ahorro en F3 compensa parcialmente el
sobrecoste de F2. DP elige el mismo polo F2 que la alternativa en las 154
correcciones, pero la misma terna completa sólo en 45. No confundir el
coste local de esa alternativa con el coste de la ruta temporal.

### Controles

- Restringiendo el cambio absoluto de SNR local de F2 a ≤0,1 dB
  quedan 175 y 149 tramas. Márgenes medios: 0,7386 y 0,4951.
- Dando el mismo peso a cada configuración presente en cada grupo
  (23 y 28) se obtienen 0,7744 y 0,4766.
- Sólo siete configuraciones contienen ambos grupos. Con igual peso en
  esas siete, los márgenes son 0,7959 y 0,5724. Las mayores diferencias
  son respaldo (+0,1061) y ancho (+0,0958); la de contraste baja a +0,0100.
  No hay fundamento para señalar un único componente universal.

Las ventanas se solapan. Los grupos están seleccionados por el resultado
de DP, no son aleatorios ni representan el panel completo. No inferir
generalización a hablantes ni que reducir un peso mejoraría el seguimiento.

## Cálculo reproducible

1. En cada onda completa de 20/10 ejecutar el [seguidor congelado](../signal_lab/formant_tracking.py).
   Usar los polos Burg de órdenes 6, 8, 10 y 12, sin cambiar LPC 12 ni
   restringir el algoritmo a ese orden. Enumerar las ternas ordenadas
   con separación mínima de 180 Hz y conservar el orden de desempate.
2. [Reconstruir](../signal_lab/formant_costs.py) la matriz polo × posición
   × término. Para frecuencia f, ancho B, orden p y posición k:
   ancho = B/450; contraste = −0,4 × clip(P100 / max(P500, 1e−30), 0, 3);
   MDL = 0,4 × clip((MDL_p − min MDL)/20, 0, 2); rango = distancia en Hz
   al intervalo de k dividida entre 100; respaldo = −0,6 × suma de votos.
3. P100 y P500 son medias de magnitud FFT al cuadrado en ±100 y ±500 Hz
   alrededor del **polo**, no el contraste en dB de 4.7.3. MDL se calcula
   como n ln(max(energía residual media, 1e−30)) + p ln(n), n = 228.
   Los intervalos son [150,1050], [500,2800], [1700,3500] Hz. Cada otro
   orden aporta como máximo un voto: máximo de max(1 − |f−f'|/150, 0)
   entre sus polos admitidos, cero si no hay ninguno.
4. Verificar la suma de los cuatro primeros términos contra local y de
   los cinco contra consensus. [Comparar](../signal_lab/formant_consensus.py)
   los índices elegidos y la alternativa restringida, conservando signos
   y comprobando el margen con tolerancia 1e−8. Los índices son de base
   cero en el conjunto de polos de esa trama.
5. El [evaluador](../scripts/audit_formant_consensus.py) verifica la cadena
   de [huellas](formant_reassignment_475.sha256) antes y después y reproduce
   4.7.5 en un directorio temporal. Desde la raíz, con salidas nuevas:

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -B -m unittest discover -s tests
.venv/bin/python -B scripts/audit_formant_consensus.py trained_models/replay476
.venv/bin/python -B scripts/audit_formant_consensus.py trained_models/repeat476
diff -qr trained_models/replay476 trained_models/repeat476
for f in summary components configurations frames roles; do
  cmp "trained_models/replay476/$f.csv" "docs/formant_consensus_${f}_476.csv"
done
```

[Resumen](formant_consensus_summary_476.csv) ·
[Componentes y signos](formant_consensus_components_476.csv) ·
[Configuraciones](formant_consensus_configurations_476.csv) ·
[335 tramas](formant_consensus_frames_476.csv) ·
[1.005 posiciones](formant_consensus_roles_476.csv) ·
[Pruebas](../tests/test_formant_consensus.py).

En components, exceeds_gap compara cada aporte con el margen de la
terna completa. En roles, local, alternative y dp son costes absolutos
de los polos seleccionados en cada posición; enlazar por config y frame.
Los cortes all y local se solapan.

**Próxima etapa sugerida:** contrastar variantes de coste sobre el panel
completo, con métricas por vocal, ruido, acierto conjunto y saltos,
sin optimizar sobre estas 335 tramas. Conservar 4.5 como referencia.
