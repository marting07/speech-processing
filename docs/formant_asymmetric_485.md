# 4.8.5: suavizado asimétrico de F2

**Conservar los cortes compartidos de 4.5 y D.** En ambas rutas, bloquear
el paso hacia atrás y mantener el historial hacia delante aporta 3 aciertos
conjuntos netos sobre 14.400 tramas (+0,021 puntos porcentuales). Son
13 más que al dejar pasar la información en ambos sentidos. No se cumplen
los [criterios previos](formant_asymmetric_protocol_485.md): hay
regresiones por vocal y a 10 dB, y más ternas que requieren sustitución.

## Panel completo

720 ondas sintéticas de desarrollo: 240 configuraciones en limpio, a 20 y
a 10 dB. Por onda, 6 tramas de transición y 14 estables. Acierto conjunto:
F1, F2 y F3 simultáneamente a ±100 Hz de sus referencias. Las 108 omisiones
por ruta cuentan como fallos. Los MAE usan las 14.292 detecciones. Hay
12.820 pares válidos adyacentes por ruta sin atravesar huecos ni regiones.

| Ruta | Tratamiento de F2 | Aciertos | % | Gana / pierde | Saltos | Guardas |
|---|---|---:|---:|---:|---:|---:|
| 4.5 | Compartido | 7.981 | 55,4236 | 0 / 0 | 792 | 0 |
| 4.5 | Bidireccional | 7.971 | 55,3542 | 30 / 40 | 785 | 15 |
| 4.5 | Asimétrico | 7.984 | 55,4444 | 22 / 19 | 784 | 10 |
| D | Compartido | 7.982 | 55,4306 | 0 / 0 | 710 | 0 |
| D | Bidireccional | 7.972 | 55,3611 | 26 / 36 | 706 | 13 |
| D | Asimétrico | 7.985 | 55,4514 | 20 / 17 | 706 | 11 |

Cada fila se compara con el control compartido de **su propia** ruta DP.
Saltos cuenta pares con cambios de salida >350 Hz en algún formante.
Guardas cuenta ternas suavizadas inválidas sustituidas completas por la
medición DP, no omisiones. Todas las salidas detectadas son válidas.
En la comparación directa del asimétrico contra el bidireccional, gana
26 y pierde 13 en 4.5; gana 25 y pierde 12 en D.

| Ruta | F2 gana / pierde | MAE F2 compartido → asimétrico (Hz) | Saltos F2 | Configuraciones mejores / iguales / peores |
|---|---:|---:|---:|---:|
| 4.5 | 78 / 71 | 143,2585 → 143,2271 | 294 → 252 | 14 / 215 / 11 |
| D | 68 / 58 | 137,4864 → 137,4504 | 275 → 244 | 10 / 220 / 10 |

Las configuraciones suman los tres niveles por acierto conjunto. F1 y F3
no cambian de acierto individual en ninguna trama; la guarda puede cambiar
su valor en Hz. En D sus MAE suben de 25,5443 a 25,5454 y de 206,2747
a 206,2766 Hz. Son cambios pequeños pero no pasan el criterio sin redondeo.

## Cuándo cambia el resultado

Saldo conjunto frente a cortes compartidos. Cada bloque de columnas
(vocal, ruido, región) desglosa los mismos tres aciertos netos.

| Ruta | /a/ | /e/ | /i/ | /o/ | /u/ | Limpio | 20 dB | 10 dB | Transición | Estable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4.5 | 0 | +2 | −2 | +3 | 0 | +2 | +6 | −5 | +6 | −3 |
| D | 0 | +1 | +1 | +2 | −1 | +2 | +3 | −2 | +2 | +1 |

El contexto se clasifica según qué lados del intervalo compartido
ampliaría el control bidireccional, como en [4.8.4](formant_history_484.md).
El asimétrico sólo admite la ampliación izquierda.

| Contexto | Tramas 4.5 / D | Saldo conjunto vs. compartido 4.5 / D | Saldo vs. bidireccional 4.5 / D |
|---|---:|---:|---:|
| Ninguno | 7.519 / 7.972 | 0 / 0 | 0 / 0 |
| Sólo futuro | 1.775 / 1.733 | 0 / 0 | +19 / +19 |
| Sólo pasado | 3.734 / 3.590 | −2 / −1 | 0 / 0 |
| Ambos | 1.264 / 997 | +5 / +4 | −6 / −6 |

Evitar que el futuro reescriba el pasado recupera aciertos frente al
bidireccional en el grupo de sólo futuro. En tramas entre dos o más
saltos exclusivos de F3 se pierden seis frente a ese control en cada
ruta. **Las 10 y 11 guardas se concentran en este último grupo y en
la región estable.** Allí el MAE de F2 para el grupo de ambos lados
(en ambas regiones combinadas) crece 2,99 y 4,08 Hz frente al compartido.
Son agrupaciones descriptivas, no estimaciones independientes.

### Transición de /i/ a 10 dB

48 configuraciones, 288 tramas y 287 detecciones por ruta. Las tres cifras
de cada celda siguen el orden compartido / bidireccional / asimétrico.

| Ruta | Aciertos conjuntos | Aciertos F2 | MAE F2 (Hz) |
|---|---:|---:|---:|
| 4.5 | 15 / 13 / 14 | 68 / 62 / 66 | 405,44 / 407,58 / 408,48 |
| D | 13 / 8 / 12 | 60 / 55 / 58 | 417,85 / 420,78 / 420,57 |

El asimétrico protege las 57 y 61 tramas de sólo futuro. La pérdida
conjunta restante respecto al compartido en cada ruta ocurre al añadir
sólo pasado. No interviene la guarda. No se resuelve este problema
con la dirección del suavizado.

## Implementación y comprobaciones

1. Reproducir las dos rutas desde la onda completa a 8 kHz con ventana
   de 30 ms y paso de 10 ms. No pasar referencias, etiquetas, SNR ni
   regiones al cálculo. Usar sus frecuencias y anchos DP congelados.
2. En F2 mantener posición y velocidad con transición F = [[1,dt],[0,1]],
   Q = 4·10⁹ ggᵀ, g = [dt²/2,dt]ᵀ, R = clip((B/5)²,100,14400).
   Inicializar con la frecuencia medida, velocidad cero y covarianza
   diag(R,10⁶). Reiniciar en huecos o saltos >350 Hz de F1 o F2.
   Ante salto exclusivo de F3 conservar el estado filtrado y su covarianza.
3. En sentido inverso, aplicar la corrección de intervalo fijo
   Jₜ(xˢₜ₊₁ − F xᶠₜ), con Jₜ = Pₜ Fᵀ (F Pₜ Fᵀ + Q)⁻¹, excepto en los
   cortes compartidos donde se omite. Así la última trama antes del salto
   queda filtrada, no corregida por el segmento posterior. No es un filtro
   causal: dentro del segmento sí hay información futura. Esta protección
   se refiere al suavizado, no a la elección previa de la ruta DP.
4. F1 y F3 se suavizan con cortes compartidos. Aplicar la guarda conjunta
   original (finitud, separación ≥180 Hz, F1 ≥100 y F3 ≤3750 Hz).
   Validar contra un segundo cálculo: para cada bloque compartido [a,b)
   ejecutar el suavizador congelado desde el último reinicio de F2 hasta
   b, reteniendo sólo [a,b). Comprobar el filtrado, los valores antes y
   después de la guarda a 1e−8 Hz, las sustituciones y la cobertura.

## Reproducción

[Módulo](../signal_lab/asymmetric_f2.py) · [Evaluador](../scripts/benchmark_asymmetric_f2.py) ·
[Pruebas](../tests/test_asymmetric_f2.py) · [Huellas de 4.8.4](formant_history_484.sha256).

Desde la raíz, con directorios de salida inexistentes:

```sh
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests
for dir in trained_models/replay485 trained_models/repeat485; do
  .venv/bin/python -B scripts/benchmark_asymmetric_f2.py "$dir"
  for f in joint roles context decision; do
    cmp "$dir/$f.csv" "docs/formant_asymmetric_${f}_485.csv"
  done
done
diff -qr trained_models/replay485 trained_models/repeat485
```

Pasaron 507 pruebas y dos corridas idénticas. Se reprodujeron por SHA-256
los tres CSV completos de 4.8.4 en replay484 y se cotejaron 1.152 filas
de ambos controles con 4.8.3. Sin voz real, entrenamiento ni cambios en
la aplicación. No inferir generalización ni precisión de palabras aisladas.

- [Conjunto](formant_asymmetric_joint_485.csv): 432 filas. Voiced agrupa
  transición y parte estable sin crear un par adyacente entre regiones.
- [Roles](formant_asymmetric_roles_485.csv): 1.296 filas. Resets mide los
  reinicios hacia delante por salto, no las barreras hacia atrás.
- [Contextos](formant_asymmetric_context_485.csv): 32 filas. Control indica
  contra qué política se puntúa el asimétrico, sólo en detecciones comunes.
- [Decisión](formant_asymmetric_decision_485.csv): dos rutas, ninguna
  satisface los criterios para recomendar réplica.

**Siguiente paso:** antes de explorar más reglas de suavizado, medir en
las transiciones de /i/ a 10 dB cuántas tramas tienen una terna candidata
dentro de tolerancia y cuántas la pierden al elegir la ruta DP. Usar la
referencia sólo para esa auditoría, no para seleccionar polos.
