# Hoja de ruta de Speech Processing

**Prioridad actual: cerrar el estudio de formantes y pasar a síntesis.**
El laboratorio permite escuchar, visualizar y verificar la matemática de la
voz. Es independiente de los reconocedores de palabras aisladas. Para usarlo:
[guía de Signal Laboratory](docs/signal_laboratory.md). Para los otros modos:
[aplicación](README.md) y [sistemas de reconocimiento](docs/recognition/README.md).

Una etapa **evaluada** tiene resultados reproducibles, no necesariamente una
mejora ni una función en la interfaz. **Congelada** significa que los
experimentos la usan como referencia y no sobrescriben su implementación,
parámetros ni resultados. Las fases futuras son propuestas, no entregas.

## Laboratorio: trabajo realizado

| Etapa | Entrega y evidencia | Estado |
|---|---|---|
| 1 | [Señales sintéticas, ruido, importación y exportación WAV](docs/signal_laboratory.md) | Disponible |
| 2 | [Transformadas, ventanas y auditoría numérica](docs/signal_laboratory.md#matemática-reproducible) | Disponible |
| 3 y 3.1 | [Autocorrelación, AMDF, cepstrum e YIN](docs/pitch.md); [seguimiento de F0](docs/pitch_tracking.md) | Disponible y evaluada |
| 4 y 4.1 | [Producción fuente-filtro](docs/formants.md) y [robustez LPC](docs/formants41.md) | Disponible |
| 4.2 | [LPC multiorden y Fusion](docs/multiorder.md) | Disponible y evaluada |
| 4.3 y 4.4 | [Núcleos y referencias visuales](docs/vowel_mae_431.md); [localización adaptativa](docs/adaptive_vowels_44.md) | Evaluadas; sin reemplazo general |
| 4.5 | [Seguimiento temporal F1–F3, DP y Kalman](docs/formant_tracking_45.md) | Vista experimental y referencia congelada |
| 4.6 y 4.7 | [Desarrollo con voz real](docs/formant_validation_462.md) y [720 señales controladas](docs/formant_controlled_47.md) | Evaluadas; conservar 4.5 |
| 4.8 | [Variantes de Consensus](docs/formant_consensus_48.md) | D congelada como comparación, no reemplaza a 4.5 |
| 4.9 y 4.10 | [Bancos LPC-A a D](docs/formant_robust_49.md) y [LPC-E a H](docs/formant_estimators_410.md) | Evaluados; conservar Burg |
| 4.10.1 y 4.10.2 | [Aciertos por etapa](docs/formant_transitions_4101.md) y [pasadas del suavizador](docs/formant_kalman_4102.md) | Diagnósticos de F3 |
| 4.10.3 | [Pasado, centro y futuro del ancho de F3](docs/formant_temporal_4103.md) | Experimento de desarrollo; no cambia el producto |

## Cierre de la fase 4

- [x] 4.10.2: reproducir la salida original y separar medición, pasada directa,
  inversa y protección.
- [x] 4.10.3: las ocho combinaciones reprodujeron los 1.391 grupos de 4.10.2.
  El futuro no alteró la pasada directa. Con poco ruido dominó el pasado
  en explosiones tempranas y el centro al agregar las seis tramas y ambos
  inicios. No cambiar los parámetros de forma global.
- [x] [4.11: Kalman adaptativo](docs/formant_innovation_411.md). R, Q y QR
  evaluados frente al fijo. Q mejoró la transición de /i/ con ruido bajo,
  pero perdió aciertos a ruido completo con entrada débil. Ninguna variante
  supera el criterio previo. Mantener el filtro fijo y pasar a 4.12.
- [ ] 4.12: evaluar en las cinco vocales, limpio y ruido; separar desarrollo
  sintético y voz real autorizada con cobertura y calidad de anotación
  documentadas. Comparar acierto conjunto, MAE por formante, detección y
  saltos por vocal. Fijar criterios globales y por vocal antes de medir.
- [ ] Publicar la decisión, límites, controles de regresión, vista comparativa
  y guía de reproducción. Si falta evidencia o ninguna alternativa cumple
  los criterios, conservar la referencia y documentar la limitación. Cerrar
  la fase sin exigir que una variante gane. No abrir más subfases por defecto.

## Continuidad propuesta

| Fase | Alcance | Evidencia para cerrar |
|---|---|---|
| 5. Análisis y síntesis avanzada | Aprovechar la síntesis LPC existente. Empezar con filtro inverso, residual y resíntesis; después excitación glotal, vocoder LPC, cepstral y de fase, PSOLA. | Comparar original, residual y reconstrucción en el mismo tiempo; medir error, estabilidad y continuidad, además de escuchar. |
| 6. Mejoramiento de voz | Sustracción espectral, Wiener, LMS, NLMS, RLS y Kalman. Separar métodos que necesitan referencia de ruido. | Medir ruido residual, distorsión de señal limpia y, por separado, reconocimiento con modelos fijos. |
| 7. Transformación | Modificar tono, duración y formantes de forma independiente. | Medir cambio objetivo y conservación de las dimensiones no modificadas. |
| 8. Reconocimiento continuo | HMM concatenados, Viterbi, modelos fonéticos, N-gramas y búsqueda en haz. | Corpus autorizado de secuencias con transcripción, particiones documentadas y WER/CER frente a un control. |
| 9. Hablantes | Identificación y verificación con VQ, GMM, GMM-UBM y supervectores. | Separar sesiones de inscripción y prueba; medir identificación, FAR, FRR y EER sin ajustar sobre prueba. |
| 10. Integración | Consolidar modos, documentación, persistencia y pruebas de extremo a extremo. | Reproducir los experimentos y comprobar compatibilidad de archivos y flujos existentes. |

## Línea paralela: palabras aisladas

Mantener DTW, HMM, índices, ANN y los experimentos CNN. Los índices filtran
candidatos; Kalman no es un clasificador de palabras. No inferir precisión
de reconocimiento a partir del error en Hz. La comparación externa de
Replication Padding con Zero Padding sigue pendiente de una cohorte autorizada
de 200 hablantes inéditos con identificadores verificables. No reutilizar
reservas consumidas. La web de captación queda aplazada.

## Reglas de trabajo

1. Implementar los métodos matemáticos desde cero. Separar DSP, interfaz,
   generación de referencias y evaluación.
2. Antes de medir, fijar hipótesis, controles, particiones, semillas,
   denominadores y criterios de aceptación. No entrenar ni ajustar con prueba.
3. Escribir artefactos en rutas nuevas. Verificar huellas y paridad de los
   controles. No publicar grabaciones, identificadores ni modelos privados.
4. Documentar cómo reproducir los resultados, incluidos los negativos.
   No confundir tramas solapadas con muestras independientes ni lecturas
   visuales de agentes con anotaciones fonéticas humanas.
5. Actualizar esta hoja al cerrar una etapa. Una incorporación a la interfaz o
   un cambio de predeterminado requiere decisión explícita y pruebas propias.
