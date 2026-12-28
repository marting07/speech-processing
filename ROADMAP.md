# Hoja de ruta de Speech Processing

**Consolidación I–IV, síntesis hasta 5.7 y fases 6 y 7 integradas.
8.1 a 8.7, evaluador 8.8 e inventario de corpus integrados.
8.8.1 y auditoría de cabeceras integradas; 8.8.2 en validación local.
Sin medición de voz natural ni pautada.
Escucha humana pendiente.**

Una aplicación de escritorio con laboratorio integrado. La investigación
no sustituye automáticamente las rutas de reconocimiento o síntesis.
[Inicio rápido](README.md) · [Guía de escritorio](docs/desktop.md) ·
[Laboratorio](docs/signal_laboratory.md) · [Reconocimiento](docs/recognition/README.md)

Una etapa **evaluada** tiene resultados reproducibles, no necesariamente una
mejora ni una función en la interfaz. **Congelada** significa que los
experimentos la usan como referencia y no sobrescriben su implementación,
parámetros ni resultados. Las fases futuras son propuestas, no entregas.

## Seguridad del repositorio

- [x] Protección remota de main, versiones y respaldos; análisis de secretos,
  avisos privados y Dependabot activados. CodeQL configurado en GitHub.
- [ ] Integrar la [guía de seguridad](docs/repository_security.md), responsables
  y revisiones periódicas de Actions mediante PR.
- [ ] Validar firma local antes de exigirla y comprobar restauración desde
  una segunda ubicación privada autorizada. Sin reescribir históricos.


## Plan de consolidación

### I. Unificar los historiales y comprobar compatibilidad

- [x] Respaldar los dos puntos de partida con etiquetas anotadas en GitHub:
  `backup/stage-I-main-2d0b312` para `main` y `backup/stage-I-lab-6962dc4`
  para `codex/signal-laboratory`. La segunda etiqueta conserva también el
  entorno de código anterior a la integración para reproducir los experimentos.
- [x] Integrar en `codex/unified-speech-platform` desde el extremo remoto de
  `main`. El commit `b7c6551` conserva ambos padres. Mantener los controles
  de entrada, diccionario, extracción y modelos de `main`, junto con las
  cinco vistas de carga diferida del laboratorio. No mover módulos en esta etapa.
- [x] Verificar que los archivos de `signal_lab/`, los scripts del laboratorio
  y los resultados congelados coinciden con el respaldo. No regenerar datos,
  reentrenar modelos ni volver a evaluar reservas.
- [x] Comprobar ambas suites en árboles limpios: 195 pruebas de reconocimiento
  y 745 del laboratorio, con 145 en común. La unión conserva los 795 casos
  y añade [una prueba de los diez modos](tests/test_unified_modes.py).
- [x] Incorporar el [PR #7](https://github.com/marting07/speech-processing/pull/7)
  a `main` tras la aprobación y la [verificación en Linux](https://github.com/marting07/speech-processing/actions/runs/50580982163).
  El merge `987b237` conserva ambos historiales y su árbol coincide exactamente
  con el commit aprobado `ea47b8a`. Pasaron las 796 pruebas locales.

Para repetir la verificación en cada referencia, usar un árbol limpio sin
datos privados y el mismo entorno de Python 3.13 con las dependencias del proyecto:

```bash
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg python3 -B -m unittest discover -s tests -q
```

Esta comprobación valida compatibilidad de software, no calidad perceptual,
precisión de reconocimiento ni dispositivos físicos.

### II. Arquitectura modular

- [x] Cerrar 5.4 con [5.4.5](docs/vocoder_latent_545.md), integrada mediante
  el [PR #9](https://github.com/marting07/speech-processing/pull/9) en
  `aca5828`. Conservar LPC1 en la interfaz. No se planifica 5.4.6.
- [x] Separar aplicación, DSP, datos, reconocimiento, síntesis y seguimiento
  en [speech_processing/](speech_processing/); mantener la investigación
  fuera del arranque de la aplicación. [Mapa y contratos](docs/architecture.md).
- [x] Preservar entradas antiguas, formatos guardados y rutas congeladas.
  Comparar 24 salidas y estados con la base; comprobar lectura y escritura
  cruzadas con diccionario sintético, ANN, dos HMM y cinco tipos de índice.
- [x] Verificar 804 pruebas en la base, 812 en la rama modular, la auditoría
  matemática y la cadena de controles del laboratorio hasta 5.4.5.
- [x] Integrar el [PR #10](https://github.com/marting07/speech-processing/pull/10)
  en `main` tras confirmar CI. El merge `9c1eb21` conserva el árbol de `409abd8`.

### III. Interfaz de escritorio

- [x] Unificar la navegación de los diez modos y conservar el menú y la
  carga diferida del laboratorio. Comprobar ventanas compactas y amplias.
- [x] Compartir grabación, WAV, ejemplo, reproducción y segmentación entre
  los cinco modos principales. Integrar las vistas de análisis en un panel.
  [Recorrido sin micrófono](README.md#basic-workflow).
- [x] Añadir [seis pruebas de escritorio](tests/test_desktop_workspace.py):
  captura simulada, navegación, importación segura, análisis, persistencia
  temporal y comparación. 818 pruebas locales; 24 salidas idénticas y
  cuatro cruces de escritura/lectura compatibles con la etapa II.
- [x] Integrar el [PR #11](https://github.com/marting07/speech-processing/pull/11)
  tras confirmar CI. El merge `cfd7db5` conserva el árbol de `60de9d8`.
  La captura simulada no valida micrófono ni reproducción físicos.

### IV. Consolidación funcional

- [x] **IV.1. Auditar duplicaciones.** [Inventario, mediciones y decisiones](docs/algorithm_audit_iv1.md).
  121 archivos y 772 funciones revisados por estructura; contraste sintético
  de operaciones comunes. 822 pruebas locales (cuatro nuevas) y controles
  congelados hasta 5.4.5 verificados en una copia sin datos privados.
  Se conservan los perfiles de extracción, remuestreo, tramas y síntesis LPC.
- [x] **Integración de IV.1.** [PR #12](https://github.com/marting07/speech-processing/pull/12)
  en `main` tras revisión y CI. El merge `955e22f` conserva el árbol de `7742433`.
- [x] **IV.2. Sesión de audio compartida.** [Guía](docs/desktop.md#shared-audio-session)
  y [contrato](docs/architecture.md#iv2--sesión-de-audio). Mantener la
  fuente mono nativa, la señal a 8 kHz y los segmentos en muestras.
  Copia explícita a cuatro vistas sin cambiar el laboratorio congelado.
  [Ocho pruebas nuevas](tests/test_audio_session.py), 830 locales en total;
  24 resultados idénticos y cuatro cruces de persistencia frente a `955e22f`.
- [x] **Integración de IV.2.** [PR #13](https://github.com/marting07/speech-processing/pull/13)
  en `main` tras revisión y CI. El merge `049443b` conserva el árbol de `44e2f7f`.
- [x] **IV.3. Organizar por dominios.** [Guía](docs/desktop.md#navigation-by-domain).
  Análisis, reconocimiento, seguimiento, síntesis e investigación en la
  barra lateral y el selector compacto, sin reordenar el menú `Mode`.
  [Cuatro pruebas nuevas](tests/test_domain_navigation.py): acceso a los
  diez modos, teclado y ratón, sesión y copias, carga fallida y cierre
  de la captura simulada. 834 pruebas locales, 24 resultados DSP idénticos
  y cuatro cruces de persistencia compatibles frente a `049443b`. Sin
  incorporar algoritmos de IV.4.
- [x] **Integración de IV.3.** [PR #14](https://github.com/marting07/speech-processing/pull/14)
  en `main` tras revisión y [CI](https://github.com/marting07/speech-processing/actions/runs/50594836003).
  El merge `ce09450` conserva el árbol aprobado de `2cadce9`.
- [x] **IV.4. Exponer métodos estables.** [Voice analysis](docs/desktop.md#voice-analysis)
  usa un [adaptador](speech_processing/voice.py) sobre la copia de sesión:
  F0 3.1, formantes 4.5 y vocoder LPC1 5.4. Sin cambios a los perfiles
  predeterminados, síntesis anterior, modelos ni experimentos.
  [Seis pruebas](tests/test_voice_preview.py) incluyen paridad con las tres
  referencias en diez señales sintéticas y reproducción simulada. Pasaron
  840 pruebas locales; frente a `ce09450` coinciden 24 resultados DSP y
  cuatro cruces de persistencia. No se evaluó calidad perceptual.
- [x] **Integración de IV.4.** [PR #15](https://github.com/marting07/speech-processing/pull/15)
  tras revisión y [CI](https://github.com/marting07/speech-processing/actions/runs/50597000562).
  El merge `a65c132` conserva el árbol de `80651a4`.
- [x] **IV.5. Verificar compatibilidad.** [Evidencia y reproducción](docs/compatibility_iv5.md).
  Notas de alcance en las cinco vistas de laboratorio. 843 pruebas locales,
  24 salidas idénticas y cuatro cruces de formatos por referencia frente a
  `aca5828` y `a65c132`. Se incluyen cinco perfiles, HMM en línea y LPC1.
  [Dispositivos físicos](docs/compatibility_iv5.md#dispositivos-físicos)
  pendientes de prueba manual; no forman parte del resultado automático.
- [x] **Integración de IV.5.** [PR #16](https://github.com/marting07/speech-processing/pull/16)
  tras revisión y [CI](https://github.com/marting07/speech-processing/actions/runs/50599137066).
  El merge `93dfe0c` conserva el árbol de `f8fcb69`.

### Orden después de la etapa IV

Completar la escucha humana de síntesis y transformación en paralelo.
Continuar con la evaluación del reconocimiento continuo sin reabrir 7.1.x.
Para nuevas etapas, limitar a tres las iteraciones posteriores a la
implementación y dejar las preguntas no críticas en pendientes.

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
- [x] [4.12: cierre de formantes](docs/formant_closure_412.md). Comparadas
  16 combinaciones en 720 señales sintéticas y 100 grabaciones autorizadas.
  Conservar Burg + 4.5 + Kalman fijo. Ninguna alternativa cumple los
  criterios. Cobertura real insuficiente de F2 y F3 en /i/, /o/ y /u/.
- [x] Vista comparativa en `Mode > Formant validation 4.12`, controles de
  regresión y guía de reproducción. Cerrar sin cambiar los predeterminados.

## Fase 5: análisis y síntesis

- [x] [5.1: filtro inverso y residual continuo](docs/lpc_synthesis_52.md).
- [x] [5.2: reconstrucción y control de cuantización](docs/lpc_synthesis_52.md).
  Las 720 señales sintéticas y 100 grabaciones de desarrollo cumplen los
  criterios numéricos. Vista y reproducción independiente en
  `Mode > LPC Analysis and Synthesis`. Sin evaluación perceptual.
- [x] [5.3: excitación glotal](docs/glottal_53.md). Impulsos, Rosenberg y
  mezcla frente al residual en 820 señales con filtros idénticos.
  Rosenberg sigue mejor la F0 impuesta entre las sustituciones, pero aumenta
  el nivel. Vista en `Mode > Glottal Excitation`. Sin evaluación perceptual.
- [x] [5.4: vocoder LPC](docs/vocoder_54.md). F0 estimada, decisión
  sonoro/sordo, síntesis desde parámetros y control adaptativo de nivel.
  En 820 señales sin transmitir el residual, el error mediano de nivel
  bajó en los cuatro paneles. Vista en `Mode > LPC Vocoder`.
- [x] [5.4.1: picos y transiciones](docs/vocoder_audit_541.md). Ocho clips
  fuera de escala; quitar la interpolación introduce dos casos reales.
  De 241 activaciones anticipadas, 237 desaparecen al retirar la vocal
  sintética. Mantener 5.4 congelada.
- [x] [5.4.2: protección de picos](docs/vocoder_protection_542.md). Ambas
  variantes eliminaron los excesos sin perder aciertos de F0. La global
  conservó los cambios relativos de nivel; la local atenuó menos. No se
  modificó el vocoder 5.4 ni la reproducción.
- [x] [5.4.3: sonoridad en el ataque](docs/vocoder_onset_543.md).
  C eliminó 241 anticipaciones sin retrasar las vocales sintéticas, pero
  perdió aciertos netos de F0 en la salida e introdujo dos excesos nuevos.
  Ninguna variante sustituye a 5.4.
- [x] [5.4.4: diagnóstico de la salida de C](docs/vocoder_paths_544.md).
  Con la fase de 5.4 y el balance y divisor de C, se recuperaron 23/23
  pérdidas sintéticas y 13/14 reales, pero surgió otro exceso sintético.
  Sin cambio del vocoder ni de C.
- [x] [5.4.5: fase latente](docs/vocoder_latent_545.md). LPH1 reproduce
  exactamente 011 en 720 señales sintéticas y 100 grabaciones de desarrollo,
  sin bytes adicionales. La atenuación global corrige 7 y 2 excesos sin
  cambiar aciertos de F0. Frente a 5.4: un acierto sintético más y empate
  en desarrollo. Sin cambio de formato ni de comportamiento de la aplicación.
- [x] [5.5: síntesis cepstral](docs/cepstral_55.md). Dos ejecuciones idénticas
  sobre 720 señales sintéticas. Cepstrum completo con fase y LPC 5.2 cumplen
  los límites en todas las señales. CEP1, sin la fase original, conserva F0
  a ±5 % en 14.903/15.120 ventanas; 317 señales superan la escala antes de
  atenuar. Comparación experimental en **Synthesis → Cepstral synthesis...**.
  852 pruebas locales y paridad con `aca5828` y `93dfe0c`. Sin escucha ni
  datos reales. No sustituye los métodos anteriores.
- [x] **Integración de 5.5.** [PR #17](https://github.com/marting07/speech-processing/pull/17)
  tras revisión, repetición del CSV y [CI](https://github.com/marting07/speech-processing/actions/runs/50600238640).
  El merge `ceed39c` conserva el árbol de `4e55b79`.
- [x] [5.6: reconstrucción de fase con Griffin-Lim](docs/griffin_lim_56.md).
  En las 720 señales disminuyó el error espectral de GL0 a GL32, no el
  RMS temporal mediano. En GL32, 14.813/15.120 aciertos de F0 y 22/720
  picos superiores a uno. Dos CSV idénticos y referencias de 5.5 congeladas.
  861 pruebas locales y paridad con `aca5828` y `ceed39c`. Sin voz real ni
  escucha. CEP1 y la fase original no intervienen en la estimación.
- [x] **Integración de 5.6.** [PR #18](https://github.com/marting07/speech-processing/pull/18)
  tras revisión, reproducción exacta del CSV, nueve pruebas específicas y
  [CI](https://github.com/marting07/speech-processing/actions/runs/50601207545).
  El merge `cf80720` conserva el árbol de `9b8ca83`.
- [x] [5.7: TD-PSOLA](docs/psola_57.md). Siete rutas sobre 720 señales;
  dos CSV idénticos. Se cumplieron los 21 objetivos globales de F0.
  F3 sigue siendo sensible al ruido y hay detecciones tempranas al
  alargar. CEP1 y Griffin-Lim congelados. No se evaluó calidad perceptiva.
- [x] **Integración de 5.7.** [PR #19](https://github.com/marting07/speech-processing/pull/19)
  tras revisión, reproducción exacta del CSV, 11 pruebas específicas y
  [CI](https://github.com/marting07/speech-processing/actions/runs/50602423188).
  El merge `0d8ed76` conserva el árbol de `b84dbe9`.
- [x] Preparar la [escucha ciega local](docs/listening_phase5.md). 30
  estímulos generados sin altavoces, captura ni valoraciones simuladas
  en los resultados del estudio.
- [ ] **Escucha de cierre de fase 5.** Comparación ciega y con ganancia
  común frente al original y al residual completo. Registrar por separado
  naturalidad, transitorios y continuidad, sin ajustar sobre la escucha.

### Fase 6 | Mejoramiento de voz

- [x] [6.1: sustracción espectral](docs/enhancement_61.md). Dos reglas,
  paso directo, 240 controles limpios y 1.440 mezclas sintéticas.
  12/12 objetivos globales y dos CSV idénticos. Magnitud redujo más ruido
  con mayor error vocal y seis regresiones. Sin resultados de reconocimiento.
  883 pruebas locales y paridad con `aca5828` y `0d8ed76`.
- [x] **Integración de 6.1.** [PR #20](https://github.com/marting07/speech-processing/pull/20)
  tras revisión, reproducción exacta del CSV, 11 pruebas específicas y
  [CI](https://github.com/marting07/speech-processing/actions/runs/50656187559).
  El merge `d72e522` conserva el árbol de `d61ac4d`.
- [x] [6.2: Wiener espectral](docs/wiener_62.md). Sin acceso a voz limpia
  al filtrar. Mejora de SNR en 1.440/1.440 mezclas frente a paso directo
  y potencia, y en 1.024/1.440 frente a magnitud. Mayor error vocal mediano
  que potencia. Reproducción de 6.1 y dos ejecuciones idénticas de 6.2.
  893 pruebas locales. Sin inferencias perceptivas ni de reconocimiento.
- [x] **Integración de 6.2.** [PR #21](https://github.com/marting07/speech-processing/pull/21)
  tras revisión, reproducción exacta de ambos CSV, diez pruebas específicas y
  [CI](https://github.com/marting07/speech-processing/actions/runs/50663363161).
  El merge `b2da20c` conserva el árbol de `6bb174f`.
- [x] [6.3: LMS](docs/lms_63.md). Panel de dos canales con 1.440 mezclas
  y dos referencias por mezcla. Se cumplieron 6/6 objetivos de adaptación,
  pero 5/6 de SNR: 226 regresiones con ruido coloreado a 20 dB. Sin
  ajustes posteriores. Dos CSV idénticos y 901 pruebas locales.
- [x] **Integración de 6.3.** [PR #22](https://github.com/marting07/speech-processing/pull/22)
  tras revisión, reproducción exacta del CSV, ocho pruebas específicas y
  [CI](https://github.com/marting07/speech-processing/actions/runs/50673658904).
  El merge `ceb2746` conserva el árbol de `dd6ed3e`.
- [x] [6.4: NLMS](docs/nlms_64.md). Reproducción de 6.3 y dos ejecuciones
  idénticas. Se cumplieron 5/6 objetivos de SNR y 6/6 de adaptación.
  A 20 dB recuperó 8 de 248 pérdidas de LMS e introdujo otras 35. No
  sustituye a LMS. 909 pruebas locales.
- [x] Integración de 6.4: [PR #23](https://github.com/marting07/speech-processing/pull/23),
  [CI](https://github.com/marting07/speech-processing/actions/runs/50681520514).
  El merge `566d554` conserva el árbol de `876ebe0`.
- [x] [6.5: RLS](docs/rls_65.md). Dos ejecuciones idénticas, controles
  LMS y NLMS reproducidos, 23.040 verificaciones por bloque y 917 pruebas
  locales. Cumplió 6/6 objetivos de SNR y 6/6 de adaptación. Mejoró
  1.368/1.440 mezclas sincronizadas, con 72 pérdidas a 20 dB.
- [x] Integración de 6.5: [PR #24](https://github.com/marting07/speech-processing/pull/24),
  [CI](https://github.com/marting07/speech-processing/actions/runs/50691803494).
  El merge `0176edd` conserva el árbol de `1abe5e9`.
- [x] [6.6: Kalman espectral](docs/kalman_66.md). Dos ejecuciones
  idénticas, controles reproducidos de 6.1 y 6.2, 927 pruebas locales.
  Mejoró la SNR en 1.440/1.440 mezclas sintéticas frente a no filtrar,
  pero solo en 12 frente a Wiener. No se cambia el reconocedor.
- [x] Integración de 6.6: [PR #25](https://github.com/marting07/speech-processing/pull/25),
  [CI](https://github.com/marting07/speech-processing/actions/runs/50698310959).
  El merge `f348f37` conserva el árbol de `aa635ee`.
- [x] [6.7: cierre de mejoramiento de voz](docs/recognition_67.md).
  DTW, HMM continuo y CNN temporal congelados; desarrollo CV7 en español,
  300 clips y 224 hablantes. Con ruido añadido, la CNN pasó de 64,44 %
  a 78,11 % con magnitud en un canal y de 59,11 % a 84,89 % con RLS
  en dos canales sincronizados. 938 pruebas locales. No se activa ningún
  filtro automáticamente ni se usan reservas de prueba.
- [x] Integración de 6.7: [PR #26](https://github.com/marting07/speech-processing/pull/26),
  [CI](https://github.com/marting07/speech-processing/actions/runs/50700299306).
  El merge `af2b002` conserva el árbol de `7cb7850`.
- [ ] **Pendiente de investigación, no bloqueante.** Separar recorte y
  características en el aumento de «tres» reconocido como «seis» con
  Kalman y HMM continuo, sin ajustar modelos sobre estos resultados.

## Fase 7: transformación de voz

- [x] [7.1: tono, duración y escala de formantes](docs/transformation_71.md).
  Dos ejecuciones idénticas, 720 señales sintéticas, 11 rutas y 949
  pruebas locales. Longitud exacta en 7.920 salidas, 33/33 objetivos de
  F0 y 12/12 de formantes en limpio. Se reprodujo PSOLA 5.7 sin cambios.
- [x] **Integración de 7.1.** [PR #27](https://github.com/marting07/speech-processing/pull/27)
  tras revisión y [CI](https://github.com/marting07/speech-processing/actions/runs/50704409563).
  El merge `1b83241` conserva el árbol de `8e76885`.
- [x] [7.1.1: F3 bajo ruido](docs/transformation_f3_711.md). Dos ejecuciones
  idénticas, 54 agregados de F3 reproducidos y 957 pruebas locales. A escala
  0,90, F3 bajó en 82/240 y 30/240 señales a 20 y 10 dB, pero solo 76 y 18
  quedaron a ±100 Hz. En /o/ y /u/ cambiar solo el plan de síntesis no
  recuperó ningún fallo por señal. PSOLA, 4.5 y 7.1 sin cambios.
- [x] **Integración de 7.1.1.** [PR #28](https://github.com/marting07/speech-processing/pull/28)
  tras revisión y [CI](https://github.com/marting07/speech-processing/actions/runs/50705683551).
  El merge `c8ddde6` conserva el árbol de `b5a7c95`.

### Decisión sobre 7.1.x

- [x] [7.1.2: margen de mejora de F3](docs/transformation_margins_712.md).
  Dos ejecuciones idénticas, 720 señales y 955 pruebas sobre la base 7.1.
  También pasaron 963 pruebas en una copia temporal con el código de 7.1.1.
  Ninguna variante superó el criterio de +5 puntos en ambos niveles de ruido
  ni mejoró /o/ o /u/. Conservar 4.5. No abrir 7.1.3.
- [x] **Integración de 7.1.2.** [PR #29](https://github.com/marting07/speech-processing/pull/29)
  tras conciliar el roadmap y repetir [CI](https://github.com/marting07/speech-processing/actions/runs/50707570917).
  El merge `6ce7496` conserva el árbol de `67d35b4`.

### Cierre de transformación

- [x] [7.2: evaluación emparejada](docs/transformation_closure_72.md).
  971 pruebas locales, dos ejecuciones idénticas y 2880 comparaciones.
  12/12 objetivos de F0 y 4/4 de envolvente limpia, sin cambios de longitud
  frente al control. No generalizar al ruido: con p=0,80, d=1,25 y f=0,90
  solo 119/240 mejoras de envolvente a 10 dB.
- [x] **Integración de 7.2.** [PR #30](https://github.com/marting07/speech-processing/pull/30)
  tras revisión y [CI](https://github.com/marting07/speech-processing/actions/runs/50708305958).
  El merge `2db0518` conserva el árbol de `87e2d3b`.
- [ ] [Escucha ciega](docs/transformation_closure_72.md#escucha-ciega-pendiente).
  40 estímulos preparados sin reproducción. No hay valoraciones humanas.

## Fase 8: reconocimiento continuo

El HMM de emisiones continuas actual reconoce una palabra aislada. En esta
fase se busca una secuencia de longitud desconocida, sin marcas de corte.
No cambiar los modos actuales ni sus archivos de modelos.

- [x] [8.1: HMM concatenados y Viterbi exacto](docs/recognition/connected_hmm_81.md).
  Salidas explícitas y silencio opcional, emisiones discretas y gaussianas.
  504/504 casos de paridad frente a enumeración exhaustiva, 338/338
  secuencias separables con palabras e intervalos exactos. Sin voz real,
  cambios de interfaz ni estimación de WER.
- [x] **Integración de 8.1.** [PR #31](https://github.com/marting07/speech-processing/pull/31)
  tras revisión y [CI](https://github.com/marting07/speech-processing/actions/runs/50724867837).
  El merge `af8c833` conserva el árbol de `02d4693`.
- [x] [8.2: evaluación de secuencias](docs/recognition/connected_metrics_82.md).
  961/961 alineamientos idénticos a enumeración exhaustiva. WER y CER
  cero en los controles separables. Con emisiones sintéticas solapadas
  predominan las omisiones. Se informan tiempos, silencios y el control
  de cortes conocidos por separado. 8.1 sin cambios.
- [x] **Integración de 8.2.** [PR #32](https://github.com/marting07/speech-processing/pull/32)
  tras revisión y [CI](https://github.com/marting07/speech-processing/actions/runs/50730947267).
  El merge `1baa97d` conserva el árbol de `bdd9c6c`.
- [x] [8.3: dígitos reales unidos](docs/recognition/connected_digits_83.md).
  Desarrollo CV7: 65 secuencias de una voz y, aparte, 150 pares repetidos
  entre voces. Predominan las inserciones: sin pausa añadida en una voz,
  94 en el gaussiano y 214 en el discreto sobre 141 palabras. Dos corridas
  idénticas. No es habla continua natural ni prueba con hablantes inéditos.
- [x] **Integración de 8.3.** [PR #33](https://github.com/marting07/speech-processing/pull/33)
  tras revisión y [CI](https://github.com/marting07/speech-processing/actions/runs/50733918998).
  El merge `d44f21a` conserva el árbol de `f20c9d3`.

### 8.4 a 8.7: desarrollo con CV7 actual

Mantener 8.1 a 8.3 como controles. No cambiar de corpus para intentar
corregir las inserciones. Conservar ambos HMM, las tres pausas y los dos
paneles separados. Usar los sintéticos para paridad, no para estimar
precisión acústica. Antes de cada comparación fijar variantes y criterios;
informar WER, CER, S/D/I, exactitud de secuencia y falsas alarmas.

- [x] [8.4. Localización de inserciones](docs/recognition/connected_insertions_84.md).
  Al reiniciar Viterbi en cada toma de una voz sin pausa añadida, 74/141
  tomas producen varias palabras en el gaussiano y 123/141 en el discreto.
  Las uniones no bastan para explicar el exceso. Paridad 16/16 con 8.3.
- [x] **Integración de 8.4.** [PR #34](https://github.com/marting07/speech-processing/pull/34)
  tras revisión y [CI](https://github.com/marting07/speech-processing/actions/runs/50736812543).
  El merge `1980991` conserva el árbol de `3986b52`.
- [x] [8.5. Penalización de inserciones y duración](docs/recognition/connected_duration_85.md).
  C combina ambos costes y obtiene el menor WER en las 12 comparaciones.
  Una voz sin pausa añadida: el gaussiano pasa de 95,74 % a 77,30 % de
  WER (16/65 secuencias exactas). En repeticiones sin pausa, el discreto
  añade una omisión. Paridad 16/16 con 8.3. Sin cambio de predeterminados.
- [x] **Integración de 8.5.** [PR #35](https://github.com/marting07/speech-processing/pull/35)
  tras revisión y [CI](https://github.com/marting07/speech-processing/actions/runs/50841027425).
  El merge `bbdeea5` conserva el árbol de `44fd230`.
- [x] [8.6. Silencio y fondo acústico](docs/recognition/connected_background_86.md).
  C gaussiana reduce las alarmas en bloques de fondo de 449 a 22 de 450,
  pero con 240 ms de ceros en una voz el WER sube de 73,76 a 104,26 %.
  Ninguna alternativa pasa todos los criterios. Conservar C digital.
  Paridad 32/32 con 8.5 y 16/16 con 8.3.
- [x] **Integración de 8.6.** [PR #36](https://github.com/marting07/speech-processing/pull/36)
  tras revisión y [CI](https://github.com/marting07/speech-processing/actions/runs/50842970338).
  El merge `6ffccd7` conserva el árbol de `fa3c4d5`.
- [x] [8.6.1. Silencio mixto](docs/recognition/connected_mixture_861.md).
  Mezcla fija 50/50. C gaussiana: 23/450 alarmas de fondo y 68,79 % de
  WER en una voz con 240 ms añadidos. Solo el control discreto supera
  todos los criterios; C excede el límite de silencio en bordes. Cerrar
  sin reajustes y conservar C digital como referencia para 8.7.
- [x] **Integración de 8.6.1.** [PR #37](https://github.com/marting07/speech-processing/pull/37)
  tras revisión y [CI](https://github.com/marting07/speech-processing/actions/runs/50845438686).
  El merge `8254d39` conserva el árbol de `26edc21`.
- [x] [8.7. Gramáticas de dígitos](docs/recognition/connected_grammar_87.md).
  C gaussiana, una voz sin pausa añadida: 77,30 % de WER libre y 64,54 %
  con 2–4 dígitos, ambas con 16/65 exactas. Conservar C digital libre.
  [Congelar](docs/recognition/connected_grammar_freeze_87.sha256) para
  formatos declarados: 1–6 en ambos HMM y 2–4 solo en el gaussiano.
  El corto discreto falla en 450/450 bloques de fondo. Pares excluye
  nueve referencias. Dos corridas idénticas, sin reservas de prueba.
- [x] **Integración de 8.7.** [PR #38](https://github.com/marting07/speech-processing/pull/38)
  tras revisión y [CI](https://github.com/marting07/speech-processing/actions/runs/50852275838).
  El merge `5f7af17` conserva el árbol de `d38f61e`.

### 8.8 a 8.10: secuencias naturales y ampliación

**Requisito de entrada:** obtener grabaciones autorizadas pronunciadas de
corrido, con transcripciones verificadas, hablante, sesión y procedencia.
Puede ser un corpus existente o una recogida voluntaria desde la aplicación
con consentimiento y almacenamiento privado. No requiere la web aplazada.
Separar globalmente entrenamiento, desarrollo y prueba por hablante y fuente;
comprobar duplicados, declarar vocabulario y reservar prueba inédita antes
de ajustar. No reutilizar las reservas consumidas de palabras aisladas.

- [x] [8.8. Evaluador de dígitos naturales](docs/recognition/natural_digits_88.md).
  Reconstrucción verificada de ambos bancos y C, WAV completo sin cortes,
  particiones privadas y métricas por velocidad, pausa y repetición.
  Solo validación técnica. Reservar la prueba para el cierre de la fase 8.
- [x] **Integración del evaluador.** [PR #39](https://github.com/marting07/speech-processing/pull/39)
  tras revisión y [CI](https://github.com/marting07/speech-processing/actions/runs/50854532319).
  El merge `b853cde` conserva el árbol de `0011bcc`.
- [x] [8.8. Investigación de corpus](docs/recognition/natural_digit_corpora_88.md).
  Revisión documental local. Confirmar acceso institucional y anotaciones
  de SALA México. Para cadenas cortas por micrófono, priorizar tomas
  voluntarias si no se consigue una fuente compatible. Sin adquisición.
- [x] **Integración del inventario.** [PR #40](https://github.com/marting07/speech-processing/pull/40)
  tras revisión y [CI](https://github.com/marting07/speech-processing/actions/runs/50858195175).
  El merge `8bb5184` conserva el árbol de `a8b40f1`.
- [x] [8.8. Revisión de BiosecurID](docs/recognition/biosecurid_88.md).
  Ocho dígitos de corrido, solo búsqueda libre. No descargar: no se
  acreditaron acceso gratuito individual, licencia de voz ni velocidad
  declarada por toma. Sin cambios al protocolo ni a C.
- [ ] **Integración de la revisión.** Revisar `codex/biosecurid-feasibility-8-8`,
  CI y aprobación antes de fusionar.
- [x] [8.8.1. BIOMEX-DB, dígitos pautados](docs/recognition/biomex_881.md).
  Panel separado, WAV/LAB, conversión 16 a 8 kHz y secuencias largas.
  Control y C congelados en ambos HMM. Validación técnica sintética.
- [x] **Integración 8.8.1.** [PR #41](https://github.com/marting07/speech-processing/pull/41)
  tras revisión y [CI](https://github.com/marting07/speech-processing/actions/runs/50875944819).
  El merge `b303928` conserva el árbol de `c318347`.
- [x] [Auditoría de cabeceras](docs/recognition/biomex_headers_881.md).
  Dos informes idénticos. Un RAR con sufijos y dos con códigos dobles.
  Sin selección de versiones ni lectura de muestras.
- [x] **Integración de auditoría.** [PR #42](https://github.com/marting07/speech-processing/pull/42)
  tras revisión y [CI](https://github.com/marting07/speech-processing/actions/runs/50884725185).
  El merge `ca80106` conserva el árbol de `cb1bea5`.
- [x] [8.8.2. Preparación de BIOMEX-DB](docs/recognition/biomex_preparation_882.md).
  Cabeceras: 510 pares G04 y 510 G10 de sesión 01. Bloquear los 60 pares
  de contenedores con versiones alternativas. Preparación WAV/LAB y
  normalización HTK probadas con señales sintéticas, sin retocar C.
- [ ] **Integración 8.8.2.** Revisar `codex/biomex-preparation-8-8-2`, CI y
  aprobación antes de fusionar.
- [ ] **Elegibilidad.** Confirmar mediante evidencia del custodio los códigos
  de adultos al grabar. Mantener aparte las series con LAB o sesiones
  alternativas hasta aclarar su procedencia.
- [ ] **8.8.1. Datos.** Verificar adultos, sesiones, etiquetas, independencia
  y partición por persona. Sellar prueba antes de decodificar desarrollo.
- [ ] **8.8.1. Medición.** Repetir en destinos nuevos, comparar los ocho
  agregados y documentar cobertura, WER, CER y exactas por serie.
- [ ] **8.8. Cohorte natural.** Confirmar autorización, procedencia y
  transcripciones; congelar particiones antes de medir. Separar del CV7
  de palabras aisladas y de todas las reservas anteriores.
- [ ] **8.8. Medición.** Ejecutar dos veces sobre desarrollo natural,
  contrastar agregados y documentar cobertura, fallos, WER, CER y exactas.
  No sustituir voz de corrido por montajes ni por señales sintéticas.
- [ ] **8.9. HMM fonéticos y diccionario de pronunciación.** Confirmar
  cobertura de fonemas y variantes; contrastar unidades fonéticas y palabras
  completas con el mismo vocabulario y partición. Informar desconocidas.
- [ ] **8.10. N-gramas y búsqueda en haz.** Aprender el modelo de lenguaje
  solo con texto autorizado de entrenamiento. Separar el efecto lingüístico
  del de la poda: comparar primero sin poda y medir WER, tiempo y memoria
  frente a Viterbi exacto. Reservar la evaluación final para modelos fijos.

## 8.C | Speech Corpus Studio

[Diseño, privacidad e intercambio con HTK-Digits](docs/recognition/corpus_studio.md).
Línea personal paralela a 8.8. No sustituye una cohorte independiente ni
habilita el uso de reservas. C sigue congelada. 8.C1 y 8.C2 integradas
en [PR #46](https://github.com/marting07/speech-processing/pull/46).
8.C3 y 8.C4 integradas en [PR #47](https://github.com/marting07/speech-processing/pull/47).
8.C5 y 8.C6 integradas en [PR #48](https://github.com/marting07/speech-processing/pull/48).
8.C7 integrada en [PR #49](https://github.com/marting07/speech-processing/pull/49).
Falta el piloto físico voluntario. No se sellaron datos reales.

- [x] **8.C1.** Registro local voluntario de adultos, retirada, asignaciones
  inmutables y sesiones planificadas sin nombres ni audio.
- [x] **8.C2.** Diseñador reproducible, piloto de 50 y plan de 500 en cinco
  sesiones. Verificar balance, repeticiones, integridad y reapertura.
- [x] **8.C3.** Grabación guiada con autorización específica, escucha,
  descarte y reanudación. Original WAV PCM16 mono a 16 kHz, sin recorte.
- [x] **8.C4.** Fondo separado de 3 s, histéresis y advertencias por nivel,
  saturación, contraste, bordes y actividad. Sin segmentar ni reconocer.
- [ ] **Piloto físico.** Comprobar permisos, nivel, escucha y reanudación
  con unas pocas tomas autorizadas antes de completar las 50 del piloto.
- [x] **8.C5.** Escucha, texto literal y dígitos normalizados, velocidad y
  pausa observadas, verificación, rechazo con motivo e historial de revisiones.
- [x] **8.C6.** Explorador por hablante, plan y sesión. Cobertura verificada
  por dígito, par, repetición y condición, sin confundir lector y reconocedor.
- [ ] **Revisión del piloto.** Auditar discrepancias, motivos de rechazo,
  advertencias y cobertura observada antes de ampliar a 500 consignas.
- [x] **8.C8-v1 A y B1 integrados.** [Contrato, PR #50](https://github.com/marting07/speech-processing/pull/50)
  y [productor sintético, PR #51](https://github.com/marting07/speech-processing/pull/51).
  Cotejo B3 local limitado a sintéticos, no a voz real.
- [x] [8.C7. Particiones reproducibles](docs/recognition/corpus_partitions.md).
  Separación cronológica personal y global por hablante. Vista previa,
  controles de origen, sellado privado explícito y verificación posterior.
- [ ] **8.C7. Datos.** Confirmar personas, permisos, cronología, duplicados
  y alcance definitivo antes de sellar. No convertir el piloto en prueba.
- [ ] [8.C8-v1. Interoperabilidad con HTK-Digits](#8c8-v1-interoperabilidad-con-htk-digits).
  Soporte del productor C en rama. Falta cotejo C con el consumidor antes de grabar.
- [ ] **8.C9.** Primer benchmark personal: referencia congelada, sesiones
  posteriores inéditas, S/D/I, WER, secuencias exactas e inserciones sin voz.
- [ ] **8.C10.** Adaptación MAP y MLLR desde cero. Comparar presupuestos
  de 5/10/20/50/100 tomas sin recalibrar con la prueba.

### 8.C8-v1. Interoperabilidad con HTK-Digits

**A y B1 en `main`; B cerrado localmente para synthetic-v1 train/dev.**
El [contrato canónico v1](docs/recognition/corpus_exchange_v1.md) define
los campos, la separación de roles y las métricas comunes. Los repositorios
seguirán siendo independientes, sin duplicar captura, dependencias ni
almacenamiento. Speech Processing será el único productor del corpus, las
anotaciones, las particiones selladas y la especificación canónica con
ejemplos sintéticos. HTK-Digits consumirá el corpus mediante su propio
adaptador y mantendrá el diagnóstico, el VAD y el Viterbi incremental.
En ese proyecto se compararán el original y 1B y se preparará 1C («cero»).

- [x] **A. Definir el contrato.** Tras integrar el [PR #49](https://github.com/marting07/speech-processing/pull/49),
  se documentó el esquema v1: manifiesto JSONL privado y
  versionado, identificadores estables, ruta relativa al WAV original mono
  PCM16 de 16 kHz, integridad, procedencia y roles sellados `train/dev/test`.
  Separar las referencias de la entrada del decodificador: no pasarle el
  texto, la longitud esperada de la secuencia ni los cortes de referencia.
  El piloto de desarrollo usa solo `dev`, sin sello ficticio de 8.C7.
  Revisión fijada en ambos proyectos: `725cfe7`.
- [x] **B. Validar ambos adaptadores.** Cotejo local comunicado por coordinación:
  24/24 controles de identidad y 7/7 físicos por lector; huellas y
  puntuación coincidentes. [Conjunto sintético](docs/recognition/corpus_exchange_b1.md): aislados y conectados,
  ceros iniciales, repeticiones, pausas, silencio y ruido. Para avanzar,
  ambos deberán leer los mismos audios, roles y referencias, rechazar datos
  corruptos y fugas entre particiones, y puntuar igual hipótesis prefijadas:
  sustituciones, omisiones e inserciones (S/D/I), WER, secuencias exactas
  y falsos dígitos por minuto sin voz. Definir cómo medir la latencia donde
  corresponda. No exigir predicciones idénticas de los dos motores.
- [x] **C0 y soporte productor en rama, no integrado.** [C-pilot5-v1](docs/recognition/corpus_pilot5.md):
  sesión 1, posiciones 1–5 de `design(50,42)`, sin sustituciones. Tope optativo,
  permiso revocable para ambos motores, exportación privada y comprobación
  de vigencia por uso. Solo dobles de prueba y PCM artificial.
- [ ] **C. Piloto de desarrollo.** Cotejar primero el consumidor con el mismo
  ensayo temporal, incluidas revocación y revisiones obsoletas. Requiere
  decisión explícita antes de capturar voz. Solo entonces realizar la primera
  exportación autorizada y ejecutar el piloto con desarrollo, sin consumir
  la prueba ni modificar los modelos congelados. El benchmark personal
  de 8.C9 queda fuera de esta etapa.

## Continuidad propuesta

| Fase | Alcance | Evidencia para cerrar |
|---|---|---|
| 5. Análisis y síntesis avanzada | Validación del vocoder, síntesis cepstral y de fase, PSOLA. | Comparar contra el residual completo de 5.2; medir error, estabilidad y continuidad, además de escuchar. |
| 6. Mejoramiento de voz | Sustracción espectral, Wiener, LMS, NLMS, RLS y Kalman. Separar métodos que necesitan referencia de ruido. | Medir ruido residual, distorsión de señal limpia y, por separado, reconocimiento con modelos fijos. |
| 7. Transformación | Modificar tono, duración y formantes de forma independiente. | Medir cambio objetivo y conservación de las dimensiones no modificadas. |
| 8. Reconocimiento continuo | [Desarrollo CV7](#84-a-87-desarrollo-con-cv7-actual): inserciones, duración, silencio y gramáticas. [Voz natural](#88-a-810-secuencias-naturales-y-ampliación): validación, fonemas, N-gramas y búsqueda en haz. | Secuencias autorizadas con transcripción, particiones documentadas y WER/CER frente a Viterbi exacto. |
| 9. Hablantes | Identificación y verificación con VQ, GMM, GMM-UBM y supervectores. | Separar sesiones de inscripción y prueba; medir identificación, FAR, FRR y EER sin ajustar sobre prueba. |
| 10. Verificación final | Revisar las fases 5 a 9 sobre la plataforma ya consolidada. | Reproducir los experimentos y comprobar compatibilidad de archivos y flujos existentes. |

## Línea paralela: palabras aisladas

Mantener DTW, HMM, índices, ANN y los experimentos CNN. Los índices filtran
candidatos; Kalman no es un clasificador de palabras. No inferir precisión
de reconocimiento a partir del error en Hz. La comparación externa de
Replication Padding con Zero Padding sigue pendiente de una cohorte autorizada
de 200 hablantes inéditos con identificadores verificables. No reutilizar
reservas consumidas. La web de captación queda aplazada.

### Transformer para palabras aisladas

Línea experimental separada de los reconocedores congelados. T.1 y T.2
integradas por PR #56, T.3 por PR #57 y T.4 por PR #58. T.5 integrada por PR #59.
T.6 integrada por PR #60, T.7 por #61 y T.7.1 por #62. No se sustituye la
CNN, no se modifica el escritorio ni se consumen reservas de prueba.

- [x] T.1 [Contrato matemático y protocolo previo](docs/recognition/transformer_t1_protocol.md):
  formas, máscaras, semillas, oráculo escalar y tolerancias sintéticas.
- [x] T.2 [Autoatención de una cabeza](docs/recognition/transformer_t2.md):
  Q/K/V, softmax estable, relleno y causalidad, log-Mel y MFCC artificiales.
- [x] T.3 [Varias cabezas y posiciones sinusoidales](docs/recognition/transformer_t3.md): orden, escalas
  y paridad con una cabeza antes de combinar.
- [x] T.4 [Encoder](docs/recognition/transformer_t4.md), residuales, normalización, red por trama, agrupación
  enmascarada, clasificador y retropropagación desde cero.
- [x] T.5 [Gradientes por bloque, Adam y sobreajuste](docs/recognition/transformer_t5.md)
  de un lote artificial. Seis ejecuciones sintéticas, sin estimar generalización.
- [x] T.6 [Entrenamiento de desarrollo CV7](docs/recognition/transformer_t6.md),
  log-Mel frente a MFCC con igual arquitectura interna y presupuesto. Separación
  por hablante, clip y PCM; sin clave adicional de sesión. Top-1 medio 80,00 % y 77,56 %.
- [x] T.7 [Comparación de ocho reconocedores](docs/recognition/transformer_t7.md) sobre las mismas entradas
  elegibles: Top-1, macro-F1, confusiones, parámetros, memoria y latencia.
- [x] T.7.1 [Auditoría acústica de DTW](docs/recognition/transformer_t71.md):
  Con T.7/13 y las mismas
  plantillas: 49 % con escalado global, 76 % sin normalizar, 83 % con CMN.
- [x] T.7.2 [Normalización de HMM](docs/recognition/transformer_t72.md):
  validada localmente, pendiente de integración. T.7/13 de train a CMN:
  continuo 78,33 % a 87,00 %; discreto medio 72,00 % a 70,11 %.
- [ ] T.8 Visualizar la atención sin interpretarla como explicación causal.
- [ ] T.9 Robustez a ruido y variación entre hablantes, sin reutilizar
  reservas ni ajustar con prueba. Declarar límites de generalización.
- [ ] T.10 Cierre de palabras aisladas: persistencia, paridad tras recarga,
  decisión explícita de integración opcional y documentación de resultados.
- [ ] T.11 Investigación opcional de Conformer, fuera del cierre T.10.

### Reanudación de D2.5 y HTK-Digits

En pausa hasta cerrar T.10. Conservar el punto de preparación local D2.5-A
(66e8ca6, rama codex/corpus-development-d25a); no es parte de este PR.
No usar las futuras tomas para entrenar ni elegir el Transformer. No hay
captura, análisis, transferencia o ejecución programada automáticamente.

1. Volver a comprobar la revisión de Studio y la de HTK-Digits con
   coordinación. Confirmar los perfiles congelados y el estado del cruce
   pendiente sin abrir el piloto ni cambiar los protocolos anteriores.
2. Revisar las 34 consignas de cada sesión en la vista previa D2.5.
   Renovar permiso de captura y calibrar al iniciar o reanudar. Un adulto,
   dos días distintos, ambiente tranquilo y fondo cotidiano sin terceros.
3. Solicitar autorización independiente de análisis. Preparar verificación
   humana de lo oído y regiones manuales con incertidumbre antes de
   contrastar perfiles. Studio conserva originales y referencias, HTK
   solo consume entradas autorizadas. No inferir independencia ni iniciar D3.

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

## Tarea final de interfaz

- [ ] Aplicar el tema de [martinruiz.me](https://martinruiz.me) **sin verde**
  a la aplicación y al laboratorio. Extraer la paleta vigente, centralizar
  colores y revisar menús, controles, foco, estados y gráficas de todos los
  modos. Comprobar contraste, etiquetas completas en vista compacta y
  distinción de curvas sin depender solo del color. No cambiar el DSP.
