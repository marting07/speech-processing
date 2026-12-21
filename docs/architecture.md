# Etapa II | Arquitectura y compatibilidad

La referencia es `aca5828` (5.4.5). Ejecutar desde la raíz, con el mismo
directorio de trabajo que antes. No se mueven diccionarios, modelos, índices,
audios ni resultados. No hay que volver a entrenar por el cambio de módulos.

## Dónde hacer cambios

Las rutas abreviadas de la derecha son relativas a [speech_processing](../speech_processing/),
excepto las dos de `experiments`. Los archivos de la izquierda siguen siendo
puntos de entrada compatibles; no mantener una segunda copia de los algoritmos.

| Nombre anterior | Implementación |
|---|---|
| `speech_recognition_app` | `app.window` (acciones y estado), `app.workspace` (navegación y área visible), `app.pages` (disposición), `app.widgets` (Qt) |
| `speech_dsp` | `dsp.defaults`, `dsp.preprocessing`, `dsp.segmentation`, `dsp.features`, `dsp.selection`, `tracking.kalman`, `synthesis.lpc`, `recognition.dtw` y `data.records` |
| `dictionary_store` | `data.dictionary` (archivo JSON), `data.records` (esquemas) y `recognition.templates` (búsqueda) |
| `audio_io`, `dataset_tools`, `mswc_metadata` | `data.audio`, `data.dataset`, `data.mswc` |
| `extraction_config` | `recognition.extraction` (contrato de extracción guardado) |
| `speech_hmm`, `speech_hmm_persist` | `recognition.hmm`, `recognition.persisted_hmm` |
| `speech_ann`, `speech_proximity` | `recognition.ann`, `recognition.proximity` |
| `recognition_benchmark`, `experiment_splits` | `experiments.recognition_benchmark`, `experiments.splits` |

Para módulos trasladados completos, la ruta antigua y la nueva resuelven
al mismo objeto de módulo. Esto conserva las referencias compartidas,
incluidas las sustituciones de dependencias en pruebas. Los dos módulos
divididos, `speech_dsp` y `dictionary_store`, reexportan símbolos explícitos.
Los nombres internos de módulo y las rutas de código fuente cambian. Para
sustituir una dependencia nueva, hacerlo donde se usa.

## Límites de responsabilidad

- En `app.workspace`, `MODES` fija los identificadores y títulos históricos
  del menú. La propiedad `route` identifica cada vista aunque las del
  laboratorio se creen en otro orden. Solo la página activa determina el
  espacio desplazable.
- En IV.3, `DOMAINS` agrupa esas rutas por función. La barra lateral y el
  selector compacto reutilizan las acciones de `Mode`; `DISPLAY_ORDER` define
  el recorrido con teclado. No hay vistas por dominio ni sesiones nuevas.
  La vista realmente abierta determina la selección, incluso después de
  cancelar o fallar una carga. [Pruebas](../tests/test_domain_navigation.py).
- La ventana mantiene una única señal para los cinco modos principales.
  Al abrir un WAV reutiliza el lector PCM y la conversión a 8 kHz del
  laboratorio. Solo sustituye la señal al completar la lectura y validación;
  no guarda automáticamente en el diccionario. La navegación no transfiere
  el estado de análisis entre laboratorios.
- El cálculo no importa PyQt, Matplotlib, el micrófono ni los experimentos.
  El adaptador de audio carga el controlador cuando se necesita. Las cinco
  vistas del laboratorio siguen cargándose al seleccionarlas.
- La interfaz controla el flujo de grabar, segmentar, seleccionar y comparar.
  `recognition.online.compare` elige DTW o HMM sobre registros compatibles.
  Los índices siguen filtrando candidatos antes de la distancia DTW.
- [8.1](recognition/connected_hmm_81.md) usa `recognition.connected_hmm.decode`
  sobre observaciones y modelos en memoria. El evaluador sintético vive
  en `scripts/`. No sustituye el cálculo Forward de palabras aisladas,
  no carga modelos y no requiere Qt ni dispositivos.
- [8.2](recognition/connected_metrics_82.md) compara segmentos en
  `recognition.sequence_metrics`. La referencia nunca interviene en la
  decodificación. Solo el control aislado usa intervalos conocidos.
- [8.3](recognition/connected_digits_83.md) construye secuencias en
  `experiments/connected_digits_83.py` a partir de grabaciones aisladas.
  El evaluador entrena en memoria, extrae MFCC de cada montaje completo
  y reutiliza 8.1 y 8.2. No escribe en el diccionario ni en modelos de la UI.
- [8.4](recognition/connected_insertions_84.md) diagnostica los caminos ya
  decodificados. [8.5](recognition/connected_duration_85.md) usa la red de
  8.1 en una búsqueda experimental que conserva el inicio de cada palabra.
  Estimar duraciones solo con entrenamiento. No usar los intervalos conocidos
  de 8.4 en esta búsqueda ni modificar el control de 8.1.
- [8.6](recognition/connected_background_86.md) reemplaza solo las emisiones
  de silencio en bancos experimentales. Mantener el cuantizador original:
  `Acoustics.symbols` consulta el vector del cero digital. Las máscaras de
  bordes y las referencias de validación son exclusivas de la evaluación.
- [8.6.1](recognition/connected_mixture_861.md) combina probabilidades o
  densidades en la columna de silencio de una matriz temporal. Los extremos
  se ejecutan con las rutas originales. La búsqueda experimental acepta
  puntuaciones precalculadas y comprueba paridad de caminos con 8.1 y C.
- [8.7](recognition/connected_grammar_87.md) añade un contador de dígitos
  al estado de búsqueda, no al modelo acústico. Los formatos comparten
  prefijos y difieren en las terminaciones válidas. El silencio digital
  no incrementa el contador. No derivar una regla de la toma evaluada.
- [8.8](recognition/natural_digits_88.md) recibe un WAV completo de
  desarrollo por toma. La transcripción no define segmentos ni determina
  la gramática. La reserva natural solo aporta metadatos de exclusión.
  No abrir sus archivos ni exportar predicciones individuales.
- [8.8.1](recognition/biomex_881.md) mantiene el habla pautada de BIOMEX
  fuera de 8.8. Solo el adaptador experimental convierte de 16 a 8 kHz y
  admite el eje temporal largo. El decodificador libre no recibe el grupo
  G04/G10 ni marcas LAB. La aplicación no importa el corpus.
- La selección de características manual mantiene MFCC v1 por defecto; al
  guardar se pide v2 explícitamente. Los modelos guardados conservan sus
  perfiles. No confundir la selección manual con una consulta a un modelo.
- Kalman comparte la actualización escalar, no la preparación de los datos.
  En vivo se mantiene la energía máxima acumulada, el preénfasis por trama,
  las últimas 800 observaciones y la estabilidad de hasta 120 innovaciones.
  El modo por lotes normaliza por el máximo de la señal completa. La
  estabilidad mostrada no es una probabilidad.
- El LPC de escritorio sigue separado del vocoder de laboratorio. No se ha
  activado LPH1. `signal_lab/`, `scripts/`, los módulos CNN originales y las
  tablas y huellas anteriores conservan sus nombres y contenidos.

Ejemplo sin interfaz ni acceso a archivos:

```python
import numpy as np
from speech_processing.dsp.features import compute_mfcc
from speech_processing.tracking.kalman import compute_energy_trajectory, kalman_filter_1d

x = np.sin(2 * np.pi * 220 * np.arange(8000) / 8000)
features = compute_mfcc(x, 8000, extraction_version=2)
times, energy = compute_energy_trajectory(x, 8000)
estimate = kalman_filter_1d(energy)
```

## IV.2 | Sesión de audio

[`data.session.AudioSession`](../speech_processing/data/session.py) conserva
la fuente mono decodificada, la frecuencia nativa, la señal de trabajo a
8 kHz, el tipo de conversión y la revisión. No abre archivos ni importa Qt
o el laboratorio. La ventana proporciona `analysis_audio` al importar WAV.
A 8 kHz se comparte el mismo búfer de solo lectura; a otra frecuencia se
convierte una vez antes de publicar la sesión. La asignación heredada a
`audio_data` transfiere el arreglo de trabajo y lo marca de solo lectura.

Los segmentos no se solapan y usan intervalos [a, b) en muestras a 8 kHz.
Para una copia nativa a frecuencia F se proyectan ambos extremos con
`ceil(i * F / 8000)` y se limita el final al tamaño de la fuente. Así
cada muestra pertenece a un solo intervalo adyacente, incluso a 44,1 kHz.
Las etiquetas en segundos son informativas; no se redondean los índices
a partir de ellas. Cambiar los límites conserva la revisión de la fuente.

El [selector de copias](desktop.md#shared-audio-session) no comparte memoria
mutable ni transporta matrices de características. `app.window.copy_to_lab`
reutiliza la ruta de importación de cada vista, incluida `SignalLab._replace`
para el análisis sin referencia. El vocoder recibe la rejilla de trabajo.
Las pruebas de [sesión](../tests/test_audio_session.py) complementan las de
[paridad](../tests/test_architecture_parity.py). No se modifican el importador
MSWC ni los perfiles identificados en [IV.1](algorithm_audit_iv1.md).

## IV.4 | Perfiles de voz

La [vista opcional](desktop.md#voice-analysis) se carga desde el modo de
reconocimiento, sin registrar otro modo ni agregar dependencias al núcleo.
El [adaptador](../speech_processing/voice.py) recibe una sesión y un índice
opcional. Toma una sola copia de trabajo, sin volver a convertir el WAV
nativo ni aplicar el preénfasis del reconocedor. El intervalo en muestras
es `[start, end)`; `region_end` conserva el final anterior al límite de 2 s.

| Referencia | Salida conservada |
|---|---|
| [3.1](../signal_lab/robust_pitch.py) | F0 Kalman, Q = 10⁸, R = 9, sin rescate espectral. |
| [4.5](../signal_lab/formant_tracking.py) | Burg, programación dinámica y Kalman fijo, columna por formante de `smoothed`. |
| [5.4](../signal_lab/vocoder.py) | Paquete LPC1, parámetros y decodificación sin residual. No se aplica ninguna variante 5.4.x. |

F0 y formantes usan 30/10 ms. El codificador conserva su propia F0 de
40/10 ms y su último bloque parcial. No se igualan los conteos ni se
rellenan huecos. El [diálogo](../speech_processing/app/voice_dialog.py)
desplaza los centros locales al tiempo de sesión y limita la ganancia
solo para escuchar. El adaptador no importa Qt ni dispositivos.

Las [pruebas de paridad](../tests/test_voice_preview.py) comparan directamente
las cinco vocales con dos ataques sintéticos por vocal, incluyendo los bytes
LPC1 y la salida sin ganancia. Para repetir solo esta comprobación y los
casos de interfaz, silencio, duración y conversión:

```sh
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg python3 -B -m unittest discover -s tests -p 'test_voice_preview.py'
```

## IV.5 | Compatibilidad

El [protocolo de cierre](compatibility_iv5.md) amplía la comprobación de
la etapa II a registros completos, HMM en línea y paquetes LPC1. El flujo
de CI repite los cruces con la referencia anterior a la modularización.
Las notas de `LAB_SCOPE` pertenecen a la aplicación, no al código congelado
del laboratorio. Se actualizan desde la ruta realmente activa, sin escribir
en el estado del reconocimiento.

## Repetir la validación

Usar Python 3.13 con las dependencias del proyecto. No se requieren corpus,
micrófono ni modelos privados. El instalador no es parte de estas pruebas.

```sh
export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -q
.venv/bin/python -B scripts/audit_signal_lab.py
.venv/bin/python -B -c 'from scripts.benchmark_vocoder_latent import verify; verify()'
.venv/bin/python -B -m experiments.recognition_benchmark --help
```

Para la prueba cruzada, exportar una referencia **de confianza**: se
ejecutará su código. El [verificador](../tests/test_architecture_parity.py)
genera sus propios archivos en un directorio temporal y no carga modelos
aportados por el usuario. No abrir archivos pickle no confiables.

```sh
base=$(mktemp -d)
git archive aca5828 | tar -x -C "$base"
PYTHONPATH=. .venv/bin/python -B tests/test_architecture_parity.py "$base"
```

En la Mac pasaron las 804 pruebas originales y las 8 nuevas. Coincidieron
exactamente 14 salidas de procesamiento y 10 campos del seguimiento en vivo
con bloques sintéticos. Las cuatro combinaciones de escritor y lector
(anterior/anterior, anterior/nuevo, nuevo/anterior y nuevo/nuevo) dieron
las mismas predicciones, puntuaciones y resultados de consulta para el
diccionario, DTW, ANN, dos HMM y cinco índices sintéticos. El verificador
compara resultados, no bytes de archivos comprimidos. Es una prueba de
compatibilidad, no una nueva estimación de precisión o de calidad de voz.
