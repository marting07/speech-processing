# IV.5 | Cierre de compatibilidad

La consolidación mantiene diez modos. Las [notas de alcance](desktop.md#which-settings-affect-recognition)
distinguen el laboratorio ajustable, los resultados publicados y la síntesis
de la ruta de reconocimiento. [Voice analysis](desktop.md#voice-analysis)
es una comparación opcional sobre una copia: no sustituye el perfil guardado,
la síntesis LPC de escritorio ni los controles de un experimento.

## Evidencia local

Python 3.13.3, Qt sin pantalla, señales sintéticas y directorios temporales.
La base histórica es el cierre de 5.4.5, anterior a la modularización.

| Árbol | Suite propia | Comparación con IV.5 |
|---|---:|---|
| `aca5828`, anterior a II | 804 aprobadas | 24 salidas idénticas y 4 cruces compatibles |
| `a65c132`, IV.4 | 840 aprobadas | 24 salidas idénticas y 4 cruces compatibles |
| IV.5 | 843 aprobadas | Controles congelados hasta 5.4.5 verificados |

El [verificador](../tests/test_architecture_parity.py) ejecuta las dos versiones
en intérpretes separados con las mismas dependencias. Cada una escribe y
lee sus propios archivos y lee los de la otra. Se comprueban:

- Catorce resultados de señal y segmentación y diez campos de Kalman en
  vivo simulado. Igualdad elemento a elemento, no una tolerancia promedio.
- Cinco registros JSON completos e independientes: MFCC v1 sin marcador,
  MFCC v2 explícito, Bark, LPC y wavelet. Se comparan espectrograma, matriz,
  metadatos y reextracción con el perfil leído (preénfasis 0.95 para detectar
  el uso accidental de 0.97). Una prueba altera un bin y otra comprobación
  rechaza la mezcla de versiones de MFCC.
- Diccionario antiguo de matrices MFCC, DTW, HMM discreto y continuo en
  línea y persistidos, partición de evaluación y probabilidades de la ANN,
  y consultas de los cinco índices. Los modelos se crean con ocho matrices
  artificiales; se compara la salida serializada, no los bytes comprimidos.
- Paquete LPC1 idéntico byte a byte y todas las muestras decodificadas,
  incluida la cola de un bloque incompleto.

Son comprobaciones de regresión, no pruebas de generalización, escucha
o exactitud sobre voz real. No requieren reservas ni modelos del usuario.

## Reproducción

En un árbol limpio, con la [configuración del proyecto](../README.md#quick-start),
ejecutar desde la raíz. Usar exclusivamente referencias de confianza: el
verificador ejecuta su código y carga los modelos temporales recién creados.

```bash
set -eo pipefail
export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py="$PWD/.venv/bin/python"
"$py" -B -m unittest discover -s tests -q
"$py" -B -c 'from scripts.benchmark_vocoder_latent import verify; verify()'
"$py" -B -m scripts.audit_algorithm_overlap
"$py" -B scripts/audit_signal_lab.py
for ref in aca5828c90c0e6577b0ee0120f30d162613f626d a65c132b7aa42effb6e91d86a9e0d4ce81d82914; do
  base=$(mktemp -d)
  git archive "$ref" | tar -x -C "$base"
  (cd "$base" && "$py" -B -m unittest discover -s tests -q)
  PYTHONPATH=. "$py" -B tests/test_architecture_parity.py "$base"
done
```

El [flujo de PR](../.github/workflows/test.yml) ejecuta la suite nueva,
los controles congelados y el cruce con la primera referencia. No vuelve
a ejecutar las suites históricas ni necesita permisos de escritura.

## Dispositivos físicos

**Pendiente, no cubierto por CI.** Solo con autorización y audio propio.
Abrir la aplicación desde una carpeta temporal vacía, sin las variables
de Qt sin pantalla. No importar corpus, guardar segmentos o exportar audio.

1. **Salida:** usar **Example**, **Play** y luego **Voice analysis**.
   A volumen bajo, alternar original y vocoder. Verificar que **Stop**,
   cambiar de intervalo y cerrar el diálogo detienen la reproducción.
2. **Entrada:** con permiso para micrófono, pulsar **Record** y pronunciar
   una palabra. Verificar nueva revisión, onda, reproducción y **Segment**.
   Si se deniega el permiso, verificar que no se sustituye la sesión previa.
3. **Seguimiento:** en **Kalman Speech Following**, usar **Start Live**
   y observar energía y estabilidad. Comprobar que **Stop Live**, cambiar
   de modo o cerrar la aplicación libera el micrófono en cada intento.
4. **Registro:** anotar versión del sistema y commit, aprobado/fallido/no
   probado por paso y síntoma si falla. No incluir grabaciones, nombres de
   dispositivos ni identificadores. Confirmar que no se creó un diccionario.
