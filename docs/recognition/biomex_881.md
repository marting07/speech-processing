# 8.8.1 | BIOMEX-DB: dígitos pautados en español

[Protocolo previo](biomex_protocol_881.md) · [Controles](biomex_controls_881.sha256) ·
[Adaptador](../../experiments/biomex_881.py) · [CLI](../../scripts/benchmark_biomex.py) ·
[Pruebas](../../tests/test_biomex.py)

**Validación técnica, no estimación de precisión.** El objetivo es medir si
C mantiene una secuencia ante pausas largas, sin comunicarle la cantidad
de dígitos. El [artículo de adquisición](https://doi.org/10.1109/ACCESS.2021.3100035)
describe una presentación cada dos segundos. No equivale a hablar de
corrido ni a concatenar clips. No sustituye la cohorte, el protocolo ni
la reserva de [8.8](natural_digits_88.md).

## Fuente y elegibilidad

Juan Carlos Moreno Rodríguez, Juan Carlos Atenco Vazquez, Rigoberto
Fonseca-Delgado, Juan Manuel Ramirez-Cortes, Pilar Gomez-Gil y Rene
Arechiga-Martinez (2021). [BIOMEX-DB v1, Mendeley Data](https://data.mendeley.com/datasets/s7chktmb6x/1),
DOI 10.17632/s7chktmb6x.1, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Transformaciones locales: normalización del formato de etiquetas y
conversión de frecuencia, sin redistribución de datos.

La ficha describe 51 personas de 16 a 61 años y diez cadenas de cada
longitud por persona. **No asumir 51 adultos ni 1.020 tomas válidas**.
Mantener el paquete multimodal fuera del repositorio. No importar EEG ni
vídeo. El evaluador no descarga ni descomprime archivos.

### Inventario del paquete

Con el ZIP oficial completo y `bsdtar` con soporte RAR:

```bash
python3 -B -m scripts.inventory_biomex --zip "$BIOMEX_ZIP"
```

El [inventario](../../scripts/inventory_biomex.py) lee un contenedor por
vez en memoria. Comprueba el CRC exterior al leer cada RAR y lista sus
cabeceras sin extraer los ficheros internos. No verifica el CRC interno,
el contenido acústico ni la correspondencia con personas. No abre hojas de
cálculo. Reporta:

- `containers` y `complete_containers`: el segundo exige exactamente 20
  WAV y 20 LAB emparejados en Voice, con los índices 1 a 10 de cada grupo.
- `G04` y `G10`: pares con nombre convencional incluso en contenedores con
  incidencias; no son conteos de muestras elegibles. `repeated_slots` cuenta
  índices repetidos. `other_pairs` registra pares con otro patrón de nombre.
- `unpaired`: archivos sin contraparte del mismo nombre base. La comparación
  ignora mayúsculas pero no elimina sufijos de copia. `spreadsheet_headers`
  cuenta nombres XLS, XLSX y ODS, no registros de edades verificados.

Si no hay 51 contenedores completos, el comando sale con error tras
informar la cobertura. No escoger entre copias ni ignorar discrepancias
en función de las predicciones. Este paso no genera un registro de personas.

La [tesis del INAOE, sección 4.2](https://inaoe.repositorioinstitucional.mx/jspui/bitstream/1009/1604/1/AtencoVJC.pdf#page=62)
describe audio de 16 bits, tiempos HTK de 100 ns y un registro de edades en
Excel. No garantiza que ese registro se distribuya. Si falta, solicitar a
los autores únicamente la lista seudónima de adultos elegibles en la fecha
de captura y aclaraciones de procedencia, no documentos de identidad.

### Antes de medir

1. El custodio comprueba autorización, edad adulta en la fecha de grabación,
   correspondencia entre personas, sesiones y series, duplicados y posibles
   solapamientos con los estudios anteriores. No deducirlos del nombre del
   RAR, del canal, de la voz ni de una etiqueta de sesión repetida.
   Excluir a quien no tenga verificación. Documentar las exclusiones en privado.
2. Antes de obtener hipótesis, fijar y documentar una partición por personas
   completas. Un mismo participante aporta G04 y G10 a una única partición;
   nunca usar una longitud para desarrollo y la otra para prueba. Conservar
   el inventario de exclusión de prueba sin sus audios ni etiquetas.
3. Para desarrollo, verificar que cada serie tiene su WAV entero y que el LAB
   representa lo pronunciado, no solo el estímulo. Exigir diez pares distintos
   por grupo y persona. Si el formato original difiere del siguiente contrato,
   documentar la conversión sin adivinar unidades ni eliminar eventos dudosos.
   No marcar `verified` solo porque el número de etiquetas es correcto.

## Registro privado

Usar una carpeta privada nueva, por ejemplo bajo `private_experiments/`.
Guardar junto al borrador los pares de desarrollo `stem.wav`, `stem.lab`
con seudónimos. Ejemplo **incompleto** con una sola fila de desarrollo;
la fila reservada ilustra el esquema y requiere una huella real del custodio:

```json
{
  "doi": "10.17632/s7chktmb6x.1",
  "authorized": true, "adults_verified": true,
  "independent_of_cv7": true, "independent_of_natural": true,
  "units": "tokens",
  "rows": [
    {"split": "dev", "speaker": "p1", "session": "p1-s1", "source": "r01",
     "stem": "pair01", "group": "G04", "series": 1, "verified": true,
     "pcm_sha256": null, "lab_sha256": null},
    {"split": "test", "speaker": "p2", "session": "p2-s1", "source": "r21",
     "pcm_sha256": "<64 hexadecimales en minúsculas>"}
  ]
}
```

- Identificadores globales de persona, sesión y grabación de origen. Usar
  hasta 128 caracteres ASCII alfanuméricos, punto, guion o subrayado;
  empezar con alfanumérico. Comparación sin distinguir mayúsculas. No
  reutilizar una sesión entre personas ni una fuente entre archivos.
  `series` identifica la repetición de 1 a 10, sin duplicados por persona
  y grupo. No asignarla por orden alfabético de los archivos.
- WAV PCM16 mono a 16 kHz, de 70 ms a 30 s. Huella sobre los bytes PCM
  sin cabecera. LAB UTF-8 (BOM opcional), huella sobre bytes completos.
  Para el formato descrito por los autores usar `htk` tras verificarlo.
  `tokens`: una etiqueta por línea. O bien `inicio fin etiqueta` con
  `seconds`, `samples` (16 kHz) o `htk` (100 ns), intervalos positivos,
  ordenados, sin solapamiento y dentro del audio. Una unidad por panel.
  Etiquetas: cero a nueve en español o un dígito ASCII; `sil` no cuenta.
  Preservar ceros y repeticiones. Otros símbolos invalidan la corrida.
- Se comprueban claves y huellas declaradas, incluidas las de las 480
  tomas de entrenamiento y 300 de validación de 8.3. Distintos identificadores
  o hashes no garantizan independencia entre corpus ni detectan toda
  recodificación. Los indicadores de autorización e independencia son
  declaraciones del custodio, no verificaciones automáticas de identidad.

## Reproducción

Usar los [insumos de 8.3](connected_digits_83.md#reproducción) y FFmpeg.
Solo las pruebas unitarias son independientes de estos insumos.

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -B -m unittest discover -s tests -p 'test_biomex.py' -q
bx() { python3 -B -m scripts.benchmark_biomex --models "$MODELS" --selection "$SELECTION" "$@"; }
bx --archive "$ARCHIVE" --check-bank
```

Definir `PRIVATE` como la carpeta del panel. Revisar el borrador, fijar
su SHA-256 por separado en `DRAFT_SHA256` y luego hacer lo mismo para
el registro preparado en `LEDGER_SHA256`. No calcular una huella nueva
automáticamente al ejecutar. `--prepare` crea un archivo exclusivo, solo
para el propietario. Ni esta opción ni `--preflight` reconstruyen modelos.

```bash
shasum -a 256 "$PRIVATE/draft.json"
bx --prepare --ledger "$PRIVATE/draft.json" --sha256 "$DRAFT_SHA256"
LEDGER="$PRIVATE/biomex-pinned.json"
shasum -a 256 "$LEDGER"
bx --preflight --ledger "$LEDGER" --sha256 "$LEDGER_SHA256"
for run in a b; do
  bx --ledger "$LEDGER" --sha256 "$LEDGER_SHA256" --archive "$ARCHIVE" \
    --output "$PRIVATE/run-$run" || exit 1
done
cmp "$PRIVATE/run-a/biomex_paced_881.csv" "$PRIVATE/run-b/biomex_paced_881.csv"
```

## Cálculo y lectura

1. Para n de −80 a 80 multiplicar la sinc ideal de corte 3.800 Hz,
   `sin(π c n)/(π n)` con `c = 7600/16000` y valor central c, por
   `0.42 + 0.5 cos(π n/80) + 0.08 cos(2π n/80)`. Normalizar la suma a
   uno, reflejar los extremos y conservar las muestras pares desde cero.
2. MFCC v2 de 8.3: preénfasis 0,97; Hamming de 30 ms cada 10 ms; 15
   coeficientes. Una sola rejilla y una búsqueda completa por decodificador.
   La extensión a 30 s es exclusiva del adaptador. En señales sintéticas
   de 8 s hay 798 tramas y paridad exacta de observaciones y salidas
   frente a 8.8. A 20 s hay 1.998 tramas y cuatro caminos completos.
3. Reconstruir solo con entrenamiento CV7 y exigir la huella de 8.8
   antes y después. HMM discreto y continuo, cada uno con control libre
   y C libre. Nunca enviar marcas, cadencia, grupo o texto al reconocedor.
4. Ocho filas: dos grupos por dos familias por dos búsquedas. Alinear por
   toma antes de sumar. WER = (sustituciones + omisiones + inserciones) /
   dígitos de referencia; CER usa las palabras concatenadas sin espacios.
   Ambas son razones. Contar exactas, longitud, cobertura, silencio y falta
   de camino; los dos últimos implican omisiones completas. Como en 8.8,
   `recovered` y `regressed` comparan **la fila contra C**: en la fila
   control, `regressed` son victorias de C y `recovered` pérdidas de C.
   No interpretar la diferencia G04/G10 como efecto causal de la longitud.
