# Etapa 4.3.1: referencia independiente en voz de desarrollo

Objetivo: medir discrepancia en Hz frente a lecturas externas a los estimadores,
no frente a la salida de otro ajuste LPC. No hay formantes de referencia en
MSWC. La voz humana no convierte una lectura visual automática en anotación
humana. Registrar quién realizó cada lectura y sus limitaciones por separado,
sin publicar identificadores.

## Muestra y cegamiento

Del [piloto 4.3](vowel_space.md), reutilizar la selección completa de 150
IDs de desarrollo antes de filtrar. Tomar los 30 casos de «uno», incluido el
que no generó ventana, y los primeros cinco por cada una de las otras cuatro
palabras. No sustituir descartes. El orden de presentación se determina por
SHA-256 de `plates-431:` seguido del índice original desde cero. Verificar la
huella del conjunto de códigos, palabras y muestras en las tres fases.
Es una muestra intencional, no una nueva reserva ni una estimación equilibrada
por vocal. Una palabra por vocal no separa contexto y vocal.

Usar directorios locales privados excluidos de Git. No distribuir audio ni
publicar láminas o fichas individuales. Las diez láminas del lote inicial ya
están preparadas en `trained_models/private_vowels_431/plates`. Para generar
otro paquete en una ruta **nueva**:

```sh
umask 077
P=trained_models/private_vowels_431
PY=.venv/bin/python
# Solo si no existe $P/plates:
mkdir -p "$P"
"$PY" -B scripts/vowel_plates.py "$P/plates"
```

El decodificador y el remuestreo son los de 4.3. Visualización: 8 kHz,
preénfasis 0,97, Hamming de 9 ms, paso de 2 ms, FFT propia de 256 puntos,
potencia relativa al máximo del clip y rango visible de 48 dB. El relleno
con ceros interpola la rejilla, no resuelve bandas cercanas. No hay candidatos
de formantes, límites automáticos ni valores objetivo en las láminas.

## Lectura y cierre

Entregar a cada lector solo la [guía](vowel_reading_guide.md), las láminas
y una plantilla `blank.csv` por separado. Como alternativa, el coordinador puede
abrir la herramienta local, una sesión por lector sin acceso al CSV del otro:

```sh
"$PY" -B scripts/mark_vowels.py "$P/plates" "$P/a.csv"
# En otra sesión independiente:
"$PY" -B scripts/mark_vowels.py "$P/plates" "$P/b.csv"
```

Cada clic marca el campo seleccionado y pasa al siguiente; para saltar una
banda, seleccionar directamente la siguiente. Corregir antes de avanzar.
Cada fila confirmada queda guardada. Si se interrumpe, completar las restantes
con la plantilla y las láminas sin duplicar la cabecera. No reutilizar un archivo
de otro lector. La separación de lectores depende del coordinador: el software
rechaza lecturas idénticas pero no puede certificar su independencia.

Una vez terminadas ambas lecturas, antes de ejecutar ningún estimador:

```sh
"$PY" -B scripts/vowel_agreement.py "$P/a.csv" "$P/b.csv" "$P/plates" "$P/lock.json"
set -C
"$PY" -B scripts/score_vowel_readings.py "$P/a.csv" "$P/b.csv" "$P/lock.json" > "$P/summary.csv"
```

El cierre crea un archivo nuevo con las huellas de ambas hojas, la cohorte y
la regla. El comparador verifica esa información antes de puntuar. Conservar
originales y cierre. No es una firma ni protege contra la sustitución del
conjunto completo. No corregir marcas a partir de errores de los modelos.

## Reglas fijadas antes de puntuar

- Dos núcleos marcados, intersección de al menos 50 ms y razón
  intersección/unión de al menos 0,50. Se evalúa la intersección, no el
  intervalo automático. Solo audio original. Historia y mediana como en 4.3.
- Por banda: ambas lecturas presentes, diferencia absoluta no mayor de
  100/150/200 Hz para F1/F2/F3. Referencia = media de las dos. No imputar.
  Son umbrales exploratorios de concordancia, no tolerancias clínicas ni
  prueba de que la banda esté bien identificada. Conservar desacuerdos para
  una revisión independiente sin predicciones.
- `both_marked` y medianas de diferencias absolutas de inicio/fin sobre
  las marcas dobles, antes del filtro. `nuclei` cuenta acuerdos temporales;
  `auto_found` y `center_inside` cuentan ventanas automáticas existentes y
  centros dentro del intervalo compartido entre esos acuerdos. Esto audita el
  localizador, no mide error de frecuencia de la cadena completa.
- `both_hz` y `reader_gap_hz`: pares de lecturas por banda sobre núcleos
  acordados y mediana de su diferencia absoluta **antes** del umbral en Hz.
  `references` cuenta acuerdos por banda, `triplets` acuerdos para las tres.
- `available` usa todos los resultados válidos de cada método. Comparación
  primaria: `common` exige detección de los tres; `fh` solo Fusion e Hybrid.
  Indicar siempre `measured/references`. Cada clip pesa una vez por banda.
  MAE = media de |estimación − referencia|, MedAE = mediana del mismo valor,
  sesgo = mediana de la diferencia con signo. `within_100` es un conteo,
  no una tasa. Sin observaciones, errores vacíos, no cero.

Los recuentos de núcleo se repiten por método y banda: no sumarlos.
La selección por acuerdo y cobertura puede favorecer ejemplos fáciles.
Discrepancia respecto de lectores no equivale a error físico verdadero.

Pruebas sin corpus: `.venv/bin/python -B -m unittest discover -s tests -p test_vowel_readings.py`.
