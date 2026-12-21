# 8.C8-v1 C | Comprobación privada de cinco posiciones

[Contrato v1](corpus_exchange_v1.md) · [Studio](corpus_studio.md) ·
[Permisos](../../speech_processing/data/corpus_pilot.py) ·
[Exportador y lector](../../experiments/corpus_pilot5.py) ·
[CLI](../../scripts/corpus_pilot5.py) · [Ensayo](../../tests/test_corpus_pilot5.py)

**Alcance:** soporte del productor y ensayo con dobles temporales. No es
autorización para grabar, evidencia de reconocimiento ni una corrida real.
Antes de una captura: cotejo independiente con el consumidor, decisión del
operador y permisos del participante. No modificar B1, C acústica, original
ni 1B. No entrenar, usar reservas, iniciar 1C ni ejecutar 8.C9.

## Reproducir sin dispositivos

Desde la raíz, Python 3.13 del entorno del proyecto:

```bash
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg .venv/bin/python -B -m unittest discover -s tests -p 'test_corpus_pilot5.py' -v
```

El ensayo usa cinco señales artificiales de un segundo (80 000 muestras
en total), un fondo aparte y textos de prueba deliberadamente distintos
de las consignas. No son palabras audibles. El registro ficticio y los
WAV nacen en un directorio temporal y se eliminan al salir. No hay modo
de demostración ni excepción de consentimiento en el verificador real.

Para el cotejo local, el coordinador puede mantener el contexto de prueba
abierto mientras invoca cada lector como proceso separado. Esta variante
ejecuta únicamente el productor desde otro directorio, sin imprimir rutas,
identidades, textos ni huellas:

```bash
PYTHONPATH=tests .venv/bin/python -B - <<'PY'
import json, subprocess
from test_corpus_pilot5 import command, rehearsal
from speech_processing.data.corpus_pilot import revoke
with rehearsal() as (store, assignment, path, pin):
    argv = command(store, path, pin)
    def check():
        return subprocess.run(argv, cwd=path.parent, capture_output=True, timeout=15)
    result = check()
    assert result.returncode == 0
    assert json.loads(result.stdout) == dict(profile="C-pilot5-v1", package_sha256=pin, ok=True)
    # Aquí, antes de revocar, cotejar el lector externo solo sobre este doble.
    revoke(store, assignment)
    denied = check()
    assert denied.returncode != 0 and not denied.stdout
    print("5 artificiales: confirmación y revocación correctas")
PY
```

Para el consumidor: configurar como comando fijo los primeros seis
elementos de `argv` (intérprete, `-I`, `-B`, script, `--registry`, directorio).
Pasar por separado la raíz `path` y la huella `pin`. No importar un proyecto
desde el otro, ni pasar SQLite al lector. No guardar el paquete ni usarlo
como si representara consentimiento real. El ensayo no sustituye el cotejo
del consumidor con sus propios controles negativos.

## Operación futura en Studio

1. Con registro adulto activo, elegir **Corpus > Speech Corpus Studio**,
   plan guardado de 50, semilla 42, sesión 1. El botón **Pilot 5...** solo
   se habilita en ese diseño. **Guided recording** fuera de ese panel
   conserva el recorrido normal y no tiene el tope de cinco.
2. Solo después de autorizar la captura, usar **Guided recording (stop at 5)**.
   Confirmar voz y ambiente, calibrar 3 s, grabar, parar, escuchar y guardar
   cada toma. Se retoma el primer ordinal pendiente y se deshabilita la
   captura al quinto guardado. No sustituir una toma por otra posterior.
3. Cerrar el panel. En **Explore and review** escuchar cada original,
   registrar el literal oído, velocidad y pausa observadas y verificar.
   Si falta una posición o la última revisión es borrador o rechazo,
   detener la comprobación. La posición 6 nunca entra. La consigna no es
   la referencia: conservar incluso diferencias, repeticiones y ceros.
4. Volver a **Pilot 5... > Authorize both engines...** solo si hay permiso
   explícito para el uso local por Speech Processing y HTK-Digits. La
   confirmación no exporta. Se vincula en SQLite privado a una persona,
   asignación, perfil, alcance, revisiones, calibraciones y tomas concretas.
   La autorización anterior de captura no sirve para este uso.
5. **Export privately...** requiere otra confirmación. Escribe una carpeta
   nueva dentro del directorio privado de Studio (0700, archivos 0600).
   Conservar la ruta absoluta y el SHA-256 mostrado en un canal local de
   confianza. No sincronizar, pegar en chats, versionar ni publicar.
   No hay cifrado de aplicación. No usar carpetas parciales ni reutilizarlas.
6. **Revoke permission...** bloquea usos posteriores; no elimina archivos
   ni detiene procesos ya iniciados. Detenerlos y retirar copias locales
   según el consentimiento. Una retirada de Studio, un cambio de revisión
   (incluso con igual texto) o corrupción también impiden la comprobación.
   Para nuevas revisiones, revocar, revisar, renovar explícitamente y exportar
   de nuevo. Renovar nunca reactiva un paquete anterior.

## Verificador local de confianza

Configurar fuera del paquete un vector de argumentos con rutas absolutas
canónicas. `--registry` apunta al **directorio** que contiene la base privada,
no al archivo SQLite. Ejemplo de interfaz, no ejecutar sobre datos reales
durante el ensayo:

```text
<venv>/bin/python -I -B <repo>/scripts/corpus_pilot5.py --registry <directorio-Studio>
```

El consumidor añade, una sola vez y sin shell:

```text
--package <directorio-absoluto> --package-sha256 <64-hex-minúsculas>
```

La huella corresponde a los bytes exactos de `package.json`. Solo aceptar
salida 0 y un único JSON en stdout con las tres claves exactas, booleano
real y la misma huella. No usar recibos persistentes, opciones tomadas del
paquete, comandos alternativos ni omitir la comprobación ante error,
tiempo agotado o verificador ausente.

```json
{"profile":"C-pilot5-v1","package_sha256":"<misma huella>","ok":true}
```

- El exportador y el verificador abren Studio en modo de solo lectura.
  La autorización crea una clave privada por permiso para vincular el ID
  opaco de cada paquete a su fecha UTC y un valor aleatorio. No se exporta
  la clave. El ID no es un permiso ni reemplaza la huella externa.
- Solo `pilot/dev`, `es-digits-personal-v1`, sellos nulos, cinco originales
  íntegros PCM16 mono a 16 kHz y cero exclusiones en el conjunto definido.
  Los otros ordinales no son candidatos. No incluir ambiente ni derivados.
  Sin reinterpretar el piloto como una partición sellada de 8.C7.
- Vincular posiciones por identidad de toma en origen, no por orden de
  JSONL. Las dos tablas pueden permutarse independientemente con sus nuevas
  huellas y un pin nuevo de confianza. Comprobar rutas, tipos, archivos,
  revisiones y bytes originales. Un sexto elemento, sustitución, duplicado,
  falta o permiso inválido invalida el lote entero.
- Cada motor debe validar y retener en memoria la instantánea asociada al
  mismo pin, confirmar vigencia justo antes de cada uso y no reabrir rutas
  después. La confirmación no bloquea cambios futuros en el registro.
  Al decodificador solo llegarían PCM de solo lectura y configuración fija;
  mantener las referencias fuera hasta fijar las hipótesis. No hay aquí
  ejecución de modelos ni implementación del lector HTK.
