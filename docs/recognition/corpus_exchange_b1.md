# 8.C8-v1 B1 | Conformidad sintética local

[Contrato único fijado en A](https://github.com/marting07/speech-processing/blob/725cfe74ae4a7095011916dbc2db8f887150abd3/docs/recognition/corpus_exchange_v1.md)
· [Generador](../../experiments/corpus_fixture.py)
· [Adaptador](../../experiments/corpus_exchange.py)
· [Puntuación](../../experiments/corpus_scoring.py)
· [CLI](../../scripts/corpus_exchange_b1.py)
· [Pruebas](../../tests/test_corpus_exchange_b1.py)

B1 es la parte de Speech Processing. No es la validación conjunta de B.
No integrar antes de A. No importar código de HTK-Digits, crear otro
generador ni usar datos de participantes. El lector de conformidad rechaza
protocolos reales. No hay entrenamiento, micrófono, consulta a SQLite,
acceso a reservas, exportación de Studio ni cambios en los reconocedores.

## Reproducir

Usar la raíz del repositorio y Python 3.13 del entorno del proyecto.
La CLI necesita el objeto Git de A aunque la rama se base en main sin A.
Si falta, obtener la referencia revisada del PR #50 en el clon local
sin fusionarla. Si el documento está también en el árbol de trabajo,
su huella debe coincidir. Si cambia, detener la coordinación y conciliar
versiones. La suite unitaria es autónoma y no necesita red ni historia Git.

```bash
git show 725cfe74ae4a7095011916dbc2db8f887150abd3:docs/recognition/corpus_exchange_v1.md | shasum -a 256
python3 -B -m unittest discover -s tests -p 'test_corpus_exchange_b1.py' -v
python3 -B -m scripts.corpus_exchange_b1 verify private_experiments/interop/8c8-v1-b-synthetic
```

**Solo el productor**, para reconstruir en otra raíz privada inexistente:

```bash
python3 -B -m scripts.corpus_exchange_b1 generate private_experiments/interop/8c8-v1-b-recheck
```

No apuntar a una carpeta sincronizada. La generación reserva una raíz
nueva y no reemplaza archivos. Ante un error no utilizar el directorio
parcial. El consumidor abre solo para lectura la misma raíz: en
`package/` están el descriptor, tres JSONL y `audio/`; en `fixture/`,
el perfil y las hipótesis fijas. No añadir resultados a estas carpetas.
La CLI contrasta las huellas fijadas y devuelve solo agregados y huellas
de conformidad. No versionar los paquetes ni los WAV.

## Huellas SHA-256 exclusivamente sintéticas

| Objeto | SHA-256 |
|---|---|
| Contrato A | `c373263e5570e4caae99bd61955b7c73c76b8b919f9bf9974cec3951845d92a5` |
| `package/package.json` | `fabbde5d1926e7abcdf1f2150ba5b10637da8c35874eb26ae94506d5c1af42b9` |
| `package/manifest.jsonl` | `f9f5d8ad7cfb6313e1c511a0c25a62ddc253f30622c9e7a0e5922b557719940f` |
| `package/references.jsonl` | `42f6acb32a627fc7492261acd88735828c53cb4a308f70f92073ebfd06531d6c` |
| `package/exclusions.jsonl` vacío | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `fixture/profile.json` | `21eafc324c0079e78c1b854797bc55f9a7d4687d8a1055aa060b33f37481317b` |
| `fixture/hypotheses.jsonl` | `62da94227ba2c9a4404dc4a7732d2cdeeb995e93a2fc48ca17f21fef20a4269f` |

El descriptor usa una fecha de diseño fija, no la hora de ejecución.
Señales PCM16 mono a 16 kHz generadas con aritmética entera: portadoras
triangulares con rampas, pausas explícitas, ceros digitales y ruido
pseudoaleatorio determinista. No son pronunciaciones inteligibles.
Las referencias son etiquetas de diseño, no inferencias ni anotación humana.

## Resultados para cotejar

- Un paquete `synthetic/dev`, sin sello ni autorización ficticia. 14 archivos,
  8 WAV, 328000 muestras (20,5 s), cero exclusiones. Dos aislados,
  cuatro conectados, un silencio de 10 s y ruido de 5 s.
- Seis hipótesis de habla prefijadas: S=1, D=3, I=2, N=12, WER micro 0,5,
  una exacta de seis, una sin ruta. Para `12` frente a `21`: `ICD`.
  Dos falsos dígitos en 15 s sin voz: 12/min en silencio, 0/min en ruido,
  8/min combinados. Latencias y RTF no medidos, no cero.
- `load_package` valida el lote completo, sin entregar texto al motor.
  `check_isolation` contrasta las procedencias de todos los roles antes
  de decodificar. `Batch.decode` crea un consumidor nuevo por toma y
  entrega únicamente PCM de solo lectura. En la comprobación de puntuación
  se usan hipótesis ya fijadas, nunca se ejecutan modelos. No exigir
  predicciones coincidentes entre motores.
- Las pruebas crean copias temporales con corrupción, muestras sobrantes,
  JSON ambiguo, enlaces, rutas no válidas, permisos simulados, filas
  ausentes, condiciones incoherentes y PCM repetido con ID distinto
  en otro rol sintético. Se recalculan huellas en los casos semánticos
  para comprobar el rechazo más allá del primer resumen. El original
  válido se verifica de nuevo después de cada prueba.
- Alcance local deliberadamente limitado al WAV canónico del productor,
  sin chunks adicionales. No se valida elegibilidad de personas, ni
  acceso a entrenamiento o prueba reales. B2 debe leer independientemente
  el mismo paquete; B3 debe cotejar bytes, referencias, roles, métricas y
  rechazos. El hito C requiere otra autorización.
