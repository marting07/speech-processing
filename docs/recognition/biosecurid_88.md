# 8.8 | BiosecurID: revisión antes de adquirir voz

**Decisión: no descargar.** No se confirmó una oferta gratuita de voz
para una persona sin afiliación institucional ni una licencia que permita
este experimento. El diseño de adquisición es prometedor, pero no acredita
todos los campos del [protocolo de 8.8](natural_digits_protocol_88.md).
Esto no demuestra que el recurso sea de pago ni que se deniegue toda
solicitud individual.

## Acceso y licencia

- Fierrez et al., [BiosecurID: a multimodal biometric database](https://doi.org/10.1007/s10044-009-0151-4),
  [sección 5, páginas 7 y 9 del manuscrito](https://arxiv.org/pdf/2111.03472#page=7):
  el consentimiento descrito contempla transferencias a otras instituciones
  para investigación, de duración limitada y con registro de licencias.
  Describe las condiciones de recogida; no es una licencia de audio para
  terceros ni exige explícitamente que el receptor sea una universidad.
- El [enlace histórico de distribución](http://atvs.ii.uam.es/databases.jsp)
  indicado en la [conclusión](https://arxiv.org/pdf/2111.03472#page=17) devolvió
  HTTP 404. La consulta directa al [catálogo general de BiDA](https://bidalab.eps.uam.es/listdatabases)
  agotó el tiempo de espera. Las fichas públicas indexadas de
  [SGlobalLocalFeat](https://bidalab.eps.uam.es/listdatabases?id=BiosecurID-SGlobalLocalFeat)
  y [SONOF](https://bidalab.eps.uam.es/listdatabases?id=BiosecurID_SONOF_DB)
  describen firmas manuscritas. La [licencia de SGlobalLocalFeat](https://bidalab.eps.uam.es/static/licenses/BiosecurID-SGlobalLocalFeat_License.pdf)
  identifica explícitamente ese producto. No trasladar su precio, vigencia
  o permisos a la voz.
- La búsqueda en español e inglés por nombre, modalidad, licencia y acceso
  individual en UAM/ATVS/BiDA, publicaciones y catálogos de recursos no
  identificó términos vigentes para el audio. No confundir BiosecurID con
  BioSec, BioSecure ni BIOMEX. La disponibilidad del artículo tampoco
  autoriza el uso de las grabaciones.

## Compatibilidad con 8.8

| Criterio | Evidencia y decisión |
|---|---|
| Habla conectada | La [sección 5 y tabla 4](https://arxiv.org/pdf/2111.03472#page=9) describen cadenas fluidas de ocho dígitos, dichos de uno en uno. Compatibles por longitud solo con `free`, nunca con `wide` (1–6) ni `short` (2–4). No cortar las cadenas. |
| Población | [Tabla 2 y sección 3](https://arxiv.org/pdf/2111.03472#page=5): 400 participantes, cuatro sesiones, grupos desde 18 años y archivo demográfico por participante. Confirmar la cobertura adulta al grabar y la correspondencia con la entrega de voz, sin recopilar datos personales innecesarios. |
| Cantidad nominal | Por participante: 16 tomas del PIN propio del estudio y 12 de otros participantes. El diseño da 6.400 y 4.800 posiciones, respectivamente, no 11.200 grabaciones únicas verificadas. Las frases no entran. Confirmar español, secuencias ficticias y ausencia de credenciales reales. |
| Señal | El artículo describe PCM estéreo de 16 bits a 44 kHz. Verificar la frecuencia exacta en cabecera, fijar la conversión a mono y remuestrear con antialias a 8 kHz sin recortar, si se permite. Validar 560 a 127.999 muestras por toma. Los canales no son fuentes independientes. |
| Referencia | La revisión de la adquisición no demuestra entrega de transcripciones de lo realmente dicho. Exigir correspondencia verificable por toma. No reconstruir la verdad a partir del PIN asignado, de los nombres o del reconocedor. |
| Velocidad y pausas | No se acreditó la velocidad declarada ni la anotación de pausas internas por toma. «Fluida» no implica velocidad normal ni ausencia de pausas. No estimar la velocidad declarada por duración. Sin ella no se puede ejecutar 8.8 sin cambiar el protocolo. |

### Riesgos de separación

La [sección 6](https://arxiv.org/pdf/2111.03472#page=13) documenta que algunas
muestras genuinas incompletas se cubrieron con copias de la misma sesión.
No cuantifica cuántas afectan a voz. También indica que el verificador
pudo producir imitaciones faltantes o inválidas, incluidas locuciones de
PIN. El dueño de la secuencia no identifica a quien la pronunció.

Si se reabre esta vía, definir antes de obtener predicciones un panel
inicial de tomas genuinas con procedencia confirmada. Auditar duplicados
exactos y aproximados antes de congelar, sin filtrar por calidad o acierto.
Separar todas las sesiones del mismo hablante como un bloque. No usar
imitaciones sin identidad real de locutor y fuente. La [sección 7](https://arxiv.org/pdf/2111.03472#page=15)
indica 37 participantes compartidos con BioSec. No tratar ambas colecciones
como independientes. Comprobar también posibles cruces con CV7.

## Condiciones para reconsiderar

1. Documento vigente del custodio que cubra voz, coste total cero, investigador
   independiente sin afiliación, reconocimiento de dígitos, conversión local,
   conservación de derivados, plazo, eliminación y difusión de agregados.
2. Esquema de datos o documentación pública sin audios ni referencias de prueba
   que confirme los campos anteriores, incluidos velocidad declarada, pausas,
   transcripciones verificables y distinción de copias y sustituciones.
3. Solo entonces considerar una adquisición autorizada con partición por
   hablante, sesión y fuente, prueba sellada y desarrollo por separado.

No se solicitó acceso, firmó licencia, descargó corpus ni ejecutó reconocimiento.
C y los controles permanecen intactos. Si no se satisfacen las condiciones,
la [recogida voluntaria local](natural_digit_corpora_88.md#decisión-antes-de-medir)
permite diseñar cadenas ficticias y registrar la velocidad desde el inicio.
