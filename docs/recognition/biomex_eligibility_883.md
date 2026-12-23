# 8.8.3 | Elegibilidad de BIOMEX-DB sin contactar a los autores

**Decisión: no preparar voz real con la evidencia disponible.** La figura
demográfica es compatible con 50 adultos entre 51 participantes, pero
no permite verificar por código quién tenía al menos 18 años al grabar.
Cero códigos acreditados no significa cero adultos. No se creó una lista
de exclusión por inferencia ni se cambió el [protocolo de 8.8.1](biomex_protocol_881.md).

## Evidencia contrastada

| Fuente | Qué aporta | Qué falta |
|---|---|---|
| Moreno Rodríguez et al. (2021), [BIOMEX-DB v1](https://data.mendeley.com/datasets/s7chktmb6x/1) | 51 personas, de 16 a 61 años. | Vinculación de elegibilidad con los códigos de grabación. |
| [Tesis de maestría, figura 4.1](https://inaoe.repositorioinstitucional.mx/jspui/bitstream/1009/1604/1/AtencoVJC.pdf#page=58) | Distribución de edad; la [sección 4.2.4](https://inaoe.repositorioinstitucional.mx/jspui/bitstream/1009/1604/1/AtencoVJC.pdf#page=62) menciona una hoja de registro individual. | El [depósito](https://inaoe.repositorioinstitucional.mx/jspui/handle/1009/1604) lista el PDF, no esa hoja. El PDF no tiene ficheros adjuntos. |
| [Tesis doctoral, sección 3.1.1](https://inaoe.repositorioinstitucional.mx/jspui/bitstream/1009/2519/1/ATENCOVJC_DE.pdf#page=40) | Confirma la población y los extremos de edad. | El [depósito](https://inaoe.repositorioinstitucional.mx/jspui/handle/1009/2519) tampoco lista un anexo de elegibilidad. |
| DataCite: [DOI general](https://api.datacite.org/dois/10.17632/s7chktmb6x) y [versión 1](https://api.datacite.org/dois/10.17632/s7chktmb6x.1) | En la consulta solo se enlazaban entre sí como obra y versión. | No se encontró suplemento de edades en las relaciones. |
| [Artículo del corpus](https://doi.org/10.1109/ACCESS.2021.3100035) y [estudio posterior](https://bc.itl.waw.pl/Content/2364/ISSN_1509-4553_4_2024_31.pdf#page=5) | La disponibilidad de vídeo no es uniforme. | Un subconjunto por modalidad no certifica mayoría de edad. |

La revisión en español e inglés incluyó el DOI, los títulos de las tesis,
la búsqueda de anexos, correcciones, metadatos de edad y subconjuntos
adultos con códigos verificables. No se encontró una correspondencia
pública utilizable. Es un resultado de búsqueda, no una prueba de que
el registro no exista. La licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
no constituye una verificación demográfica. La condición de adultos es
propia del experimento.

## Comprobaciones reproducibles

1. En la página 46 impresa de la tesis de maestría (58 del PDF), sumar
   las dos barras por fila de edad. La suma es 51: una observación a los
   16 años, ninguna a los 17 o 18 y 50 desde los 19. Como control, 35
   observaciones entre 20 y 30 inclusive y media ponderada 29,745 años.
   No hay códigos en el eje de edades.
2. Consultar los enlaces de DataCite y revisar `relatedIdentifiers` y
   `relatedItems`. Contrastar los adjuntos de ambos depósitos del INAOE.
3. Repetir el [inventario de cabeceras](biomex_881.md#inventario-del-paquete)
   y la [cobertura de sesión 01](biomex_preparation_882.md#cobertura-sin-extracción).
   En la copia examinada no hay hojas XLS, XLSX u ODS. Un recuento adicional
   por carpeta y extensión, solo con listados RAR, situó los 102 CSV bajo
   EEG, no en un índice independiente de participantes. Hay siete entradas
   sin extensión en Voice, de 59 bytes cada una y con el mismo CRC declarado.
   No se comprobó su contenido. No atribuirles una función por su tamaño.

Con 48 contenedores estructuralmente regulares y tres con incidencias,
si los 51 códigos corresponden uno a uno a la población del gráfico,
**47 o 48** de los regulares corresponderían a adultos. Este intervalo
no identifica un solo código elegible: la observación de 16 años podría
estar dentro o fuera de los 48. No escoger 47 al azar ni atribuir edad
por sexo, numeración, sufijos, disponibilidad de vídeo, aspecto o voz.
No consultar campos personales de otras modalidades ni deducir la edad
al grabar a partir de la edad actual.

## Cuándo reabrir sin contacto

- Admitir un suplemento oficial, un manifiesto autorizado ya disponible
  o una certificación de un subconjunto del custodio. Debe identificar
  inequívocamente la versión, códigos y sesiones cubiertas y confirmar
  el umbral de 18 años **en la fecha de cada captura**. No hacen falta
  nombres, fechas de nacimiento ni edades exactas.
- Documentar en privado la procedencia, huella y revisión. Cruzar por
  código y sesión antes de abrir voz. Mantener fuera los casos ausentes,
  contradictorios, no verificables o con versiones alternativas. Un
  manifiesto que solo certifique desarrollo no habilita la reserva.
- Solo después de verificar también permisos, fuentes, referencias y
  separación global por persona, aplicar [8.8.2](biomex_preparation_882.md).
  `adults_verified` es una declaración del custodio, no un detector.
  No fijarla a verdadero solo para superar la comprobación.

Mientras no exista esa evidencia, limitar BIOMEX a inventarios y pruebas
sintéticas. Para avanzar en paralelo, buscar otra cohorte autorizada de
[habla natural](natural_digits_88.md) con elegibilidad documentada, sin
mezclarla con BIOMEX ni reutilizar reservas. No se contactó a autores,
no se abrió contenido de las modalidades, no se entrenó ni evaluó C.
