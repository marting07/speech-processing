# 8.8.1 | Anomalías de las cabeceras de BIOMEX-DB v1

[Inventario previo](biomex_881.md) · [Auditoría](../../scripts/audit_biomex_headers.py) ·
[Pruebas](../../tests/test_biomex_headers.py)

**Decisión: no seleccionar automáticamente ninguna versión.** La auditoría
explica el exceso de archivos; no identifica hablantes ni valida edades,
sesiones o transcripciones. No crea particiones ni modifica el evaluador.
C y el [protocolo previo](biomex_protocol_881.md) permanecen congelados.

## Resultado observado

Fuente: Moreno Rodríguez et al. (2021), [BIOMEX-DB v1](https://data.mendeley.com/datasets/s7chktmb6x/1),
DOI 10.17632/s7chktmb6x.1, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
ZIP local de 8.086.604.196 bytes. Dos ejecuciones independientes dieron
el mismo JSON byte por byte. Solo se publican conteos de estructura.

| Patrón | RAR | WAV por RAR | LAB por RAR | Pares convencionales por RAR |
|---|---:|---:|---:|---:|
| Un código, sin extras | 48 | 20 | 20 | 20 |
| Un código y sufijos | 1 | 39 | 32 | 20 |
| Dos códigos completos | 2 | 40 | 40 | 40 |

Los totales coinciden con el inventario inicial: 1.079 WAV y 1.072 LAB.
Hay 530 pares convencionales G04 y 530 G10, además de 11 pares con
sufijo y nueve archivos sin contraparte exacta. Son conteos de archivos,
no 1.071 ensayos independientes.

### Sufijos

Al comparar cada entrada con sufijo entre paréntesis con la de igual
nombre sin el sufijo, **solo en memoria y sin renombrar**:

| Grupo | WAV adicionales de igual tamaño y CRC | LAB adicionales con firma distinta | Sin contraparte exacta |
|---|---:|---:|---|
| G04 | 10 | 2 | 8 WAV |
| G10 | 9 | 10 | 1 LAB |

Hay 20 firmas WAV y 32 LAB distintas. Los WAV son compatibles con copias,
pero no se comprobó igualdad byte a byte. Los LAB podrían ser revisiones,
cambios de formato u otras anotaciones. No se puede decidir cuál es
correcto a partir de la cabecera. Consultar la versión y correspondencia
oficiales antes de elegir incluso los archivos sin sufijo.

### Dos códigos

Cada uno de los otros dos RAR contiene dos códigos en el campo anterior a
G04/G10. Cada código cubre los índices 1 a 10 de ambos grupos, con 20
pares completos. El inventario de 8.8.1 agrupa por grupo e índice sin
código; de ahí sus 20 repeticiones por RAR, 40 en total. Dentro de cada
RAR hay 40 firmas WAV distintas y 40 LAB distintas. No son simples
copias según esta comparación, pero las diferencias podrían estar solo
en las cabeceras WAV. Confirmar con los autores qué significan los códigos,
si corresponden a la misma persona y si alguna serie reemplaza a otra.

En el paquete completo no se observaron firmas compartidas entre
contenedores para la misma extensión. No demuestra independencia. Aun
para los 48 RAR sin anomalías, exigir confirmación de mayoría de edad
al grabar y trazabilidad de personas, sesiones y fuentes. Solicitar solo
los códigos elegibles, no datos demográficos completos. Si no se resuelve
un caso, dejarlo fuera y registrar el motivo antes de cualquier predicción.

## Reproducción

En el entorno del proyecto, con el ZIP privado fuera del repositorio:

```bash
umask 077
OUT=$(mktemp -d)
python3 -B -m unittest discover -s tests -p 'test_biomex*.py' -q
for i in 1 2; do
  python3 -B -m scripts.audit_biomex_headers --zip "$BIOMEX_ZIP" > "$OUT/$i.json" || exit 1
done
cmp "$OUT/1.json" "$OUT/2.json"
cat "$OUT/1.json"
```

El comando lee cada RAR desde el ZIP (CRC exterior) y verifica el CRC
de las cabeceras del formato RAR clásico de esta entrega. Salta el número
de bytes comprimidos declarado para cada miembro. No extrae WAV/LAB ni
abre sus contenidos; tampoco procesa señales de otras modalidades.
Compara tamaño descomprimido y CRC32 **declarados** por extensión, sin
recalcular el CRC del contenido ni la huella PCM. Un CRC no identifica
inequívocamente un archivo. Solo se admiten las convenciones de esta
entrega, no un RAR genérico.

El éxito de la auditoría indica que pudo describir la estructura, no que
un panel sea apto. El inventario original sigue señalando las discrepancias
y el evaluador sigue exigiendo un registro privado independiente.
