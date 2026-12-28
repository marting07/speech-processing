# T.10 | Persistencia y cierre del Transformer aislado

[API](../../experiments/transformer_checkpoint.py) · [Ensayo](../../scripts/benchmark_transformer_t10.py) · [Pruebas](../../tests/test_transformer_checkpoint.py)

**Decisión:** mantener una API experimental optativa, sin modo nuevo ni
sustitución del reconocimiento de escritorio. Con nueva segmentación y ruido,
[T.9](transformer_t9.md) midió Top-1 medio de 51,35 % (MFCC) y 49,43 %
(log-Mel) en desarrollo. La ventaja cambia con el ruido; no hay una prueba
independiente que justifique promover un perfil. La persistencia no mejora
esas cifras. T.11 es opcional y no bloquea volver a preparar D2.5.

## Reproducción sin corpus

```sh
python3 -B -m unittest discover -s tests -p 'test_transformer_checkpoint.py' -v
python3 -B -m scripts.benchmark_transformer_t10
```

Cada ejecución genera cinco señales T.2 por grupo (semillas 7010 y 7011,
incluidos controles deterministas compartidos; consultas con silencio a los
extremos). Cuatro pasos Adam con índices de señal como clases artificiales
cambian los pesos antes de guardarlos. No son etiquetas de voz ni el
presupuesto de entrenamiento de T.6. Se usa un directorio temporal.

| Perfil | Semillas | Máx. diferencia absoluta logits / representaciones | Decisiones iguales | Rechazos incluidos |
|---|---|---|---:|---:|
| log_mel | 17, 29, 47 | 0 / 0 | 15/15 | 3 |
| mfcc | 17, 29, 47 | 0 / 0 | 15/15 | 3 |

Se comparan el encoder original con normalización T.6 y la recarga con
estadísticas persistidas, sobre matrices de longitud variable con máscara.
Por separado se compara la decisión desde muestras, incluido el rechazo
de silencio. La igualdad se exige en el mismo entorno, no entre plataformas.
Sin recuperar pesos históricos, abrir CV7, capturar audio o usar D2.5.

## Uso privado desde Python

El llamador proporciona el WordEncoder T.4 ya entrenado con la receta
[T.6](transformer_t6.md) y las matrices originales de las mismas tomas
aceptadas de entrenamiento, en el mismo orden, sin padding ni normalizar.
Nunca agregar consultas ni validación al cálculo de media y escala.

```python
from pathlib import Path
from experiments.transformer_checkpoint import Snapshot, save, load

snapshot = Snapshot.from_training("mfcc", encoder, train_mfcc)
path = Path("private_experiments/encoder-v1.t10")
pin = save(snapshot, path)
# En otra sesión, obtener el pin del registro privado de confianza.
restored = load(path, "mfcc", pin)
label, reason = restored.recognize(mono_float, 8000)
```

Usar un directorio privado existente e ignorado. No publicar modelos ni
huellas individuales. El perfil alternativo es `log_mel` con 24 canales
en vez de 13 MFCC. Audio flotante mono a 8 kHz, una palabra aislada;
energy-v1 devuelve una región o se conserva el motivo de rechazo con
etiqueta None. No se remuestrea ni se recalcula la normalización en uso.

## Contrato isolated-transformer-v1

Cabecera JSON ASCII canónica terminada en LF: versión, frontend, perfil,
orden de diez clases, arquitectura (16 canales, 4 cabezas, 32 ocultas,
2 bloques), normalización y formas. Le siguen media, escala y parámetros
en orden lexicográfico de claves, float64 little-endian en orden C.
Escala poblacional por canal, uno si es constante. No incluye Adam,
audio, predicciones ni identificadores. Solo inferencia, no reanudación.

Escritura privada 0600, sincronización y publicación por enlace duro sin
reemplazo en el mismo sistema de archivos. Si no admite enlaces, falla.
Lectura acotada por la plantilla local, sin pickle. Verificar SHA-256
externo, longitud, cabecera exacta, finitud y escalas positivas. El pin
detecta alteraciones, no autentica al autor si se obtiene del mismo origen
no confiable. El llamador debe garantizar procedencia de pesos y matrices.
Ante cambios de frontend o arquitectura crear otra versión.
