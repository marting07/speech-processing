# T.3 | Atención multicabeza y codificación posicional

[Protocolo fijado antes de medir](transformer_t3_protocol.md) ·
[Núcleo](../../experiments/transformer_multihead.py) ·
[Ensayo](../../scripts/benchmark_transformer_t3.py) ·
[Pruebas](../../tests/test_transformer_multihead.py)

## Cómo reproducir el cálculo

1. Preparar las cinco señales sintéticas y sus matrices de características
   como en [T.1](transformer_t1_protocol.md). Proyectar cada trama de 13
   MFCC o 24 bandas log-Mel a 16 dimensiones. Formar X de tamaño B×T×D.
   La máscara booleana B×T representa tramas válidas, no actividad vocal.
2. Calcular p = suma acumulada de la máscara menos 1 por secuencia.
   Para cada i desde cero, usar θ = p / 10000^(2i/D) y alternar
   sin(θ) y cos(θ). La primera fila válida es (0,1,0,1,...); para D=4
   la tercera es (sin(2), cos(2), sin(0,02), cos(0,02)). Si D es impar
   la última dimensión es un seno. El relleno aporta exactamente cero.
   P es fijo, no entrenable. Sumar X+P una sola vez antes del encoder.
   Los huecos en la máscara se compactan; no representan pausas reales.
3. Multiplicar por Wq, Wk y Wv. Partir las columnas de cada resultado en
   H grupos contiguos. Para D=16 y H=4 cada cabeza tiene d=4 y divide
   sus productos por 2, no por 4. Reutilizar [T.2](transformer_t2.md)
   con B×H secuencias independientes y una copia de la máscara por cabeza.
4. Cada cabeza h produce A_h = softmax(Q_h K_hᵀ / √d) sobre claves
   permitidas y Z_h = A_h V_h. Reunir las columnas en su orden original y
   calcular Y = [Z_0 | ... | Z_(H−1)] Wo. Devolver Y de forma B×T×D
   y las matrices A de forma B×H×T×T. Coste O(BTD² + BT²D) y memoria
   de pesos O(BHT²). No se promedian las cabezas.
5. Contrastar con el cálculo sin relleno que utiliza seno y coseno
   escalares, calcula cada cabeza por separado y combina con sumas precisas.
   Mantiene fija la proyección acústica de entrada, no verifica el DSP.

Ejemplo de llamada con X ya proyectada y matrices cuadradas D×D:

```python
from experiments.transformer_multihead import multi_head_attention, sinusoidal_positions

embedded = X + sinusoidal_positions(valid, X.shape[-1])
output, weights = multi_head_attention(embedded, Wq, Wk, Wv, Wo, valid, heads=4)
```

## Validación local

```bash
python3 -B -m scripts.benchmark_transformer_t3
python3 -B -m unittest discover -s tests -p 'test_transformer*.py' -v
```

El CLI imprime JSON, sin audio ni archivos de entrada. Cada lote incluye
1, 21, 39, 51 y 63 tramas válidas. En 72 lotes (360 evaluaciones contando
repeticiones), los errores absolutos máximos en float64 fueron:

| Medida | Observado | Límite |
|---|---:|---:|
| Suma de pesos por cabeza y consulta | 7,77e-16 | 1e-12 |
| Pesos frente al cálculo escalar | 8,88e-16 | 1e-10 |
| Salida tras Wo | 2,00e-15 | 1e-10 |

Una cabeza con Wo identidad reproduce T.2. Reordenar las cabezas y las
filas correspondientes de Wo conserva la salida. El prefijo causal no
utiliza tramas posteriores. Sin posiciones, la atención global es
equivariante a permutaciones; al invertir las tramas manteniendo las
posiciones fijas, el ejemplo no simétrico ya no recupera la salida original
tras deshacer la inversión. Esto demuestra sensibilidad al orden en ese
control, no reconocimiento de palabras ni superioridad de cuatro cabezas.

No se modifican T.1/T.2, D2.5, HTK-Digits, controles previos ni la UI.
Sin corpus, entrenamiento, gradientes o pesos persistidos. La siguiente
etapa es T.4; la causalidad aquí solo se refiere a las entradas por trama.
