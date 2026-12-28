# T.4 | Encoder para palabras aisladas

[Protocolo previo](transformer_t4_protocol.md) · [Implementación](../../experiments/transformer_encoder.py) · [Evaluador](../../scripts/benchmark_transformer_t4.py) · [Pruebas](../../tests/test_transformer_encoder.py)

## Reproducción

Desde la raíz, en el entorno del proyecto:

```sh
python3 -B -m scripts.benchmark_transformer_t4
python3 -B -m unittest discover -s tests -p 'test_transformer*.py' -q
```

El evaluador genera las señales de T.1 en memoria. Usa las mismas cinco
longitudes con log-Mel y MFCC para cada semilla (17, 29 y 47). No lee
diccionarios, modelos ni grabaciones. No utiliza autodiferenciación.

## Cálculo

1. Construir `WordEncoder(features, classes)`. Pasar a `forward` un tensor
   de rasgos (lote, tiempo, canales) y una máscara booleana (lote, tiempo)
   con al menos una trama válida por palabra. Proyectar a 16 canales y sumar
   las posiciones sinusoidales de [T.3](transformer_t3.md) una sola vez.
2. En cada uno de dos bloques independientes, calcular
   `U = X + MHA(LN1(X))` con cuatro cabezas globales. Después calcular
   `X = U + tanh(LN2(U) W1 + b1) W2 + b2` con 32 unidades internas.
   Mantener en cero las tramas inválidas al salir de cada bloque.
3. Normalizar cada trama final y promediar solo las válidas de cada palabra.
   Un mapa afín produce diez logits. La segunda salida de `forward` contiene
   las tramas normalizadas antes de promediar.
4. `loss_and_gradients(inputs, valid, labels)` recibe un índice entero por
   palabra. Restar el máximo de cada fila antes de calcular la entropía
   cruzada. Su derivada es (softmax menos etiqueta one-hot) / tamaño del
   lote. Repartir el gradiente del promedio entre las tramas válidas.
5. Recorrer los bloques en sentido inverso. Cada residual suma la derivada
   directa a la de su rama. Para tanh multiplicar por uno menos su salida
   al cuadrado. Para cada cabeza, con pesos A, propagar a QK transpuesto
   mediante `A * (dA - suma_fila(A * dA)) / sqrt(4)`; las posiciones
   excluidas no contribuyen. Sumar las tres contribuciones de Q, K y V.
6. En cada normalización, sean r la inversa de la raíz de la varianza
   poblacional más 1e-5, z la entrada centrada multiplicada por r y g el
   gradiente de salida multiplicado por la escala. La derivada de entrada
   es `r * (g - media(g) - z * media(g*z))`, con medias sobre canales.
   Devolver pérdida, gradientes por nombre y derivada de entrada sin
   actualizar parámetros.

## Evidencia sintética local

Seis lotes de cinco secuencias, 4906 parámetros con log-Mel y 4730 con MFCC.
Máxima diferencia absoluta frente a procesar cada palabra por separado:
1.73e-15 o menos en logits, tramas, pérdida y gradientes (límite 1e-10).
El relleno produjo ceros exactos en tramas finales y derivadas de entrada.

En la red pequeña, 30 diferencias centrales direccionales (29 tensores de
parámetros y la entrada) dieron un error máximo de 6.32e-11 o menos frente
al límite de 1e-7. Una dirección por tensor no comprueba cada coordenada.
Las etiquetas son artificiales: esto no estima precisión de reconocimiento.
La auditoría por bloque, Adam y el sobreajuste sintético corresponden a T.5.
