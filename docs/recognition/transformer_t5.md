# T.5 | ¿Puede aprender el encoder?

[Protocolo previo](transformer_t5_protocol.md) · [Adam](../../experiments/transformer_adam.py) · [Evaluador](../../scripts/benchmark_transformer_t5.py) · [Pruebas](../../tests/test_transformer_training.py)

Desde la raíz, en el entorno del proyecto:

```sh
python3 -B -m unittest discover -s tests -p 'test_transformer*.py' -q
python3 -B -m scripts.benchmark_transformer_t5
```

El segundo comando emite JSON con errores por tensor y curvas por ensayo.
No recibe archivos, no abre el micrófono ni guarda pesos. El entrenamiento
y la evaluación usan exactamente las mismas señales.

## 1. Verificar antes de actualizar

En la red pequeña de [T.4](transformer_t4.md), calcular las derivadas
analíticas una vez. Para cada coordenada i, modificar solo ese valor y
restaurarlo tras medir ambos lados. Comparar con
`(L(x+h e_i) - L(x-h e_i)) / (2h)`, h = 1e-5. Para L, restar de cada
logit el de su clase objetivo y reducir con logaddexp antes de promediar.
Así la pérdida numérica no usa la rutina de entropía cruzada bajo prueba.

Pasaron 293 parámetros y 24 coordenadas de entrada. Máximos absolutos
redondeados: 2.41e-10 y 2.03e-11 en los bloques primero y segundo,
3.60e-11 en la entrada (límite 1e-7). Son derivadas de la pérdida final
respecto a cada bloque, no un barrido de todos los modelos posibles.

## 2. Adam sin biblioteca de optimización

Crear un optimizador nuevo por modelo. Iniciar m y v en cero por tensor.
Con gradiente g del lote completo y contador común t desde 1:

```text
m = 0.9 m + 0.1 g
v = 0.999 v + 0.001 g²
m_hat = m / (1 - 0.9^t)
v_hat = v / (1 - 0.999^t)
peso = peso - 0.003 m_hat / (sqrt(v_hat) + 1e-8)
```

Todas las operaciones son elemento a elemento. Adam conserva el diccionario
del encoder y reemplaza sus matrices solo tras validar el paso completo.
Las pruebas calculan ambos momentos desde la historia escalar ponderada,
sin recurrencia, y comprueban que un paso fallido no avanza el contador.

## 3. Memorización controlada

Generar las diez frecuencias del protocolo. Cada señal aporta 13 tramas
de 30 ms con salto de 10 ms. Usar la extracción y normalización de T.2
y el encoder de T.4 sin cambiar su arquitectura. Pérdida media local:

| Rasgos | Semilla | 0 | 1 | 10 | 50 | 100 | 200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| log-Mel | 17 | 2.07354 | 1.83028 | 0.75964 | 0.09711 | 0.03033 | 0.00981 |
| log-Mel | 29 | 2.83810 | 2.54426 | 1.02509 | 0.09584 | 0.03037 | 0.00978 |
| log-Mel | 47 | 2.93787 | 2.62851 | 1.22105 | 0.11613 | 0.03355 | 0.01081 |
| MFCC | 17 | 2.55971 | 2.46670 | 1.93463 | 0.16995 | 0.03275 | 0.00875 |
| MFCC | 29 | 3.13709 | 2.73587 | 1.79405 | 0.16278 | 0.03748 | 0.01081 |
| MFCC | 47 | 2.67682 | 2.42751 | 1.44952 | 0.17396 | 0.03556 | 0.00955 |

Los seis modelos acertaron los diez tonos al paso 200. Dos copias del
primer tono con etiquetas contradictorias dieron logits idénticos y
pérdida no inferior a ln(2). Dos ejecuciones locales del evaluador
coincidieron exactamente. Los tonos pueden distinguirse por frecuencia
sin aprender orden temporal. No se demuestra reconocimiento de palabras,
ventaja de una representación ni generalización a nuevos hablantes.
T.6 requiere un protocolo separado de desarrollo autorizado.
