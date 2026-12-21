# 7.1.1 | ¿Por qué falla la estimación de F3 al bajar la escala?

**El problema no se explica principalmente por marcas PSOLA equivocadas.**
Con la escala en 0,90, quitar el ruido conservando las decisiones de síntesis
de la mezcla recuperó todos los fallos por señal. En /o/ y /u/, cambiar
solo esas decisiones por las de la señal limpia no recuperó ninguno.
Es un diagnóstico sintético de la estimación de F3, no una corrección.

[Protocolo previo](transformation_f3_protocol_711.md) ·
[Controles](transformation_f3_controls_711.sha256) ·
[Resultados](transformation_f3_711.csv) · [Polos](transformation_poles_711.csv) ·
[Cruces](transformation_pairs_711.csv) · [Referencia 7.1](transformation_71.md)

## Señales y objetivo

Se conservan los 240 diseños de 4.7, cada uno con ganancia común y el
mismo ruido escalado en los dos niveles. Tono y duración permanecen en
1. Para cada salida, aplicar 4.5 al sufijo desde la muestra 1280:
14 tramas de 240 muestras cada 80 a 8 kHz. La mediana temporal de F3
sobre ternas finitas es Y. B es la misma medida sobre PSOLA. El centro
de diseño C no entra en la transformación ni en el seguimiento.

**Bajar** significa Y < B. **Acertar** significa |Y − 0,90 C| ≤ 100 Hz.
El error de la tabla es la mediana del error absoluto, no su media.
Las ausencias no suman aciertos. Hubo 240 pares válidos en cada nivel.

| Vocal | Limpio: aciertos | 20 dB: baja | Aciertos | Error Hz | 10 dB: baja | Aciertos | Error Hz |
|---|---:|---:|---:|---:|---:|---:|---:|
| /a/ | 48/48 | 18 | 17 | 772 | 2 | 0 | 919 |
| /e/ | 48/48 | 30 | 29 | 28 | 4 | 3 | 871 |
| /i/ | 48/48 | 30 | 29 | 38 | 16 | 15 | 601 |
| /o/ | 48/48 | 2 | 1 | 1011 | 1 | 0 | 1029 |
| /u/ | 48/48 | 2 | 0 | 1165 | 7 | 0 | 1143 |
| Todas | 240/240 | 82 | 76 | 838 | 30 | 18 | 894 |

La medición ya era difícil sin desplazar formantes. Con objetivos propios
de cada escala, PSOLA (1,00) acierta 149/240 y 89/240; el control 1,10,
148/240 y 59/240, a 20 y 10 dB respectivamente. Los tres alcanzan
240/240 en limpio. No son comparaciones con una misma frecuencia objetivo.

## Separar onda y plan

El [diagnóstico](../signal_lab/transformation_f3.py) fija tramos sonoros,
marcas, radios y soporte de interpolación. La primera letra indica la
onda y la segunda el plan: C limpio, N mezcla. Para cada plan se reutilizan
el interpolador de 7.1, la superposición normalizada y la transición a la
ruta regular. No se redetectan marcas al procesar ruido aislado.

| Nivel | CC | CN | NC | NN real | Fallos NN | Rescates CN | Rescates NC | En ambos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 dB | 240 | 240 | 78 | 76 | 164 | 164 | 2 | 2 |
| 10 dB | 240 | 240 | 17 | 18 | 222 | 222 | 0 | 0 |

Los rescates cuentan únicamente fallos de NN, no diferencias de totales.
A 10 dB, NC además pierde un acierto de NN. Por trama, CN rescata
2291/2300 y 3122/3135 fallos, no todos. En /o/ y /u/ juntas, CN rescata
95/95 y 96/96 señales, NC 0 y 0. El máximo error de reconstrucción de
CC y NN fue 0; la discrepancia máxima al sumar componentes procesados con
el mismo plan fue 5,56 × 10⁻¹⁶ o menor. CN y NC requieren información
privilegiada: no son mejoras utilizables en grabaciones reales.

## Evidencia espectral

Con preénfasis 0,97, centrado y Hamming como en 4.5, calcular la potencia
media por bin en T = objetivo ±100 Hz y H = 3200 a 3750 Hz. Por trama,
usar 10 log10(H/T) y la razón en dB entre la potencia de la voz CN y
la del ruido N−C procesado con el mismo plan N, dentro de cada banda.
Calcular cada espectro antes de elevar al cuadrado, sin restar potencias.
Se muestran medianas sobre todas las tramas, no solo errores.

| Vocal y nivel | H/T en CN (dB) | H/T en NN (dB) | SNR en T (dB) | SNR en H (dB) | Fallos finales en H / fallos |
|---|---:|---:|---:|---:|---:|
| /o/ 20 | −25,9 | −1,6 | −6,8 | −32,2 | 543/658 |
| /u/ 20 | −26,9 | −1,0 | −14,2 | −39,9 | 520/672 |
| /o/ 10 | −26,0 | −0,8 | −16,7 | −42,1 | 470/672 |
| /u/ 10 | −26,8 | −0,7 | −24,3 | −49,9 | 521/672 |

Incluso a 20 dB globales predomina el ruido alrededor del objetivo en
ambas vocales. La banda alta se acerca en potencia por bin a T, sin
superarla en la mediana. Una estimación alta no demuestra que la
resonancia física se desplazara hasta allí.

## Dónde se pierden las tramas

Reconstruir [4.7.1](../signal_lab/formant_origins.py) y verificar
[los polos](../signal_lab/formant_motion.py) de Burg 6, 8, 10 y 12.
Contar como viable una terna legal cuya tercera posición quede a ±100 Hz.
No se exige acertar F1 y F2. Cada fila suma 672 tramas, incluidas las
ausencias. Solo se muestran categorías con casos en este subconjunto.

| Vocal y nivel | Sin polo próximo | Ancho >600 Hz | Sin terna F3 viable tras admisión | Fallan local y DP con opción | DP pierde acierto local | Acierto final |
|---|---:|---:|---:|---:|---:|---:|
| /o/ 20 | 155 | 125 | 0 | 360 | 18 | 14 |
| /u/ 20 | 149 | 134 | 16 | 369 | 4 | 0 |
| /o/ 10 | 205 | 108 | 15 | 342 | 2 | 0 |
| /u/ 10 | 151 | 136 | 33 | 352 | 0 | 0 |

En /o/ y /u/ el suavizado no gana ni pierde aciertos con ruido a 0,90.
La tabla de polos cuenta como máximo una presencia por orden y trama;
sus medianas de ancho y radio usan el polo estable más próximo dentro
de la tolerancia, incluso si se rechaza. En /u/ a 20 dB, por ejemplo,
el orden 6 pasa de 672 a 35 tramas con polo próximo admitido frente a
limpio; el orden 10 pasa de 672 a 196. Los órdenes se solapan, no se suman.

En el CSV general, `dp_drop` incluye cualquier pérdida local al pasar a
DP, incluso si el suavizado la rescata. `dp_loss` solo cuenta pérdidas
que persisten al final. `missing` y `wrong_high` describen fallos ya
clasificados. Las tramas solapadas no son réplicas independientes.

**Siguiente pregunta:** en las tramas viables de /o/ y /u/, comparar
el coste local de la mejor terna cercana con el de la opción elegida,
separando el coste de F3 del de F1/F2 y de la continuidad. Antes de
cambiar el selector habría que distinguir candidatos próximos por
casualidad de resonancias respaldadas por la señal limpia.

## Reproducción

Desde la raíz, con el entorno del proyecto y directorios de salida nuevos:

```bash
tmp=$(mktemp -d)
python3 -B -m scripts.audit_transformation_f3 "$tmp/a" --workers 7
python3 -B -m scripts.audit_transformation_f3 "$tmp/b" --workers 4
diff -r "$tmp/a" "$tmp/b"
for f in "$tmp/a"/*.csv; do cmp "$f" "docs/$(basename "$f")"; done
python3 -B -m unittest discover -s tests -p 'test_transformation_f3.py' -q
```

El [evaluador](../scripts/audit_transformation_f3.py) verifica los hashes
antes y después, y reproduce los 54 agregados de F3 de 7.1 con tono y
duración 1. Las dos ejecuciones locales dieron archivos idénticos. No se
presupone identidad binaria entre plataformas. Sin audio real, escucha,
cambios de interfaz ni evaluación de reconocimiento.
