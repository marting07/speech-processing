# 6.5 | Mínimos cuadrados recursivos frente a LMS y NLMS

Con referencia sincronizada, **RLS mejoró la SNR de 1.368 de 1.440
mezclas (95 %)** frente a 1.192 con LMS y 1.158 con NLMS. Las 72 pérdidas
de RLS ocurrieron a 20 dB. Con un auxiliar independiente solo mejoró 12
mezclas, todas con ruido coloreado a 0 dB. La ventaja depende del segundo
canal. No se sustituye ningún método de la aplicación.

[Protocolo previo](rls_protocol_65.md) · [Controles](rls_controls_65.sha256) ·
[Resultados](rls_65.csv) · [Pares](rls_pairs_65.csv) ·
[Filtro](../signal_lab/rls.py) · [Evaluador](../scripts/benchmark_rls.py) ·
[Vista](desktop.md#rls-comparison)

## Reimplementar RLS

1. Reutilizar el [panel de 6.3](../signal_lab/adaptive_panel.py). Para
   cada uno de los 240 diseños de 320 ms a 8 kHz generar voz s, ruido
   propagado v y mezcla d=s+v. El auxiliar x es la fuente antes del FIR
   o una realización independiente del mismo tipo. Solo d y x entran
   al filtro. El canal, la voz limpia y la SNR no son parámetros.
2. Al iniciar cada ensayo poner a cero 12 pesos w y 12 muestras de
   historial u. Fijar λ=0,9995, δ=10 y P=I/δ. P representa la inversa
   de la matriz de correlación regularizada. Tras n muestras se minimiza
   la suma de λ^(n−i)·(d[i]−wᵀu[i])² para i=1…n más λⁿ·δ·‖w‖².
   Los datos antiguos y la regularización inicial pierden peso.
3. Desplazar u e insertar x[n] al principio. Predecir wᵀu y emitir
   e=d[n]−wᵀu **antes** de actualizar. Con el P anterior, calcular
   z=P·u y h=λ+uᵀz. Exigir h finito y positivo. Actualizar
   w ← w + z·e/h y P ← (P−zzᵀ/h)/λ. Formar el producto exterior
   antes de dividir para conservar la simetría. No invertir matrices
   en cada muestra. Coste y memoria cuadráticos en el número de pesos.
4. Con d=(1,0) y x=(2,1) la primera predicción vale cero y la segunda
   2/(10λ+4). Conservar w, P e historial entre bloques de una señal.
   Si un bloque falla, descartar todo su avance. No reutilizar estado
   entre ejemplos ni entre referencias.

## Comparación pareada

Cada celda muestra la mediana de cambio de SNR en dB frente a la
mezcla y el número de mejoras estrictas entre 240 diseños sincronizados.

| Ruido | Entrada | LMS | NLMS | RLS |
|---|---:|---:|---:|---:|
| Blanco | 0 dB | +7,00 / 240 | +7,08 / 240 | +19,80 / 240 |
| Blanco | 10 dB | +6,32 / 240 | +6,27 / 240 | +12,84 / 240 |
| Blanco | 20 dB | +2,42 / 218 | +2,06 / 204 | +3,27 / 213 |
| Coloreado | 0 dB | +7,78 / 240 | +8,04 / 240 | +19,13 / 240 |
| Coloreado | 10 dB | +4,35 / 240 | +3,64 / 233 | +11,79 / 240 |
| Coloreado | 20 dB | −3,69 / 14 | −5,00 / 1 | +2,18 / 195 |

Para una salida y, medir 10·log10(‖v‖²/‖y−s‖²). RLS superó a LMS en
1.385 pares y a NLMS en 1.389, sin empates. Ganar al otro método no
implica mejorar la entrada. Con ruido coloreado a 20 dB ganó los 240
pares frente a cada control, pero en 45 siguió siendo preferible no
filtrar. Con blanco a 20 dB recuperó 5 pérdidas de LMS y convirtió 10
mejoras en pérdidas. No se seleccionó el mejor método por señal.

Con x fijo, la actualización de P no depende de d y la salida es lineal
en d. Solo para diagnóstico, repetir con estados nuevos y el mismo x
para obtener la respuesta a la voz y_s y al ruido y_v por separado.
Comprobar y ≈ y_s + y_v.

- **Voz:** 100·‖y_s−s‖/‖s‖. Con ruido coloreado, error mediano de
  7,73 % para RLS frente a 14,80 % y 17,41 % para LMS y NLMS. Con
  blanco, 6,83 % frente a 6,12 % y 6,68 %. Menos ruido no garantiza
  menos distorsión.
- **Adaptación:** medir 10·log10(‖v‖²/‖y_v‖²) en ocho bloques de 40 ms.
  En el primero RLS redujo el ruido blanco 13,34 dB y el coloreado
  13,41 dB (medianas). Las medianas de las diferencias por par frente
  a LMS y NLMS fueron +12,06 y +11,98 dB con blanco; +9,46 y +9,57 dB
  con coloreado. No son tiempos de ejecución.
- **Objetivos:** en las seis condiciones sincronizadas, la mediana de
  mejora de SNR fue positiva y mejoró al menos el 75 % de las mezclas.
  El cambio de reducción entre los primeros y últimos 80 ms también
  fue positivo en mediana: +35,77 dB con blanco y +25,19 dB con coloreado.

## Estabilidad y reproducción

En cada bloque de m muestras reconstruir las ecuaciones normales desde
A=δI y b=0. Con una fila de historial por muestra en U y pesos diagonales
W=(λ^(m−1),…,1), acumular A ← λᵐA + UᵀWU y b ← λᵐb + UᵀWd.
En los 23.040 cierres de bloque de ambas referencias, el máximo absoluto
de P−Pᵀ fue cero, el de PA−I inferior a 5,42·10⁻¹⁴ y el de Aw−b inferior
a 1,69·10⁻¹². El menor pivote de Cholesky de P antes de la raíz fue
0,000651 y el menor h fue 0,999500. La salida por bloques coincidió
exactamente con la continua. Se verificaron 240 identidades con auxiliar
nulo, sin picos por encima de uno en las salidas del panel. El error
aditivo máximo fue inferior a 2,50·10⁻¹⁵.

Desde la raíz, con el entorno del proyecto activo:

```bash
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg python3 -B -m unittest discover -s tests -p 'test_rls*.py'
tmp=$(mktemp -d)
python3 -B -m scripts.benchmark_rls "$tmp/a" --workers 4
python3 -B -m scripts.benchmark_rls "$tmp/b" --workers 3
for f in rls_65.csv rls_pairs_65.csv; do
    cmp "$tmp/a/$f" "$tmp/b/$f" && cmp "$tmp/a/$f" "docs/$f" || exit 1
done
```

Usar destinos nuevos. El evaluador verifica las huellas antes y después
y reproduce las tres tablas de 6.3 y 6.4. Los dos CSV nuevos fueron
idénticos entre ejecuciones locales; otras plataformas pueden variar
en los últimos decimales. Son 72 filas de RLS y 144 de comparaciones
(dos controles). No sumar las filas por vocal al total. En cada transición
el primer estado es el del control y el segundo el de RLS.

Los mismos diseños sintéticos se reutilizan con un FIR fijo que cabe en
12 coeficientes. No son hablantes independientes. No se evaluaron cambios
de canal, silencios prolongados, micrófonos, percepción ni reconocimiento.
No extrapolar a un sistema de un solo canal.
