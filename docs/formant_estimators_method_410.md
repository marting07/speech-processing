# 4.10: implementación y reproducción de LPC-E a LPC-H

[Protocolo registrado](formant_estimators_protocol_410.md) · [Resultados](formant_estimators_410.md)

## Entradas y controles

En la raíz del proyecto, usar el entorno existente. La ejecución es local,
sin audio externo, entrenamiento ni cambios en la aplicación. El programa
rechaza directorios ya existentes y verifica las huellas anteriores al
iniciar y antes de publicar sus tablas agregadas. Si se interrumpe, elegir
un directorio nuevo; no usar tablas parciales.

```sh
set -eu
export QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -q
for n in 6 5; do
  dir="trained_models/replay410_$n"
  .venv/bin/python -B scripts/benchmark_lpc_estimators.py "$dir" --workers "$n"
  .venv/bin/python -B scripts/check_lpc_estimators.py "$dir"
  for f in frames diagnostics summary paired acceptance; do
    cmp "$dir/$f.csv" "docs/formant_estimators_${f}_410.csv"
  done
done
```

1. Reconstruir el panel de 4.9.8: 24 configuraciones de /i/ sintética.
   Longitudes relativas 0,9 y 1,1 para explorar y 1,0 para el contraste.
   Cada combinación de inicio, tono y ancho aparece en ambas particiones,
   sin compartir las configuraciones completas ni sus semillas de ruido.
2. Sobre la fuente de entrada a 0 dB, aplicar la rampa de 4.8.13 para obtener
   la versión débil (−12 dB al inicio de la vocal). Puntuar cada versión
   limpia una sola vez. Usar 20 realizaciones de ruido por fuente, calibradas
   a 10 dB sobre la vocal de entrada a 0 dB. No recalibrar la rampa.
   El campo `step` se divide por 32 para obtener la fracción de **amplitud**
   del ruido. Usar 1, 2, 3 y 4 en entrada débil y 32 en las dos entradas.
   `draw=0,seed=0` identifica un control limpio.
3. Pasar únicamente la señal completa a `infer`. Reutilizar la máscara
   de periodicidad y el análisis 8 kHz de 4.5: resta de la media,
   preénfasis 0,97, centrado por trama y Hamming de 240 muestras con
   salto 80. Sólo las tramas activas se ajustan. Para E y H, reutilizar
   la FFT del proyecto (512 muestras con relleno de ceros) y el fondo
   inicial de 4.9: por frecuencia tomar el elemento de potencia de índice
   piso((N−1)/5), desde cero, entre todas las ventanas, dividir por
   −ln(0,8) y simetrizar bins conjugados. Es una estimación offline;
   incluye posibles componentes de voz, también con la señal limpia.
4. Ajustar los cuatro órdenes 6, 8, 10 y 12. Convención: a[0]=1 y error
   directo x[t]+Σ a[j]x[t−j], j de 1 a p. No se emplean bibliotecas de
   LPC, FFT, resolución de sistemas, búsqueda de raíces ni seguimiento.
   NumPy sólo proporciona aritmética y operaciones sobre arreglos.

## Coeficientes

**E: autocorrelación con fondo adaptativo.** Para cada bin de potencia P,
inicializar Q con el perfil anterior. Avanzar cronológicamente por todas
las ventanas (incluso inactivas), actualizando Q ← Q+α(P−Q). Usar α=0,20
cuando P≤Q y 0,02 si no. Estimar la potencia que se resta como
min(0,95Q, 0,98P). En las ventanas activas, restar los retardos 0 a 12
de su IFFT a los de la IFFT de P. El tope por bin conserva al menos
el 2 % de la potencia observada y evita autocorrelaciones indefinidas
por sustracción excesiva. No usa el ruido conocido del generador.

**F: Burg por mínimos cuadrados iterativamente ponderados.** Inicializar
errores directo e inverso con la ventana. Para cada orden alinear u y v
eliminando, respectivamente, la primera y la última muestra. Iniciar w=1.
Calcular k=−2Σ(wuv)/Σ(w(u²+v²)), con piso 1e−30 en el denominador y
límite de magnitud 0,999999. Calcular los residuos simultáneamente
f=u+kv, b=v+ku. Para tres refinamientos, obtener R=√(f²+b²), corte
c=1,5·mediana(R) y w=min(1,c/R) con pisos de 1e−15. Recalcular k con
los **mismos** u,v y los nuevos pesos. Sólo al terminar extender el
polinomio y pasar f,b al siguiente orden. A diferencia de LPC-A, se
ponderan residuos posteriores y no sólo la energía de los predictores.

**G: covarianza modificada regularizada.** Para cada p formar filas
[x[t], x[t−1], …, x[t−p]] y sus inversas, t=p…N−1. Sumar los productos
exteriores de esas filas en una matriz M. Tomar A=M[1:,1:] y b=−M[1:,0].
Sumar a la diagonal de A el 0,1 % de su media diagonal. Factorizar
A=LDLᵀ con L triangular inferior de diagonal unitaria. En la columna j
restar de cada elemento i≥j la suma Σ L[i,k]D[k]L[j,k] para k<j.
El nuevo elemento diagonal es D[j]; dividir los inferiores por D[j].
Resolver por sustitución hacia delante, división por D y sustitución
hacia atrás. Rechazar pivotes no positivos. No reflejar raíces inestables.

**H: error de predicción ponderado en frecuencia.** Suavizar P y el
perfil inicial Q por separado con pesos circulares [1,2,1]/4. Calcular
w=0,05+0,95(Ps/(Ps+Qs))², con cociente cero cuando el denominador sea
cero. Usar los retardos de IFFT(wP), sin reconstruir ni volver a enventanar
una señal temporal. El peso atenúa bins dominados por fondo; no garantiza
que un máximo espectral corresponda a un formante.

**Recursión para E y H.** Aplicar una carga relativa 1e−8 al retardo cero.
Partir de a=[1], energía e=r[0]. En el orden p obtener
k=−Σ a[j]r[p−j]/e para 0≤j<p. Extender a con un cero y sumar k veces
su reverso, como en F. Actualizar e ← e(1−k²). Rechazar energía inicial
no positiva o reflexiones no finitas o de magnitud ≥1.

## Evaluación

- Para cada banco resolver raíces con Durand-Kerner del proyecto y aplicar
  los mismos filtros. MDL se calcula sobre la ventana observada, no sobre
  un objetivo limpio. El banco alimenta ambos costes congelados, luego DP
  y el suavizado original. Sólo después se consulta la referencia, en las
  tramas de transición 8 a 13. `available` requiere al menos una terna con
  F3 correcta, no sólo un polo cercano: no equivale a cobertura de 4.9.8.
- `detected` indica que existe terna admisible. `viable` exige una terna
  con los tres aciertos. `final_joint` exige los tres simultáneamente
  después del seguimiento. Tolerancia ±100 Hz inclusive. Los huecos son
  fallos; el MAE en Hz sólo se calcula entre las detecciones del banco.
- En `paired`, para cada métrica contar 0→1 y 1→0 en las mismas observaciones;
  el saldo es variante menos control. `split=all,config=all` incluye ambos
  subconjuntos. No sumar ese agregado con los desgloses. En `acceptance`
  cada fallo se identifica por entrada:paso:selector. La decisión principal
  se lee en `contrast` contra Burg. Los otros controles son comparaciones
  adicionales, no criterios seleccionados después de ver los resultados.
- `diagnostics` cuenta polinomios sin resolver en toda la señal, una vez
  por banco, no una vez por selector. Los resultados describen el panel
  de desarrollo, no generalización a hablantes ni reconocimiento de palabras.
