# 5.7 | Modificar tono y duración con TD-PSOLA

**Qué se comprobó.** En las 720 señales sintéticas, las siete rutas dieron
exactamente la longitud pedida. Las 21 combinaciones de ruta y nivel
superaron sus objetivos globales de frecuencia fundamental (F0). Esto no
demuestra que suenen naturales ni que conserven todos los formantes.

[Protocolo previo](psola_protocol_57.md) · [Agregados](psola_57.csv) ·
[Procesamiento](../signal_lab/psola.py) · [Evaluador](../scripts/benchmark_psola.py) ·
[Uso en escritorio](desktop.md#psola-pitch-and-duration)

## Reimplementar la transformación

Usar mono de 8 kHz, de 40 ms a 30 s, con pico absoluto máximo 16. El
diálogo usa hasta dos segundos. Sea p el multiplicador de F0 y d el de
duración, ambos entre 0,80 y 1,25. El destino mide round(N·d) muestras.
No remuestrear toda la onda: eso acoplaría tono y duración.

1. Calcular [F0 robusta](pitch_tracking.md) con Kalman sobre ventanas de
   320 muestras cada 80, extendiendo por simetría 160 a la izquierda y
   159 a la derecha. Agrupar centros consecutivos con F0 finita; descartar
   grupos de un solo centro. Extender hasta medio salto entre centros y
   hasta el extremo si el grupo llega al borde. Interpolar linealmente el
   periodo T = 8000/F0 en muestras, con F0 limitada a 80–500 Hz.
2. En cada grupo quitar su media solo para buscar marcas. Anclar en el
   mayor valor absoluto. A izquierda y derecha predecir un periodo local y
   buscar el extremo de la misma polaridad en ±16 % del periodo. Repetir
   desde la marca hallada, sin salir del grupo. Estas marcas acústicas no
   son cierres glóticos medidos. Se requieren al menos dos.
3. Escalar la posición de la primera marca por d. Acumular tiempos reales
   de síntesis con paso T(round(t/d))/p y redondear solo el destino. Para
   cada t elegir la marca de análisis más próxima a t/d (empate: anterior).
   Así se repiten o saltan ciclos sin estirar sus muestras. En identidad
   reutilizar los instantes de las marcas, **no** devolver la entrada:
   ejecutar la misma mezcla y normalización.
4. Para cada marca copiar un grano con radio R igual al periodo local
   redondeado. Para |k| < R sumar la muestra desplazada multiplicada por
   w(k) = (1 + cos(πk/R))/2, y acumular w por separado. Recortar en ambos
   extremos del grupo, sin envolver. Dividir por el peso W donde W > 0.
5. Construir también una base con granos de radio 80, destinos cada 80
   muestras, fuentes round(t/d) acotadas y un último grano alineado a los
   extremos finales. Exigir peso positivo en todo el destino. Fuera de los
   grupos usar solo esta base. Dentro, interpolar de la base a la señal
   sincronizada con peso min(1, 4W)·min(1, distancia al borde / 40),
   contando desde uno. Así se limitan los cambios bruscos en los bordes.
   No hay recorte de amplitud ni normalización de pico. Solo la reproducción
   comparte una atenuación, si se necesita, para no superar 0,95.

## Evaluación

Regenerar el [panel](../signal_lab/controlled_speech.py) de 4.7: 240 diseños
de 320 ms, combinando cinco vocales, dos inicios, tres longitudes de tracto,
dos F0 nominales, dos anchos y dos niveles de entrada. Por diseño, conservar
la fuente, la realización de ruido y la ganancia entre niveles. Los valores
verdaderos se usan solo al puntuar. El [LPC con residual](../signal_lab/lpc_synthesis.py)
es un control de identidad, no un método para cambiar el tono. Ni CEP1 ni
Griffin-Lim alimentan el algoritmo.

Aciertos YIN dentro de ±5 % de la trayectoria objetivo, sobre **todas**
las ventanas completas de 40 ms cada 10 ms desde el inicio vocálico
escalado. Las abstenciones cuentan como fallos. Cada celda agrupa 240
señales. Denominador por columna: 5.040 ventanas si d = 1; 3.840 si
d = 0,80; 6.480 si d = 1,25. No son observaciones independientes.

| p | d | Limpio (%) | 20 dB (%) | 10 dB (%) |
|---:|---:|---:|---:|---:|
| 1 | 1 | 100,00 | 99,76 | 93,85 |
| 0,80 | 1 | 98,95 | 97,66 | 83,21 |
| 1,25 | 1 | 99,03 | 98,04 | 88,55 |
| 1 | 0,80 | 98,78 | 98,05 | 87,92 |
| 1 | 1,25 | 99,37 | 98,92 | 94,03 |
| 0,80 | 1,25 | 99,17 | 97,59 | 82,93 |
| 1,25 | 0,80 | 98,13 | 96,38 | 78,36 |

- El criterio era 90 % en limpio y 75 % con ruido, global por ruta y
  nivel. A 10 dB, p = 1,25 y d = 0,80, hubo 3.009/3.840 aciertos y 144
  abstenciones. En /e/ fueron 575/768 (74,87 %), con 20 abstenciones.
  No generalizar el resultado agregado a cada vocal.
- Las 5.040 salidas tuvieron marcas y ninguna superó el pico de entrada
  dentro de la tolerancia ni el valor uno. En identidad, error máximo
  2,23·10⁻¹⁶ o menor frente a entrada y 3,05·10⁻¹⁴ o menor frente a LPC.
  El mayor salto entre muestras adyacentes fue 1,0751 a 10 dB, también
  presente en el control. No es una medida aislada de clics.
- Cada ruta y nivel aportó 240 pares de ternas válidas en la parte estable.
  Con p = 1,25 y d = 0,80, las medianas del cambio absoluto de F1/F2/F3
  fueron 10,8/6,4/4,1 Hz en limpio y 14,8/33,0/112,5 Hz a 10 dB.
  Se compara la mediana temporal de cada trayectoria de 4.5 con la de
  entrada. Cambia también la estimación bajo ruido, no se puede atribuir
  toda la diferencia al filtro vocal.
- En las dos rutas con d = 1,25, YIN indicó tono en 71/1.680 ventanas
  previas al inicio en limpio, 45/1.680 a 20 dB y 13/1.680 a 10 dB **por
  ruta**. No ocurrió con las otras duraciones. La base regular puede
  repetir transitorios al alargar o atenuarlos al comprimir: en la prueba
  de 821 muestras a d = 0,80 el impulso final pasa de −1 a −0,5251.
  No se ajustaron parámetros tras observarlo. Falta una escucha ciega.

## Reproducir sin sobrescribir

Desde la raíz, con el entorno del proyecto y directorios nuevos:

```bash
export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
tmp=$(mktemp -d)
python3 -B -m unittest discover -s tests -p 'test_psola*.py' -q
python3 -B -m scripts.benchmark_psola "$tmp/a" --workers 4
python3 -B -m scripts.benchmark_psola "$tmp/b" --workers 3
cmp "$tmp/a/psola_57.csv" "$tmp/b/psola_57.csv"
cmp "$tmp/a/psola_57.csv" docs/psola_57.csv
```

El evaluador verifica el protocolo, el [manifiesto](psola_controls_57.sha256)
y la cadena de 5.6 antes y después. El CSV contiene 126 filas: 21 grupos
por seis desgloses (total y cinco vocales). No sumar los totales otra vez.
Dos ejecuciones locales dieron el mismo SHA-256:
`743d2675907f31a9ddfee919e800bc1688363883b2f6d3ab0c0d2c1c902aa7ba`.
La aritmética en otras plataformas puede variar en los últimos dígitos.
No se guardaron ondas, grabaciones ni modelos.
