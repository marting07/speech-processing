# 6.4 | LMS normalizado frente a LMS

**Normalizar el paso no resolvió las regresiones a 20 dB.** Con la
referencia sincronizada, NLMS superó en SNR a LMS en 592 de 1.440 mezclas
y perdió en 848. Frente a la entrada sin filtrar mejoró 1.158 mezclas;
LMS mejoró 1.192. Ambos métodos cumplieron cinco de los seis objetivos de
SNR y los seis indicadores de adaptación. No se sustituye LMS.

[Protocolo previo](nlms_protocol_64.md) · [Resultados](nlms_64.csv) ·
[Comparaciones](nlms_pairs_64.csv) · [Código](../signal_lab/nlms.py) ·
[Evaluador](../scripts/benchmark_nlms.py) · [Vista](desktop.md#nlms-comparison)

## Reimplementar la actualización

1. Usar la [simulación de 6.3](lms_63.md) sin cambios. El canal primario
   d[n] es la suma de voz s e interferencia v. El auxiliar x[n] contiene
   la fuente antes de la propagación o ruido independiente del mismo tipo.
   Es un segundo canal sincronizado, no el ruido exacto ni una calibración.
2. Inicializar 12 pesos y 12 muestras de memoria en cero para cada señal.
   Desplazar el historial e insertar x[n] en la primera posición para
   obtener u=(x[n], …, x[n−11]). Predecir p=wᵀu, emitir e=d[n]−p y solo
   entonces actualizar los pesos.
3. Calcular E=uᵀu, la suma de cuadrados de las 12 muestras, no su media.
   Usar w ← w + (0,012/(10⁻⁶+E))·e·u. Para un auxiliar nulo y memoria
   vacía, la actualización es cero. El término positivo protege la
   división incluso si E=0. Rechazar energía o estado no finitos sin
   conservar un bloque parcialmente procesado.
4. Reutilizar la misma instancia en bloques sucesivos de un flujo, nunca
   entre mezclas o referencias. Para E=12, el paso efectivo aproxima el
   0,001 de LMS. El RMS auxiliar es uno sobre el clip completo, pero E
   varía en cada instante. No se igualan los pasos efectivos medios.
   La normalización no utiliza el nivel de voz ni estima la SNR.
5. Para comprobar la aritmética, con d=(1,0,1) y x=(2,1,0), definir
   a=0,012·2/(4+10⁻⁶) y b=−0,012·a/(5+10⁻⁶). Las predicciones deben ser
   (0,a,2b). En la segunda muestra la energía incluye también la primera.

## Evaluación pareada

Regenerar los 240 diseños de 320 ms a 8 kHz con las semillas de 6.3 y su
[FIR causal](../signal_lab/adaptive_panel.py). Para cada tipo de ruido y
nivel usar exactamente la misma mezcla y auxiliar en LMS y NLMS. El control
independiente cambia solo el auxiliar. La voz limpia no entra al filtro
de la mezcla. Los mismos diseños se repiten, no son 1.440 hablantes.

Para u fijo, el paso varía con u pero no con d. Por tanto la recurrencia
sigue siendo lineal en el canal primario desde estado cero. Repetir con s
y v por separado, desde estados nuevos y con el mismo auxiliar, para
medir las componentes s' y v' de la salida e. Comprobar e=s'+v'.
Con Q la suma de cuadrados de toda una onda:

- Mejora de SNR frente a entrada: 10 log10(Q(v)/Q(e−s)).
- Reducción de interferencia: 10 log10(Q(v)/Q(v')). Error de voz:
  100·RMS(s'−s)/RMS(s). Estos errores pueden interactuar.
- Adaptación: reducción en los últimos 80 ms menos reducción en los
  primeros 80 ms por señal. Las curvas usan bloques de 40 ms sin reinicio.
  El cambio positivo no demuestra convergencia asintótica de los pesos.

## Resultados

Medianas en dB por condición sincronizada (240 señales por fila). La
diferencia pareada es la mediana de NLMS menos LMS por señal, no la resta
de las medianas. Las victorias comparan NLMS con LMS, no con la entrada.

| Ruido | SNR inicial | Mejora LMS | Mejora NLMS | Diferencia pareada | Victorias NLMS | Error vocal NLMS |
|---|---:|---:|---:|---:|---:|---:|
| Blanco | 0 | 7,00 | 7,08 | +0,08 | 156 | 6,68 % |
| Blanco | 10 | 6,32 | 6,27 | −0,06 | 102 | 6,68 % |
| Blanco | 20 | 2,42 | 2,06 | −0,48 | 72 | 6,68 % |
| Coloreado | 0 | 7,78 | 8,04 | +0,28 | 179 | 17,41 % |
| Coloreado | 10 | 4,35 | 3,64 | −0,74 | 49 | 17,41 % |
| Coloreado | 20 | −3,69 | −5,00 | −1,41 | 34 | 17,41 % |

El objetivo fue mediana positiva de mejora y al menos 75 % de mejoras
estrictas frente a entrada. Solo falló el ruido coloreado a 20 dB. La
reducción mediana de interferencia de NLMS fue 7,17 dB en blanco y 9,07
en coloreado, frente a 7,08 y 8,44 con LMS. El error vocal mediano subió
de 6,12 a 6,68 % y de 14,80 a 17,41 %, respectivamente. La referencia
no cambia de escala entre niveles, de ahí que se repitan esas métricas.

### Regresiones a 20 dB

| Ruido | Ambos empeoran | NLMS recupera | NLMS introduce pérdida | Ambos mejoran |
|---|---:|---:|---:|---:|
| Blanco | 15 | 7 | 21 | 197 |
| Coloreado | 225 | 1 | 14 | 0 |
| Total | 240 | 8 | 35 | 197 |

Cada resultado se clasifica contra la mezcla original. De las 248 pérdidas
de LMS, NLMS recuperó 8. Hubo 35 nuevas a 20 dB y otras 7 con ruido
coloreado a 10 dB. En coloreado a 20 dB solo una /a/ de las 240 mezclas
mejoró con NLMS. A ese nivel, el ruido original tiene un RMS del 10 % de
la voz. El error vocal mediano del 17,41 % ayuda a explicar por qué una
mayor reducción de ruido no basta.

Con auxiliar independiente NLMS solo mejoró 36/1.440 casos. Dos salidas
superaron un pico de uno frente a ninguna con referencia sincronizada.
No se recortó la señal para puntuar. En la vista se comparte una ganancia
de reproducción. No se evaluaron dispositivos, escucha, reconocimiento,
cambios de canal ni fuga de voz al auxiliar. Estos resultados corresponden
al paso prefijado, no a cualquier configuración posible de NLMS.

## Reproducir

Desde la raíz, en el entorno del proyecto:

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg
tmp=$(mktemp -d)
python3 -B -m unittest discover -s tests -p 'test_nlms*.py' -q
python3 -B -m scripts.benchmark_nlms "$tmp/a" --workers 4
python3 -B -m scripts.benchmark_nlms "$tmp/b" --workers 3
for f in nlms_64.csv nlms_pairs_64.csv; do
  cmp "$tmp/a/$f" "$tmp/b/$f"
  cmp "$tmp/a/$f" "docs/$f"
done
```

Verificar el [manifiesto](nlms_controls_64.sha256) antes y después y
cotejar las 72 filas de LMS. Cada CSV tiene 72 filas: dos ruidos, tres
niveles, dos referencias y seis desgloses (total y cinco vocales). En
las transiciones el primer estado corresponde a LMS y el segundo a NLMS.
No volver a sumar los totales. Las 240 identidades y la paridad entre
bloques y señal completa fueron exactas. El error de descomposición fue
inferior a 1,64·10⁻¹⁵. Los últimos dígitos pueden variar entre plataformas.
