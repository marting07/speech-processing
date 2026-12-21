# 7.1 | Tono, duración y escala de formantes

**En limpio, los cuatro cambios de envolvente cumplieron los objetivos
globales de F1, F2 y F3. Con ruido, bajar la escala no desplazó de forma
fiable la F3 estimada.** No se cambia el algoritmo de 5.7, el procesamiento
de grabaciones ni los reconocedores.

[Protocolo previo](transformation_protocol_71.md) ·
[Huellas](transformation_controls_71.sha256) ·
[Agregados](transformation_71.csv) ·
[Transformación](../signal_lab/voice_transform.py) ·
[Evaluador](../scripts/benchmark_transformation.py) ·
[Uso en escritorio](desktop.md#voice-transformation)

## Reimplementar el procesamiento

1. Usar solo onda mono a 8 kHz, entre 320 y 240.000 muestras finitas,
   pico ≤16. Elegir multiplicadores de frecuencia fundamental p y duración
   d entre 0,80 y 1,25; para el conjunto de formantes f entre 0,90 y 1,10.
   No se puede modificar F1, F2 y F3 por separado. Con f=1 devolver el
   resultado del [TD-PSOLA congelado](psola_57.md), incluso para identidad.
2. Conservar los grupos sonoros, marcas de análisis, correspondencia y
   calendario de 5.7. Si T es el periodo local de entrada, el espaciado
   de destino es T/p. La posición de lectura para elegir el ciclo es
   t/d y la longitud de salida round(N·d). Crear la misma base de
   solapamiento regular para tramos sin marcas y huecos.
3. Para una marca de entrada m y de salida t, tomar R igual al periodo
   redondeado en m. Para cada desplazamiento entero k, usar la posición
   de entrada m+f·k, **no** m+k. Exigir |f·k|<R, que la posición esté
   dentro del grupo sonoro y que t+k esté en su destino. Con f>1 se
   comprime cada grano, buscando subir sus resonancias, sin adelantar
   el siguiente ciclo. Con f<1 se expande. No remuestrear toda la onda.
4. Interpolar las posiciones fraccionarias. Para cada u=f·k, recorrer
   los 24 índices j desde floor(u)−11 hasta floor(u)+12. Con z=j−u y
   c=min(1,1/f), usar c·sinc(c·z)·(1+cos(πz/12))/2, donde
   sinc(x)=sin(πx)/(πx) y sinc(0)=1. Desechar índices m+j fuera del
   grupo y dividir la suma ponderada por la suma de pesos restante.
   El corte c reduce el plegamiento al comprimir, no lo elimina por
   completo. La tabla depende de los desplazamientos y f, no de la vocal.
5. Ponderar la muestra interpolada por (1+cos(πf·k/R))/2, sumar en t+k
   y acumular ese peso W. Dividir donde W>0. Mezclar esta señal con la
   base regular usando min(1,4W)·min(1,distancia al borde/40), contando
   desde uno. Sin marcas solo actúa la duración. No recortar picos ni
   ajustar RMS. Una ganancia común protege exclusivamente la reproducción.
6. Para comparar los espectros del diálogo, obtener potencia media por
   bin en STFT Hamming de 240 muestras cada 80. Mostrar 10 log10 de la
   razón frente al máximo compartido, con suelo de −80 dB. Son espectros
   de las ondas, no trayectorias de formantes ni medidas de naturalidad.

## Evaluación

Mismos 240 diseños del [panel 4.7](../signal_lab/controlled_speech.py)
en limpio y con ruido a 20 y 10 dB. Cada nivel contiene 48 casos por vocal.
Las 11 rutas son las siete de 5.7 más las cuatro de la tabla. No se
ajustaron los controles después de medir. Las 7.920 salidas tuvieron la
longitud pedida, calendario idéntico a su control, marcas sonoras y
pico ≤0,939. Esto no garantiza que otras entradas no superen uno.

**Tono.** YIN en ventanas completas de 40 ms cada 10 ms desde round(640d).
Acierto a ±5 % de p·F0 nominal·(1,05−0,1t/(0,24d)), con t en segundos
desde ese inicio. Se incluyen las abstenciones como errores. Las 33
combinaciones de ruta y nivel cumplieron el criterio global (90 % en
limpio y 75 % con ruido). Las tasas de las cuatro rutas nuevas son:

| p | d | f | Limpio (%) | 20 dB (%) | 10 dB (%) |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0,90 | 100,00 | 99,74 | 95,30 |
| 1 | 1 | 1,10 | 100,00 | 99,78 | 94,78 |
| 0,80 | 1,25 | 0,90 | 99,18 | 97,85 | 84,48 |
| 1,25 | 0,80 | 1,10 | 97,76 | 96,85 | 83,62 |

**Formantes.** Aplicar el seguimiento 4.5 sin cambiarlo, desde
round(1280d) hasta el final. Por señal y formante, tomar la mediana
temporal de ternas completas. Sean X la estimación de entrada, B la de
PSOLA al mismo p,d, Y la nueva y C el centro estable conocido solo por el
evaluador. Hubo 240 ternas emparejadas por condición global. En el CSV:

- `error`: mediana de |Y−f·C| en Hz. `baseline`: mediana de |B−f·C|.
- `shift`: mediana del desplazamiento firmado Y−B. `deviation`: mediana
  de |Y−f·X|. Con f=1, esta última reproduce la columna de cambio absoluto
  de 5.7. Las 126 filas de referencia coincidieron.
- `direction`: número con (Y−B)·(f−1)>0. `improved`: número con menor
  error que B para el mismo objetivo. Se exigen ≥180 y >120 de 240,
  respectivamente, por formante y ruta en limpio. Las ausencias no suman.
  Los campos de objetivos vacíos indican que no se fijó criterio ahí.

En limpio, errores absolutos medianos y conteos de mejora frente a PSOLA:

| p / d / f | F1 (Hz) | F2 (Hz) | F3 (Hz) | Mejoras F1 / F2 / F3 |
|---|---:|---:|---:|---:|
| 1 / 1 / 0,90 | 17,2 | 22,3 | 29,5 | 204 / 224 / 240 |
| 1 / 1 / 1,10 | 10,1 | 14,4 | 11,3 | 208 / 240 / 240 |
| 0,80 / 1,25 / 0,90 | 15,0 | 18,3 | 24,6 | 219 / 240 / 240 |
| 1,25 / 0,80 / 1,10 | 19,7 | 15,5 | 13,2 | 168 / 232 / 240 |

## Límites

- El cumplimiento global no se extiende a toda vocal. En la última ruta
  limpia, para /u/ el estimador movió F1 en la dirección pedida en 40/48,
  pero solo se acercó más al objetivo en 20/48.
- Con p=d=1 y f=0,90, F3 bajó en 240/240 señales limpias, 82/240 a
  20 dB y 30/240 a 10 dB. Los errores absolutos medianos fueron 29,5,
  838,0 y 893,8 Hz. A 20 dB, tanto /o/ como /u/ dieron solo 2/48 en la
  dirección pedida. Con f=1,10 a 10 dB hubo 149/240 y error de 272,9 Hz.
  Falta separar desplazamiento espectral, ruido y asignación del seguidor.
- El alargamiento conserva también una limitación de la base: con
  p=0,80, d=1,25 y f=0,90 hubo 71 detecciones tempranas de YIN en
  1.680 ventanas limpias. El panel no demuestra inteligibilidad,
  naturalidad, rendimiento de reconocimiento o funcionamiento en vivo.

## Reproducción

Desde la raíz con el entorno del proyecto:

```bash
export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -B -m unittest discover -s tests -p 'test_transformation*.py' -q
tmp=$(mktemp -d)
python3 -B -m scripts.benchmark_transformation "$tmp/a" --workers 7
python3 -B -m scripts.benchmark_transformation "$tmp/b" --workers 5
cmp "$tmp/a/transformation_71.csv" "$tmp/b/transformation_71.csv"
cmp "$tmp/a/transformation_71.csv" docs/transformation_71.csv
```

Se verifican las huellas antes y después. El evaluador rechaza destinos
existentes y reproduce primero las 126 filas de 5.7. El archivo nuevo
contiene 198 filas: 33 grupos por seis desgloses (total y cinco vocales).
No sumar el total a las vocales. Las dos ejecuciones locales dieron el
mismo SHA-256: `f1c8d46f293db05310a4f7fb832b67eb5364e50b68daa44ee0d6115e825afd97`.
Los últimos decimales pueden variar entre plataformas.
