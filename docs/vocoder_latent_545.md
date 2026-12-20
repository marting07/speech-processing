# 5.4.5 | Fase latente del vocoder LPC

[Protocolo previo](vocoder_protocol_545.md) · [Huellas](vocoder_controls_545.sha256)
· [Paquete y síntesis](../signal_lab/vocoder_latent.py) · [Evaluación](../scripts/benchmark_vocoder_latent.py)
· [Agregados](vocoder_latent_545.csv) · [Pruebas](../tests/test_vocoder_latent.py)

**Cierre de 5.4:** con un solo paquete, LPH1 reproduce exactamente la
[ruta 011](vocoder_paths_544.md) sin aumentar el tamaño. Esto valida la
separación entre el reloj interno y el permiso de emitir tono. No demuestra
superioridad perceptual: la aplicación sigue usando [LPC1](vocoder_54.md).

## Cómo reconstruir el experimento

1. Analizar audio mono a 8 kHz con el codificador 5.4. Conservar el banco de
   12 coeficientes de reflexión, RMS y candidatos de F0 por bloque de 80
   muestras. Aplicar [C](vocoder_onset_543.md) **sólo a los inicios originales**
   de racha: para el retardo redondeado de 8000/F0 y sus vecinos a una
   muestra, tomar la mejor correlación centrada del bloque con su copia
   desplazada. Si no alcanza el umbral adaptativo de C, negar el signo de
   la frecuencia; no volver a vetar el siguiente bloque por esa decisión.
2. Escribir la cabecera de ocho bytes (ASCII LPH1 y longitud en muestras
   uint32 little-endian). Cada bloque ocupa 112 bytes: 14 float64
   little-endian, en orden reflexiones, F0 con signo y RMS. Cero significa
   ausencia de candidato; F0 negativa es estado latente, no frecuencia
   física negativa. Magnitudes no nulas entre 80 y 500 Hz. Un veto sólo
   puede iniciar una racha. Ambos lectores rechazan el formato ajeno.
3. Para un campo firmado s, interpolar |s| entre centros con s distinto de
   cero, obteniendo el reloj f. Integrar por trapecios desde fase cero:
   `fase[n] = fase[n-1] + (f[n-1]+f[n])/(2*8000)`. El último centro se
   calcula con la duración efectiva del bloque. Calcular la diferencia
   del flujo Rosenberg de fase módulo uno.
4. Interpolar el divisor d sólo entre centros con s positivo. Interpolar
   el indicador de s positivo sobre **todos** los centros para el balance b.
   El veto no aporta un centro sonoro, aunque el fundido del vecino puede
   alcanzar parte del bloque. Si no hay centros permitidos, usar sólo ruido.
   En otro caso, con ruido z de semilla 540001 y envolvente RMS interpolada r:

   ```text
   pulso = diferencia(flujo) * 8000 / (d * pi * sqrt(15/16))
   excitación = r * (sqrt(b) * pulso + sqrt(1-b) * z)
   ```

5. Reconstruir con el filtro todo polos de 5.2 y desénfasis 0,97. Multiplicar
   la salida cruda por la interpolación de RMS objetivo dividido por el RMS
   crudo con suelo 1e-8. El decodificador sólo recibe bytes de LPH1.
6. Sólo el evaluador recrea 5.4 y C para comprobar candidatos, permisos,
   ataques y paridad exacta de excitación, salida cruda y final con 011.
   Por separado, aplicar [atenuación global](vocoder_protection_542.md):
   dividir la salida final por el máximo entre uno y su pico absoluto.

## Resultados pareados

Dos corridas completas verificaron las huellas antes y después y produjeron
el mismo CSV byte a byte. Las 2.643.200 muestras de cada etapa de síntesis
coincidieron con 011. Hubo 241 vetos en 240 señales sintéticas y 51 en 44
grabaciones de desarrollo. Se reprodujeron los ataques de C por tipo y
nivel: ningún bloque de ataque sintético quedó marcado como sonoro. Esto
describe las decisiones de bloque, no una ausencia de energía periódica
en todas las muestras del fundido.

| Panel | Objetivos | Aciertos 5.4 | C | LPH1 | LPH1 con protección |
|---|---:|---:|---:|---:|---:|
| Sintético, 720 señales | 15.120 | 14.726 | 14.709 | 14.727 | 14.727 |
| Desarrollo, 100 grabaciones | 2.515 | 2.133 | 2.131 | 2.133 | 2.133 |

Acierto = YIN de salida dentro de ±5 % del objetivo. En síntesis es la
curva impuesta; en desarrollo es YIN de entrada, no una anotación manual.
Las ventanas se solapan. Los tres niveles sintéticos comparten 240 diseños;
no sumar el total synthetic a sus tres componentes del CSV.

- Frente a 5.4, C perdió 23 aciertos sintéticos y 14 reales. LPH1 recuperó
  23 y 13, respectivamente, pero sólo retuvo 1 de las 6 ganancias sintéticas
  de C y 1 de las 12 reales. En desarrollo también perdió un acierto común
  y añadió uno donde ambos fallaban. El empate no implica ventanas idénticas.
- Sin protección hubo 7 picos fuera de escala en clips sintéticos y 2 en
  desarrollo (5.4: 6 y 2). La atenuación corrigió los 9 sin cambiar ningún
  acierto ni fallo. Reducciones máximas: 0,994 y 1,379 dB. La mediana del
  error absoluto medio de nivel por clip pasó de 0,224 a 0,224 dB y de
  0,610 a 0,620 dB. Es una garantía de pico **muestral**, no entre muestras.

## Coste y reproducción

Sin bytes adicionales respecto a LPC1: 3.592 bytes por señal de 320 ms
(89.800 bit/s) y 11.208 por grabación de un segundo (89.664 bit/s), cabecera
incluida. Tiempo local de pared en esta Mac, Python 3.13.3, 72 señales
sintéticas (índices 0, 10, ..., 710), calentamiento y tres repeticiones
alternadas por señal. Medianas de 216 observaciones por operación, sin
protección ni oráculo. Las diferencias pequeñas pueden ser de reloj o carga.

| Paquete | Codificar (ms) | Decodificar (ms) |
|---|---:|---:|
| LPC1 | 12,8938 | 4,5736 |
| LPH1 | 12,9754 | 4,6038 |

Desde la raíz, con destinos nuevos. Sin `--include-dev` no se lee el panel
privado. La evaluación completa exige el panel local sellado 4.6.2, MSWC
español y FFmpeg para desempaquetar Opus. Sólo se publican agregados.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -p test_vocoder_latent.py
.venv/bin/python -B scripts/benchmark_vocoder_latent.py trained_models/latent545_synthetic
.venv/bin/python -B scripts/benchmark_vocoder_latent.py --timing
# Sólo con el panel autorizado:
.venv/bin/python -B scripts/benchmark_vocoder_latent.py trained_models/latent545_full --include-dev
cmp docs/vocoder_latent_545.csv trained_models/latent545_full/vocoder_latent_545.csv
```

El CSV conserva los campos pareados de 011. Los campos `peak`,
`protected_peak` y `attenuation_db` son máximos del panel; `lost` y `gained`
miden el cambio de aciertos al proteger LPH1. No se usaron reservas, no
se evaluaron hablantes inéditos y no se midió inteligibilidad.
