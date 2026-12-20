# Fase 5 | Escucha ciega local

**Estado: preparada, sin valoraciones humanas.** El objetivo de esta prueba
exploratoria es detectar diferencias de naturalidad, transitorios y continuidad
que los errores de reconstrucción o las mediciones de F0 no describen.
No es una prueba de reconocimiento ni una medición de inteligibilidad.

## Realizar una sesión

Desde la raíz, en el entorno del proyecto, comprobar primero la generación
sin reproducir nada:

```bash
python3 -B -m scripts.listen_synthesis --check
```

Para escuchar, elegir un volumen cómodo y ejecutar localmente:

```bash
python3 -B -m scripts.listen_synthesis --session escucha_01
```

1. No abrir las respuestas anteriores ni el código durante la escucha. Usar
   los mismos auriculares y el mismo volumen durante las 30 pruebas.
2. Pulsar Intro para escuchar o repetir el estímulo actual. Introducir
   tres enteros de 1 (muy malo) a 5 (excelente), separados por espacios,
   por ejemplo `4 3 5`. Se exige al menos una reproducción por estímulo.
3. Evaluar en este orden: **naturalidad** del sonido, **limpieza de
   transitorios** (sin golpes o ataques recortados) y **continuidad**
   (sin cortes, saltos o pulsaciones extrañas). Un cambio de tono por sí
   solo no es un defecto. Valorar el resultado, no adivinar el método.
4. Escribir `q` cancela sin guardar. Al completar los 30 estímulos se revela
   la correspondencia en `private_experiments/escucha_01/scores.csv`. Usar un
   nombre nuevo para otra sesión. No incluir identificadores personales.
   No se guarda audio, no se graba y el directorio queda fuera de Git.

## Diseño y lectura

El [script](../scripts/listen_synthesis.py) usa cinco vocales sintéticas
limpias de 320 ms con inicio fricativo, 115 Hz nominales y semillas
580001 a 580005. Cada vocal se presenta en seis versiones: original,
LPC 5.2 con residual completo, LPC1, CEP1, GL32 y PSOLA con tono ×1,25 y
duración original. Los dos primeros son controles casi idénticos. Comprobar
su diferencia máxima antes de reproducir (≤ 1e-8). Una sola ganancia
protege el pico de los 30 estímulos sin igualar la sonoridad de cada uno.
El orden cambia al azar por sesión y se registra con las respuestas.

Analizar solo sesiones completas. Para cada dimensión y método, comparar
por vocal con ambos controles y resumir las diferencias pareadas por
mediana y rango. Informar también la discrepancia entre controles. No
combinar las tres escalas, excluir evaluaciones por desacuerdo ni afinar
los métodos con las respuestas. Cinco vocales sintéticas y una escucha
individual no sustentan conclusiones sobre habla real ni sobre otros oyentes.
La identificación auditiva de una transformación sigue siendo posible.
