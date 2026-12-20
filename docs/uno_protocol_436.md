# 4.3.6: protocolo de compresión de energía

Comparación exploratoria de desarrollo, fijada antes de puntuar. Se repiten
los 30 «uno» de 4.3.4. No entrenar, ajustar constantes ni cambiar la app.
Reutilizar los cierres, los centros y la traza de B de 4.3.4 y 4.3.5.

Para cada ventana admisible de B, calcular

    S = 2^(-d/100) · media(f(E_i) · p_i)

con las mismas cinco tramas de 30 ms cada 10 ms, la misma periodicidad p_i
y la misma distancia d en ms al primer centro admisible. Empates: gana el
primer máximo. Sin candidatos, todos los métodos se abstienen.

| Método | f(E) por trama |
|---|---|
| B | E |
| B1 | raíz cuadrada de E |
| B2 | raíz cuarta de E |
| B3 | logaritmo natural de 1 + E/E0 |

E0 = 0,01 por la máxima energía de trama de todo el clip, como en 4.3.3.
No transformar los umbrales, ni comprimir la energía después de promediar.
Se mantiene p_i, no su peso relativo al combinar las tramas.

Primaria: centro dentro de la referencia semiabierta de consenso ampliado.
Informar cuántos de los 14 aciertos se conservan y cuántos de los 11 fallos
se recuperan. Objetivo: al menos una ganancia y ninguna pérdida en el consenso.
No elegir una variante solo por su total ni promoverla automáticamente.

Secundarias: repetir con las intersecciones menores de 50 ms y por lector.
Separar anticipaciones, retrasos, omisiones, centros en la nasal y error
absoluto mediano del centro respecto al punto medio. Comprobar los cambios
en los nueve fallos tardíos de puntuación, el anticipado y el bloqueo por
periodicidad. Una referencia ausente no indica un fallo. Los grupos se
solapan, y esta muestra ya motivó las hipótesis: no demuestra generalización.
