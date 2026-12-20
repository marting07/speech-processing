# 4.8.3: protocolo previo de cortes por formante

Experimento sintético de desarrollo, sin cambios al seguimiento de 4.5 o D.
Congelar el manifiesto de 4.8.2 y comprobar su cadena antes y después.
No ajustar parámetros, usar grabaciones, entrenar ni modificar la aplicación.

1. Reproducir las 720 ondas de 4.7, inferir desde audio y comprobar las
   salidas originales y las 1.444 filas de 4.8. Para cada ruta DP (4.5 y D)
   reutilizar sin cambios polos, anchos y máscara en la trayectoria completa.
   Sólo después de suavizar consultar referencias y factores para puntuar.
2. Un salto es estrictamente mayor de 350 Hz entre mediciones adyacentes.
   Un hueco interrumpe siempre los tres filtros. Comparar con la regla
   compartida (shared) dos alternativas, sin modificar Q, R ni inicialización:
   - independent: cada filtro se reinicia sólo por su propio salto.
   - spare_f2: sólo F2 ignora los saltos exclusivos de F3; si también
     salta F1 o F2, reinician los tres. Control del efecto F3 sobre F2.
   Aplicar después de recombinar la misma guarda conjunta (orden, separación
   mínima de 180 Hz, F1 >= 100, F3 <= 3750 y finitud). Contar los reemplazos
   por la terna DP, sin suprimir detecciones. Verificar paridad exacta
   de shared en todas las tramas y aislamiento de spare_f2 antes de guarda.
3. Comparar cada política con shared de su propia ruta. Medir aciertos
   conjuntos a ±100 Hz (incluidos los extremos), ganancias, pérdidas,
   cobertura, MAE por rol en detecciones, aciertos y saltos conjuntos e
   individuales, guardas y reinicios. Puntuar 6 tramas de transición y
   14 estables por onda. Sumar sin unir regiones, sin cruzar huecos.
   Omitidas cuentan como fallos. Desglosar por vocal, SNR y región.
   Contar configuraciones mejores, iguales y peores sumando los tres niveles.
4. Criterio para recomendar réplica, no adopción: más aciertos conjuntos
   sin empeorar MAE de ningún rol, saltos conjuntos ni por rol, guardas
   ni aciertos conjuntos marginales por vocal o SNR. Evaluar sin redondeo.
   Como diagnóstico secundario, revisar el resultado D frente a 4.5 con la
   misma política en las 108 tramas de 4.8.2; distinguir recuperar aciertos
   de perderlos en ambos métodos. No usarlas para seleccionar parámetros.
5. Pruebas sintéticas y dos corridas completas en directorios nuevos.
   Publicar CSV reproducibles sin audio. No interpretar ventanas solapadas
   ni niveles de ruido apareados como muestras independientes.
