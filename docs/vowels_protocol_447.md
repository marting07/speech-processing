# 4.4.7: distribución de potencia entre /u/ y /n/

Diagnóstico de desarrollo, sin modificar E ni elegir bandas para el selector.
Reproducir [4.4.6](uno_short_446.md). Solo los 30 «uno» iniciales tienen
anotación de /n/. No imputar una nasal en el panel de cinco vocales.

1. Antes de medir, contar cobertura para 10, 15 y 20 ms. Exigir consenso
   previo (IoU ≥ 0,5 por región) tanto de /u/ como de /n/. Repetir por
   lector con sus marcas propias. No filtrar por resultado de E.
2. U = última ventana completa en /u/; N = primera completa en /n/.
   No extender ni interpolar. Medir el hueco g entre las regiones, no
   etiquetarlo. Contar solapamiento de la ventana posterior P de 4.4.6
   con /n/ en esos mismos pares. Si g ≥ w tomar además G de ancho w
   centrada en el hueco para explorar U→G y G→N, sin presumir continuidad.
3. Usar el perfil de 4.4.6 sin cambios: quitar DC, Hamming, FFT propia de
   256, 16 bandas [250k,250(k+1)) Hz, potencia relativa q. Ignorar ventanas
   sin perfil. Por clip y banda medir 100(qN−qU) en puntos porcentuales
   (pp), y 10 log10(potencia de banda N/U) sin normalizar por potencia
   total, para distinguir redistribución de aumento absoluto. No imponer
   piso para el logaritmo; omitirlo si la potencia es cero.
4. Verificar suma de cambios en pp igual a cero y reconstrucción de la
   variación total de 4.4.6. Informar medianas, signos y contribución de
   cada banda a la variación total media. Examinar todas las bandas, sin
   optimizar cortes ni interpretar frecuencias individuales como formantes.
5. Control: cuando quepa otra ventana A dentro de /u/ con la misma
   separación entre centros que U→N, comparar |qN−qU| con |qU−qA|.
   Si no cabe, dejar el control sin estimación; no acortar la separación.
6. Tabular todos los pares disponibles y, para cada contraste, los clips
   comunes a las tres duraciones. Separar lectores y consenso. Las
   observaciones repetidas no son voces independientes. No derivar un
   umbral de clasificación ni declarar validación en hablantes nuevos.
