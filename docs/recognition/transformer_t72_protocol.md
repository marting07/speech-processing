# T.7.2 | Protocolo previo de normalización HMM

Base e93b821. Solo desarrollo CV7 de T.6. Misma selección verificada,
corte de energía y orden que T.7.1: 1489 aceptados de 1600 en train,
287 de 300 en validación. Contar 13 rechazos como errores. Sin reservas,
D2.5, ajuste por validación, sustitución de controles ni persistencia de
pesos, grabaciones, identificadores o salidas por clip.

1. Reutilizar las doce celdas de T.7.1: T.7 y v2, primeros 13 y 15
   coeficientes incluido C0, train (estandarización global por canal solo
   con train), raw (sin normalizar) y CMN (restar media temporal de cada
   emisión). Sin columnas artificiales en HMM. No usar estadísticas de
   otras consultas. No elegir el mejor perfil.
2. En cada celda reajustar desde cero los HMM de T.7 solo con train,
   cinco estados y cinco iteraciones Baum-Welch, decisión Forward.
   Continuo diagonal determinista con regularización original; discreto
   con codebook nuevo de 32 centroides por semilla 17, 29 y 47. Mismas
   semillas y orden entre celdas. Total 48 ajustes de bancos de diez clases.
3. Reproducir las cuatro matrices T.7/13/train. Control separado: HMM
   continuo congelado de 6.7 sobre v2/15/CMN, con manifiesto, artefacto
   y matriz histórica verificados. No atribuir diferencias entre bancos
   a normalización ni suponer equivalencia con HMM multistream.
4. Contraste principal train a CMN con T.7/13 por familia y semilla.
   Secundarios train a raw y raw a CMN, repetir en cada perfil y ancho.
   Informar Top-1 y macro-F1 sobre 300, confusión con rechazo, ganancias,
   pérdidas y cambios de predicción incluso entre dos errores por palabra.
   Media simple de las tres semillas discretas, no tres cohortes.
   No clasificar los resultados como validación independiente.
