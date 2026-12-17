# Dígitos aislados en español / Isolated Spanish digits

## Resultados / Results

| Método / Method | Aciertos / Correct | Exactitud / Accuracy | IC 95% / 95% CI |
|---|---:|---:|---:|
| CNN temporal / Temporal CNN | 554/700 | 79.14% | 76.14–82.14% |
| DTW exacto / Exact DTW | 550/700 | 78.57% | 75.57–81.57% |
| HMM continuo / Continuous HMM | 517/700 | 73.86% | 70.57–77.00% |

### Español

Los tres modelos congelados se evaluaron una vez sobre los mismos 700 clips de [Mozilla Common Voice 7.0 Single Word Target Segment](https://mozilladatacollective.com/datasets/cmkzhp64p00wlno07elrmt20y): 70 por dígito, un clip por participante según los metadatos, sin participantes compartidos con el entrenamiento o la validación de estos modelos. Se aplicó el mismo recorte por energía; los **64 clips con varios segmentos** contaron como errores para los tres. Los intervalos del 95% se estimaron con bootstrap estratificado por dígito. **Ningún modelo confirmó superar el 80%.** Los intervalos de CNN y DTW incluyen el 80%; el de HMM queda por debajo.

En una comparación anterior sobre los mismos 300 clips de **validación**, la CNN pasó de 163 a 258 aciertos tras cambiar el recorte tanto en entrenamiento como en validación. No fue una comparación antes/después sobre los 700 clips de prueba. Los resultados se limitan a dígitos aislados de este corpus. Mozilla prohíbe redistribuir el conjunto de datos o intentar identificar a sus participantes; aquí solo se publican agregados.

### English

The three frozen models were evaluated once on the same 700 clips from [Mozilla Common Voice 7.0 Single Word Target Segment](https://mozilladatacollective.com/datasets/cmkzhp64p00wlno07elrmt20y): 70 per digit, one clip per contributor according to corpus metadata, with no contributor overlap with these models’ training or validation data. All three used the same energy-based segmentation. The **64 clips with multiple segments** counted as errors for every method. The 95% intervals use a bootstrap stratified by digit. **No model was confirmed to exceed 80%.** The CNN and DTW intervals include 80%; the HMM interval falls below it.

In a separate comparison on the same 300 **validation** clips, the CNN went from 163 to 258 correct after changing the crop in both training and validation. This was not a before-and-after comparison on the 700 test clips. The results apply only to isolated digits from this corpus. Mozilla prohibits re-hosting or re-sharing the dataset and attempts to identify contributors; only aggregate results are reported here.
