# Detección de deriva (data drift y concept drift)

Código: `src/hotel_mlops/drift.py`, `concept.py`, `scenarios.py`, `monitor.py`.
Pruebas: `tests/test_data_drift.py`, `tests/test_concept_drift.py`.
Salidas: `reports/drift/` y experimento MLflow `hotel-cancelacion-monitoreo`.

```powershell
uv run pytest tests/test_data_drift.py tests/test_concept_drift.py -v   # verde/rojo automatizado
uv run python -m hotel_mlops.monitor                                    # reportes + gráficos + runs en MLflow
```

## 1. Resumen

| Escenario | Resultado |
|---|---|
| Lote del mismo origen que el entrenamiento | **Verde**: ninguna variable supera su umbral |
| Lote con deriva inyectada (`lead_time`, `adr`, `market_segment`) | **Rojo** exactamente en esas 3 variables |
| 2017 real contra el mismo mes de 2015-16 | Deriva real en 7 de 8 meses (cancelaciones previas, pedidos especiales, tarifa) |
| ROC-AUC 2017 real | 0,838 de media, dentro de lo esperado fuera de tiempo: **sin alarma** |
| Cambio de concepto simulado (desde abril 2017) | **Alarma** en el lote 12; reentrenar recupera ROC-AUC de 0,61 a 0,78 |

## 2. Data drift

### 2.1 Prueba por tipo de variable

| Tipo | Variables | Prueba | Por qué |
|---|---|---|---|
| Continuas | `lead_time`, `adr`, `stays_in_week_nights`, `stays_in_weekend_nights`, `days_in_waiting_list` | Kolmogorov-Smirnov (estadístico D) | Compara las distribuciones completas sin suponer su forma: detecta cambios de media, dispersión o forma |
| Discretas y categóricas | las 16 restantes (`hotel`, `market_segment`, `deposit_type`, `adults`…) | PSI (Population Stability Index) | KS necesita un orden y valores continuos; con categorías no aplica y con conteos (0, 1, 2…) los empates lo distorsionan. PSI compara la proporción de cada categoría |

- **KS:** D = máx |F_ref(x) − F_lote(x)|, la mayor distancia entre las dos distribuciones acumuladas.
- **PSI:** Σ (p_lote − p_ref) · ln(p_lote / p_ref). Las categorías con menos del 0,5 % en la referencia se agrupan en `__otra__`.

La referencia (baseline) es la partición de **train**. Cada lote tiene 2.000 reservas.

### 2.2 Umbral: de dónde sale el número

No se usa un valor de manual. Se calibra con los propios datos (`DataDriftDetector.fit`):

1. Se simulan 2.000 lotes "sanos" de 2.000 filas tomados de **validación**: mismo origen que train, pero datos que el baseline no vio.
2. Cada lote se arma con **grupos completos** de reservas idénticas, porque así llegan en la realidad: una reserva de grupo trae decenas de filas iguales. Al muestrear filas sueltas, 9 de 30 lotes sanos daban falsa alarma.
3. Para cada variable, el umbral es el percentil **1 − α/k** de su estadístico en esos lotes, con α = 0,05 y k = 21 variables (percentil 99,76). Es la corrección de Bonferroni: la probabilidad de que un lote sano dispare **alguna** alarma queda ≤ 5 %, aunque se revisen 21 variables a la vez. Sin corrección, con 21 pruebas al 5 % cada una, un lote sano daría falsa alarma el 66 % de las veces.

Regla: **un lote está en rojo si al menos una variable supera su umbral.**

Umbrales obtenidos (`reports/drift/umbrales.json`):

| Variable | Prueba | Umbral |
|---|---|---|
| `lead_time` | KS | 0,167 |
| `adr` | KS | 0,132 |
| `days_in_waiting_list` | KS | 0,134 |
| `stays_in_weekend_nights` / `week_nights` | KS | 0,105 / 0,097 |
| `deposit_type` | PSI | 0,159 |
| `market_segment` | PSI | 0,122 |
| `previous_cancellations` | PSI | 0,102 |
| `customer_type` / `meal` | PSI | 0,085 / 0,091 |
| demás discretas | PSI | 0,008 – 0,061 |

Contraste con la práctica habitual: el PSI suele leerse como 0,1 = cambio moderado y
0,25 = cambio grande (Siddiqi, 2006). Los umbrales calibrados caen en ese rango para las
variables con muchas categorías y son más estrictos para las casi constantes (`babies`,
`required_car_parking_spaces`), donde un cambio pequeño ya es inusual.

### 2.3 Pruebas automatizadas (pytest)

| Prueba | Verifica |
|---|---|
| `test_ks_matches_scipy` | La implementación rápida de KS coincide con `scipy.stats.ks_2samp` |
| `test_same_origin_batch_is_green` | Un lote de test (mismo origen) → verde |
| `test_false_alarm_rate_is_controlled` | 30 lotes sanos → como máximo 3 en rojo (resultado actual: 0) |
| `test_injected_drift_is_red_and_points_to_the_right_features` | Lote con deriva inyectada → rojo y señala exactamente las variables alteradas |
| `test_each_test_type_detects_its_variable` | `adr` +15 % (KS) y 25 % de reservas pasadas a `Non Refund` (PSI) → rojo |

Deriva inyectada (`scenarios.inject_data_drift`): reservas con más anticipación
(`lead_time` × 1,5 + 15), tarifas 25 % más altas y la mitad de las reservas migrando a agencias online.

| Variable | Estadístico | Umbral | Veces el umbral |
|---|---|---|---|
| `market_segment` | PSI 0,316 | 0,122 | 2,6 |
| `adr` | KS 0,244 | 0,132 | 1,8 |
| `lead_time` | KS 0,239 | 0,167 | 1,4 |
| siguiente variable | | | 0,15 |

### 2.4 Datos reales de 2017

Comparar un lote de dos semanas contra 18 meses mezclados confunde estacionalidad con deriva:
el mes de llegada da PSI de 8 a 10 en cualquier lote, y la tarifa varía más entre verano e
invierno que entre años. Por eso cada mes de 2017 se compara contra el **mismo mes** del
periodo de referencia, con umbrales recalibrados para ese mes.

![Data drift 2017](../reports/drift/data_drift_2017_mensual.png)

- **Variables en rojo por mes:** enero 13, febrero 2, marzo 4, abril 2, mayo 0, junio 1, julio 7, agosto 8.
- **Deriva más fuerte:**
  - `previous_cancellations`: 4,9× el umbral en enero y 3,6× en agosto.
  - `total_of_special_requests`: 3,9× en febrero y 4,2× en abril.
  - `adr`: 2,5× en agosto, consistente con la subida de precios (mediana de enero a agosto: 92 EUR en 2016 y 107 EUR en 2017).
- **Lectura:** el negocio cambió entre años. Pero (§3.4) el ROC-AUC no cayó por debajo de lo esperado. **Data drift no implica degradación**: es una alerta temprana que pide revisar, no reentrenar automáticamente.

## 3. Concept drift

### 3.1 Qué se mide

La métrica principal (ROC-AUC) por **lote de 2.000 reservas consecutivas** según fecha de
llegada de 2017: 20 lotes de unas 2 semanas cada uno, con etiquetas reales.

### 3.2 Escenario simulado

`scenarios.inject_concept_drift`: en el segmento *reservas por agencia online con ≥ 30 días de
anticipación* (30-50 % de cada lote), la etiqueta se **invierte** en una fracción creciente de
reservas: 25 %, 50 %, 75 % y 100 % desde el lote 8 (18 de abril de 2017).

Historia: la agencia cambia sus condiciones y, en ese segmento, quienes cancelaban dejan de
hacerlo y viceversa. **Las entradas no cambian**: por construcción, ningún test de data drift
puede verlo (`test_concept_drift_is_invisible_to_data_drift`).

Primero se probó pasar reservas de "no cancela" a "cancela" dentro del segmento: el ROC-AUC casi
bajaba solo uno o dos puntos, porque el modelo ya ordenaba ese segmento como de alto riesgo. La
inversión sí cambia el orden de riesgo, que es lo que mide el ROC-AUC.

### 3.3 Criterio de reentrenamiento

| Elemento | Valor | Origen |
|---|---|---|
| Nivel esperado | ROC-AUC 0,816 ± 0,031 | **Backtest fuera de tiempo**: entrenar con llegadas hasta junio 2016 (49.102 reservas) y medir 15 lotes de jul–dic 2016 |
| Umbral | **0,754** | Media − 2 desviaciones del backtest |
| Alarma | **3 lotes consecutivos** bajo el umbral (~6 semanas) | Un lote bajo el umbral ocurre por azar ~2,3 % de las veces; tres seguidos, ~1 en 80.000 |
| Acción | Reentrenar con los **últimos 4 lotes etiquetados** (8.000 reservas) | La relación nueva; mezclada con el histórico se diluye (ver §3.5) |

¿Por qué no usar el ROC-AUC de test (0,904) como referencia? Test pertenece al mismo periodo
que train. En producción el modelo siempre predice el futuro, y fuera de tiempo rinde 0,82.
Con 0,904 como referencia, los datos reales de 2017 habrían disparado la alarma desde marzo
sin que el modelo estuviera peor que lo normal: una falsa alarma permanente.

### 3.4 Resultados

![Concept drift](../reports/drift/concept_drift.png)

| Escenario | ROC-AUC por lote | Alarma |
|---|---|---|
| 2017 real | media 0,838, mínimo 0,771 (febrero) | No |
| 2017 con cambio simulado | 0,86 → 0,76 → 0,75 → 0,70 → 0,75 … hasta 0,55 | Lote 12 (28 may – 7 jun 2017) |

- **Detección:** el cambio empieza en el lote 8; el ROC-AUC baja del umbral en el lote 10 y la alarma salta en el 12. Desde el inicio del cambio hasta la alarma pasan unas 7 semanas, y desde la primera caída, 3 lotes (la paciencia de la regla).
- **Caídas aisladas:** en datos reales, el lote 3 (0,771) estuvo cerca del umbral sin cruzarlo. Si una caída aislada lo cruzara, la regla de 3 lotes evitaría una falsa alarma.

### 3.5 Reentrenamiento

| Modelo evaluado en lotes 13-19 | ROC-AUC medio |
|---|---|
| v2 (producción, sin reentrenar) | 0,614 |
| Reentrenado con todo el histórico (2015-16) + lotes 0-12 de 2017 | 0,649 |
| Reentrenado solo con 2017 hasta la alarma (lotes 0-12) | 0,709 |
| **Reentrenado con los últimos 4 lotes (9-12)** | **0,784** |

Cuanto más pesa la relación vieja en los datos de entrenamiento, menos se recupera el modelo.
Una ventana corta aprende la relación nueva; el costo es entrenar con menos datos. Por eso se
fijó una ventana de 4 lotes (~8 semanas) y no "todo lo disponible". (Valores en
`reports/drift/resumen.json`, clave `auc_alternativas_de_ventana`.)

El reentrenado se registra como **v3 con alias `challenger`**, no `production`: viene de
etiquetas simuladas. En un caso real se promovería (`register --set-alias 3` +
`rollout restart`) tras confirmar en lotes nuevos que supera a producción. El rollback es el
mismo comando con la versión anterior (evidencia en `evidencias/k8s/*_actualizacion.txt`).

## 4. Retraso de etiquetas

En este dominio la etiqueta (¿se canceló?) se conoce recién **en la fecha de llegada**: la
mediana de anticipación es de 69 días y el percentil 90, de 265. Un modelo que empieza a fallar
hoy se confirmaría con métricas meses después. Mientras tanto:

1. **Vigilar las entradas (data drift).** Disponible al instante. No ve el concept drift puro (§3.2), pero sí cambios de mercado que suelen precederlo. En 2017 habría señalado `previous_cancellations` y `adr`.
2. **Vigilar la distribución de las predicciones.** PSI de las probabilidades contra las de referencia (panel inferior del gráfico de concept drift). También sin etiquetas. El gráfico muestra su límite: la curva es **idéntica** en el escenario real y en el simulado, porque si las entradas no cambian, las predicciones tampoco.
3. **Usar etiquetas parciales tempranas.** Una cancelación se conoce el día en que ocurre, no al llegar: la mediana es 54 días antes de la llegada, y el 65 % ocurre al menos 30 días antes. Comparar la tasa de cancelaciones ya observadas con la esperada por el modelo para reservas aún no vencidas da una señal semanas antes de tener la etiqueta completa. Esta señal está sesgada: los "no cancela" solo se confirman al final.
4. **Evaluar primero lo que vence antes.** Las reservas con poca anticipación dan etiquetas rápido y sirven de muestra temprana del rendimiento.
5. **No reentrenar a ciegas.** Sin etiquetas confirmadas no se reentrena: las señales 1 a 3 abren una revisión, y la alarma de la regla §3.3 (con etiquetas) decide el reentrenamiento.
