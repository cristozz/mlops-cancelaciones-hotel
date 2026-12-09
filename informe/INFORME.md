# Proyecto final: predicción de cancelaciones hoteleras con un ciclo MLOps completo

**Maestría en Ciencia de Datos e Inteligencia Artificial (V1E5)**
Módulo 14: MLOps y Puesta en Producción (MIAV1E514)
Docente: MSc. Kenji Kawaida Villegas
Maestrante: Christofer Toledo Luna (trabajo individual)
Universidad Autónoma Gabriel René Moreno (UAGRM), Facultad de Ciencias Exactas y Tecnología
Diciembre 2026

Repositorio: https://github.com/cristozz/mlops-cancelaciones-hotel

---

## 1. Resumen

Se llevó un clasificador de cancelación de reservas hoteleras desde la experimentación hasta un servicio en Kubernetes con tres réplicas. El ciclo de vida del modelo se gestiona en MLflow: 8 runs comparables, 3 versiones registradas y el alias `production` que consume el servicio. El servicio se empaquetó en una imagen Docker propia. La deriva se vigila con pruebas automatizadas que pasan con datos del mismo origen y fallan con datos derivados, y con un criterio explícito de reentrenamiento.

| Requisito | Resultado |
|---|---|
| Trazabilidad | Cada respuesta del servicio incluye versión del modelo, `run_id` y pod |
| Modelo desplegado | `hotel-cancelacion-clf` v2, ROC-AUC test 0,904 |
| Kubernetes | 3 réplicas; balanceo verificado; pod borrado con tráfico en curso: 120/120 en 2 de 3 ejecuciones; escalado 3→5→3 |
| Data drift | Verde con lote sano; rojo con deriva inyectada, señalando exactamente las variables alteradas |
| Concept drift | Alarma a las 7 semanas del cambio simulado; reentrenar recupera ROC-AUC de 0,61 a 0,78 |
| Reproducibilidad | Un comando reconstruye todo en ~6 min con las mismas métricas |

## 2. Problema y datos

**Problema:** estimar, en el momento de la reserva, la probabilidad de que se cancele. Sirve para decidir cuánto sobrevender (overbooking).

**Datos:** *Hotel Booking Demand* (Antonio, Almeida y Nunes, 2019; CC BY 4.0). 119.390 reservas de dos hoteles de Portugal, julio 2015 – agosto 2017, 37 % canceladas. Tras la limpieza quedan 119.203.

**Variables:** 21 (13 numéricas, 8 categóricas). Se excluyeron las que solo se conocen después de reservar o contienen el resultado (`reservation_status`, `assigned_room_type`, `booking_changes`), y `country`, por sospecha de fuga: PRT cancela 57 % contra 24 % del resto.

**Partición:** las llegadas hasta 2016 forman el periodo de referencia (train 70 %, validación 15 %, test 15 %); las de 2017 simulan los datos de producción.

La exploración inicial está en `notebooks/01_exploracion.ipynb`: cada hallazgo termina en una decisión del proyecto.

![Tasa de cancelación según variables de la reserva (notebook de exploración)](../reports/eda/01_factores_cancelacion.png)

**Hallazgo de fuga:** el 41 % de las filas pertenece a algún grupo de reservas idénticas; descontando la primera de cada grupo, el 33,6 % son copias. Con partición aleatoria, el 38,5 % de test tenía su gemela en train y el ROC-AUC se inflaba (0,98 en esas filas, 0,85 en el resto). Se corrigió con partición por grupos (`GroupShuffleSplit`), y las métricas reportadas ya no están infladas.

## 3. Fase 1: modelo, experimentación y MLflow

El servidor MLflow 3.18 corre en Docker (SQLite y proxy de artefactos). Cada run registra:
- parámetros y semilla;
- SHA-256 del archivo de datos;
- datasets de train y validación con su digest;
- métricas de train y validación y la brecha entre ambas;
- matriz de confusión;
- el pipeline completo (preprocesamiento + modelo) con firma y ejemplo de entrada;
- el commit de Git (automático).

Las métricas de test no se registran en los runs: se calculan una sola vez para el modelo elegido.

| Run | ROC-AUC val | F1 val | Brecha train-val |
|---|---|---|---|
| hist_gb lr=0.03, 800 iter, hojas 31, min_leaf 40 | **0,9065** | 0,779 | 0,039 |
| hist_gb lr=0.1, 300 iter, prof. 6, L2=1 | 0,9063 | 0,784 | 0,032 |
| hist_gb lr=0.1, 200 iter, hojas 31 | 0,9060 | 0,781 | 0,037 |
| random_forest 300 árboles, prof. 20 | 0,9056 | 0,780 | 0,059 |
| hist_gb lr=0.05, 400 iter, hojas 63 | 0,9051 | 0,782 | 0,056 |
| random_forest 200 árboles, prof. 12 | 0,8972 | 0,760 | 0,020 |
| logreg C=1.0 | 0,8614 | 0,744 | −0,005 |
| logreg C=0.1 | 0,8606 | 0,744 | −0,004 |

**Selección:** mayor ROC-AUC de validación. ROC-AUC mide si el modelo ordena bien por riesgo sin depender del umbral; con 37 % de positivos, accuracy sería engañosa. Los cinco primeros están a menos de 0,0015, dentro del ruido. El elegido no sobreajusta tanto como los modelos profundos (brecha 0,039 contra 0,059).

**Versionado:**

| Versión | Alias | Run | Uso |
|---|---|---|---|
| 1 | (ninguno) | `296c0c12…` logreg C=1.0 (val 0,861 / test 0,857) | Línea base; primer despliegue; destino de rollback |
| 2 | **production** | `57ab235c4d6c445a8c7d34308393d9d6` (val 0,9065 / test 0,9037) | Modelo desplegado |
| 3 | challenger | `f3666423…` reentrenado tras la alarma de concept drift (simulado) | No promovido: etiquetas simuladas |

El servicio consume `models:/hotel-cancelacion-clf@production`. La versión 2 proviene del commit `c58e504` y de los datos con SHA-256 `7c2ae42a…`.

![Experimento en MLflow ordenado por la métrica principal](capturas/01_mlflow_runs.png)

![Comparación de runs en MLflow](capturas/02_mlflow_comparacion.png)

![Model Registry con versiones y alias](capturas/03_mlflow_registry.png)

## 4. Fase 2: contenerización

`services/api/Dockerfile` parte de `python:3.12.13-slim-bookworm`, instala `requirements.txt` y corre como usuario no root con un `HEALTHCHECK`. El `requirements.txt` se exporta de `uv.lock` con versiones exactas, entre ellas `mlflow-skinny==3.18.0`, `scikit-learn==1.9.1` y `skops==0.16.0`.

La imagen no contiene el modelo. Al arrancar, el servicio resuelve el alias en el registro, descarga esa versión y recién entonces `/ready` responde 200. Así, promover o revertir un modelo es mover un alias y reiniciar los pods, sin reconstruir la imagen.

Endpoints: `/health` (proceso vivo), `/ready` (modelo cargado), `/info` (pod, versión, run) y `/predict` (lote de 1 a 1000 reservas, validadas con Pydantic). La CI construye la imagen y comprueba que arranca sin pasos manuales.

## 5. Fase 3: Kubernetes

```
              ┌─────────── namespace hotel-mlops ───────────┐
 cliente ──►  │ Service hotel-api (NodePort 30080)          │
              │    ├──► pod api #1 ─┐                       │
              │    ├──► pod api #2 ─┼── al arrancar ──────► │ ──► MLflow :5000
              │    └──► pod api #3 ─┘   (alias production)  │     (docker compose)
 navegador ─► │ pod UI Streamlit (30085) ──► Service (DNS)  │
              └─────────────────────────────────────────────┘
```

| Elemento | Configuración | Motivo |
|---|---|---|
| Deployment | 3 réplicas, `maxUnavailable: 0`, `maxSurge: 1` | Nunca menos de 3 listas al actualizar |
| readinessProbe | `/ready` | Sin modelo cargado no recibe tráfico |
| livenessProbe | `/health` | No depende de MLflow: no reinicia pods sanos |
| preStop | `sleep 5` | El Service retira el pod antes de que cierre conexiones |
| Recursos | requests 100m/256Mi, limits 500m/512Mi | El pod usa ~215 MiB |
| Downward API | `POD_NAME`, `NODE_NAME` | Cada respuesta indica qué pod la atendió |

Las demostraciones se ejecutan con `scripts/demo_k8s.ps1`, que guarda la salida en `evidencias/k8s/`:

- **Réplicas:** `kubectl get pods` muestra 3 pods `Running` y el EndpointSlice del Service lista las 3 IPs.
- **Balanceo:** 30 peticiones, cada una por una conexión nueva, se repartieron entre los 3 pods. En contraste, 10 peticiones por una misma conexión (keep-alive) fueron todas al mismo pod: el Service balancea conexiones, no peticiones.
- **Autorreparación:** se borró un pod con un bucle de 120 peticiones en curso (una cada ~0,25 s, límite de 3 s por petición). Kubernetes creó uno nuevo, que entró al balanceo cuando cargó el modelo (~20 s). Se ejecutó tres veces: dos dieron 120 de 120 respuestas; una dio 118, con 2 *timeouts* al comienzo. El primero empezó unos 2 s antes del borrado, lo que apunta a una demora momentánea del NodePort de Docker Desktop y no al reemplazo del pod. Desde entonces el script registra la hora exacta del borrado.
- **Escalado:** de 3 a 5 réplicas, con las peticiones repartidas entre los 5, y vuelta a 3.
- **Cambio de versión:** mover `production` a v1 y ejecutar `rollout restart` hizo que los pods sirvieran v1 sin cortes; luego se volvió a v2.

![Pods y servicios en el clúster](capturas/04_k8s_pods.png)

## 6. Data drift

Cada variable de un lote de 2.000 reservas se compara contra el baseline de entrenamiento:

- **Continuas** (`lead_time`, `adr`, noches, días en lista de espera): estadístico D de Kolmogorov-Smirnov. Compara las distribuciones acumuladas completas sin suponer su forma.
- **Discretas y categóricas:** PSI. Compara la proporción por categoría; KS no aplica a categorías sin orden y los empates de los conteos lo distorsionan.

**Umbral:** no se toma de un manual.
- Se simulan 2.000 lotes sanos con datos de validación, muestreando grupos completos de reservas idénticas como llegan en la realidad.
- El umbral de cada variable es el percentil 1 − 0,05/21 = 99,76 % de su estadístico (corrección de Bonferroni). Así, un lote sano da falsa alarma como máximo el 5 % de las veces, aunque se revisen 21 variables.
- Los umbrales resultantes (KS ≈ 0,10–0,17; PSI ≈ 0,01–0,16) son coherentes con la convención PSI de 0,1 para un cambio moderado.

| Lote | Resultado |
|---|---|
| Mismo origen (test) | Verde; 0 falsas alarmas en 30 lotes en las pruebas |
| Deriva inyectada (`lead_time` ×1,5+15, `adr` +25 %, 50 % a agencias online) | Rojo: `market_segment` 2,6×, `adr` 1,8× y `lead_time` 1,4× su umbral; las demás bajo 0,15× |

**Datos reales de 2017:** cada mes se comparó contra el mismo mes de 2015-16 para no confundir estacionalidad con deriva. Hay deriva real en 7 de 8 meses, sobre todo en cancelaciones previas, pedidos especiales y tarifa (mediana de enero a agosto: 92 EUR en 2016 y 107 EUR en 2017, +17 %).

![Data drift 2017 contra el mismo mes de la referencia](../reports/drift/data_drift_2017_mensual.png)

## 7. Concept drift

**Métrica:** ROC-AUC por lote de 2.000 reservas consecutivas de 2017 (20 lotes de ~2 semanas).

**Escenario simulado:** desde el lote 8 (abril 2017), en el segmento "agencia online con 30 días o más de anticipación", la etiqueta se invierte en el 25, 50, 75 y luego 100 % de las reservas. Las entradas no cambian, y una prueba automatizada confirma que el detector de data drift sigue en verde.

**Criterio de reentrenamiento:**
- **Umbral:** media − 2σ del ROC-AUC en un backtest fuera de tiempo (entrenar hasta junio 2016 y medir jul–dic 2016): 0,816 − 2 × 0,031 = **0,754**.
- **Alarma:** **3 lotes consecutivos** bajo el umbral (~6 semanas). Por azar ocurriría ~1 vez en 80.000.
- **Acción:** reentrenar con los últimos 4 lotes etiquetados.
- **Por qué no el ROC-AUC de test (0,904):** es del mismo periodo que el entrenamiento. Usarlo habría generado una alarma permanente con los datos reales.

![Concept drift: métrica por lote, umbral, alarma y reentrenamiento](../reports/drift/concept_drift.png)

| Escenario | Resultado |
|---|---|
| 2017 real | ROC-AUC medio 0,838 (mínimo 0,771): sin alarma. Hay data drift pero no degradación |
| 2017 simulado | Alarma en el lote 12 (fin de mayo – inicio de junio) |
| Reentreno (lotes 13–19) | v2 sin reentrenar 0,614; histórico completo 0,649; solo 2017: 0,709; **ventana de 4 lotes: 0,784** |

**Retraso de etiquetas:** la cancelación se confirma recién en la fecha de llegada (mediana de 69 días tras reservar). Mientras tanto:
- se vigilan las entradas (data drift) y la distribución de las predicciones (PSI de scores), ambas disponibles al instante;
- se usan como etiquetas parciales las cancelaciones que ya ocurrieron (la mediana se produce 54 días antes de la llegada);
- se evalúan primero las reservas con poca anticipación.

El gráfico muestra el límite de estas señales: el PSI de predicciones es idéntico en ambos escenarios, porque el concept drift puro no se ve sin etiquetas. Ninguna señal sin etiquetas dispara un reentrenamiento por sí sola.

## 8. Extras: API e interfaz

La API (FastAPI) publica su contrato en `/docs`. La interfaz Streamlit corre como Deployment dentro del clúster y llama al Service por su DNS interno (`hotel-api.hotel-mlops.svc.cluster.local`), es decir, consume el servicio desplegado. Tiene tres pestañas:
- **Predicción:** formulario con probabilidad, decisión, pod y versión.
- **Lote CSV:** predicción de hasta 1000 reservas.
- **Balanceo:** N peticiones con un gráfico de cuántas atendió cada pod.

![Interfaz: predicción individual](capturas/05_ui_prediccion.png)

![Interfaz: balanceo entre réplicas](capturas/06_ui_balanceo.png)

![Documentación interactiva de la API](capturas/07_api_docs.png)

## 9. Decisiones y lecciones

- **Medir antes de confiar:** el ROC-AUC 0,93 inicial venía de reservas duplicadas. La partición por grupos dio una cifra honesta y cambió el modelo ganador.
- **Simular como llegan los datos:** muestrear filas sueltas daba 9 de 30 falsas alarmas; muestrear grupos completos, 0.
- **Comparar contra lo esperable:** estacionalidad para data drift y rendimiento fuera de tiempo para concept drift. Sin eso, ambas alarmas habrían sonado siempre.
- **Data drift no es degradación:** 2017 cambió en varias variables y el modelo siguió dentro de lo esperado.
- **Separar imagen y modelo:** la misma imagen sirve cualquier versión, y el alias permite promover o revertir en segundos.

**Limitaciones:**
- MLflow es un único contenedor con SQLite; en producción iría sobre PostgreSQL y almacenamiento de objetos, con alta disponibilidad.
- Las imágenes son locales.
- No hay autoescalado.
- El monitoreo es por lotes y fuera del servicio.

## 10. Reproducción

```
powershell -ExecutionPolicy Bypass -File .\scripts\pipeline.ps1 -Reset
powershell -ExecutionPolicy Bypass -File .\scripts\demo_k8s.ps1 -Demo todo
uv run pytest
```

El primer comando reconstruye todo desde cero: dependencias, MLflow, datos, 8 runs, registro, drift, imágenes y despliegue. Se ejecutó dos veces y dio métricas idénticas. El detalle técnico está en `docs/ARQUITECTURA.md`, `docs/DRIFT.md` y `README.md`; el reparto del trabajo, en `docs/REPARTO.md`.
