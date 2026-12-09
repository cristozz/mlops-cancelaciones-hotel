# Guía para la defensa

## 1. Antes de empezar (15 minutos antes)

```powershell
cd <ruta>\mlops-cancelaciones-hotel
powershell -ExecutionPolicy Bypass -File .\scripts\levantar.ps1
```

Comprobar:
- [ ] Docker Desktop abierto y Kubernetes en verde (`kubectl get nodes` → `Ready`)
- [ ] `kubectl -n hotel-mlops get pods`: 3 `hotel-api` y 1 `hotel-ui` en `Running`
- [ ] `curl.exe http://localhost:30080/info` → `"model_version":"2"`

Pestañas abiertas en el navegador:
0. La presentación: `presentacion/presentacion.pdf`
1. MLflow, experimento `hotel-cancelacion`: http://localhost:5000
2. Model Registry: http://localhost:5000/#/models/hotel-cancelacion-clf
3. MLflow, experimento `hotel-cancelacion-monitoreo` → run `concept-drift`
4. API: http://localhost:30080/docs
5. UI: http://localhost:30085
6. `docs/DRIFT.md` con los dos gráficos

Una terminal PowerShell en la raíz del repositorio y, en VS Code (o GitHub), el notebook
`notebooks/01_exploracion.ipynb` y `docs/RECORRIDO_CODIGO.md` para las preguntas sobre líneas concretas.

## 2. Guion

### Parte A: presentación (8 diapositivas, ~10 min)

| Diap. | Tema | Idea central |
|---|---|---|
| 1 | Problema | Predecir cancelaciones para decidir el *overbooking*; el foco es la ingeniería alrededor del modelo |
| 2 | Dataset | Por qué este, 119.390 reservas, qué se asocia con cancelar, limpieza, fuga y duplicados |
| 3 | Arquitectura | Dónde corre cada pieza y cuándo se construye: MLflow con Compose, API/UI con su Dockerfile, despliegue con kubectl |
| 4 | MLflow | Por qué esos modelos, criterio de selección, versiones y alias (`production` / `challenger`) |
| 5 | Kubernetes | Cómo despliega (apply → ReplicaSet → pods → readiness → Service) y resultados de las demos |
| 6 | Data drift | KS y PSI, umbral calibrado, verde/rojo y deriva real 2017 |
| 7 | Concept drift | Simulación, umbral por backtest, alarma, reentreno, challenger, retraso de etiquetas |
| 8 | Cierre | Lecciones, limitaciones; se pasa a la demo |

### Parte B: demo en vivo (~8 min)

| Min | Qué mostrar | Qué decir |
|---|---|---|
| 0:00 | `notebooks/01_exploracion.ipynb` (secciones 4, 6 y 7) | Cómo se descubrieron los factores, la fuga y los duplicados que definieron el diseño |
| 1:30 | MLflow: ordenar, comparar, registro | Ver §3; `production` → v2 con su run y su commit |
| 3:00 | `demo_k8s.ps1 -Demo replicas` y `balanceo` | 3 pods `Running`; cada respuesta trae el pod; contraste con keep-alive |
| 4:30 | `demo_k8s.ps1 -Demo autorreparacion` | Se borra un pod con tráfico en curso: Kubernetes crea otro y el servicio sigue respondiendo |
| 5:30 | `uv run pytest tests/test_data_drift.py -v` | Verde con datos sanos, rojo con datos derivados |
| 6:30 | UI → Predicción y Balanceo | Consumo real contra el Service dentro del clúster |

Si falta tiempo, se omite la demo de escalado (la evidencia ya está en `evidencias/k8s/`).

## 3. MLflow en vivo: cómo hacer cada cosa

- **Ordenar:** botón `Sort` → `val_roc_auc` (descendente). También se puede hacer clic en la columna de la métrica.
- **Filtrar** (caja de búsqueda):
  - `params.model_family = "hist_gb"`
  - `metrics.val_roc_auc > 0.9`
  - `metrics.overfit_gap_auc < 0.04 and metrics.val_roc_auc > 0.9`
- **Mostrar métricas como columnas:** `Columns` → marcar `val_roc_auc`, `val_f1` y `overfit_gap_auc`.
- **Comparar:** marcar las casillas de 3 a 5 runs (por ejemplo los 2 lineales, el mejor bosque y los 2 mejores boosting) → `Compare`.
  - **Parallel coordinates:** cómo los hiperparámetros llevan a la métrica.
  - **Scatter `val_roc_auc` vs `overfit_gap_auc`:** el ganador está arriba sin estar a la derecha; el bosque profundo está arriba pero sobreajusta (brecha 0,059).
- **Dentro de un run:** pestañas de parámetros, métricas, artefactos (`confusion_val.png`, modelo con `MLmodel`, `requirements.txt` y ejemplo de entrada), y en Datasets `hotels-train` / `hotels-val` con su digest.
- **Registry:** la página del modelo muestra las versiones y alias; en la versión 2 → `Source run` lleva al run exacto.
- **Monitoreo:** run `concept-drift` → pestaña de métricas: `auc_real`, `auc_simulado` y `auc_reentrenado` por *step* (lote).

## 4. Si algo falla en vivo

| Síntoma | Causa probable | Arreglo |
|---|---|---|
| Pods en `0/1 Running` mucho tiempo | MLflow apagado: el pod no puede cargar el modelo | `docker compose up -d`; esperan solos (reintentan cada 5 s) |
| `curl` a `localhost:30080` sin respuesta | Despliegue borrado o Kubernetes reiniciado | `levantar.ps1` |
| `ErrImageNeverPull` / `ImagePullBackOff` | Imagen local borrada | `docker build -t hotel-api:1.0.0 services/api` |
| MLflow UI vacía | Volumen borrado | `pipeline.ps1 -Reset` (6 min; cambian los run_id) |
| `.ps1 cannot be loaded` | Política de ejecución de Windows | Usar `powershell -ExecutionPolicy Bypass -File ...` |

## 5. Capturas para el informe

### Cómo capturar y guardar

1. Poner el navegador a pantalla completa (F11). Si la tabla no entra, bajar el zoom a 80-90 % con Ctrl + `-`.
2. Pulsar **Win + Shift + S**, elegir **Rectángulo** y arrastrar sobre la zona indicada. La imagen queda en el portapapeles.
3. Sin copiar nada más, ejecutar en la terminal (raíz del repo):
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\scripts\guardar_captura.ps1 01_mlflow_runs
   ```
   Se guarda como `informe\capturas_mlflow_runs.png`. El informe solo acepta PNG, y el script garantiza ese formato.
4. Repetir con cada nombre de la tabla. Al terminar, regenerar el informe y el comprimido:
   ```powershell
   powershell -ExecutionPolicy Bypass -File ..\_herramientas_informe\generar_informe.ps1 -Carpeta .\informe
   powershell -ExecutionPolicy Bypass -File .\scripts\empaquetar.ps1
   ```

Antes de empezar: `levantar.ps1` debe haber terminado sin errores. En MLflow, elegir **Model
training** en el selector de arriba a la izquierda (no *GenAI*) y cerrar el panel del asistente
(✦, abajo a la derecha) si está abierto.

### Qué capturar

| Archivo | Dónde | Qué preparar | Qué debe verse en el recorte |
|---|---|---|---|
| `01_mlflow_runs` | http://localhost:5000 → experimento `hotel-cancelacion` → **Runs** | `Sort` → `val_roc_auc`, descendente. `Columns`: desmarcar *Dataset*, *Source* y *Models*; marcar en *Metrics* `val_roc_auc`, `val_f1` y `overfit_gap_auc`, y en *Parameters* `model_family` | Título *Runs*, botón `Sort: val_roc_auc` y los 8 runs con esas columnas (arriba el `hist_gb-learni0.03…`) |
| `02_mlflow_comparacion` | Misma tabla: marcar las casillas de 4 runs (1.º `hist_gb-learni0.03…`, 2.º `hist_gb-learni0.1-maxdep6…`, `random_forest-nestim300…` y `logreg-C1.0`) → botón **Compare** | Pestaña **Scatter Plot**: X-axis = `overfit_gap_auc`, Y-axis = `val_roc_auc`. Pasar el mouse sobre el punto más alto para que aparezca su nombre | Título *Comparing 4 Runs*, los dos ejes y el globo con el nombre del ganador |
| `03_mlflow_registry` | Menú izquierdo **Model registry** → `hotel-cancelacion-clf` | Nada (zoom 80 % si no se ven todas las columnas) | Nombre del modelo, descripción y tabla *Versions* con las 3 versiones, sus tags y la columna *Aliases* (`production` en v2, `challenger` en v3) |
| `04_k8s_pods` | Terminal PowerShell | Ejecutar `kubectl -n hotel-mlops get pods,svc -o wide` y luego `curl.exe -s http://localhost:30080/info` | Los 4 pods `Running` (3 api + 1 ui), los 2 Services con NodePort 30080/30085 y la respuesta JSON con `model_version` 2 |
| `05_ui_prediccion` | http://localhost:30085 → pestaña **Predicción** | Dejar los valores por defecto y pulsar **Predecir**; bajar hasta ver el resultado | Barra lateral (alias → versión 2, run, pod) y las 3 métricas: probabilidad, decisión y pod |
| `06_ui_balanceo` | http://localhost:30085 → pestaña **Balanceo entre réplicas** | Dejar 50 peticiones y pulsar **Enviar peticiones** | Gráfico de barras con los 3 pods, tabla de conteos y la línea "3 pods distintos · 0 errores" |
| `07_api_docs` | http://localhost:30080/docs | Opcional: desplegar `POST /predict` | Título *Hotel cancellation API* y los 4 endpoints: `/health`, `/ready`, `/info`, `/predict` |

## 6. Preguntas probables

### Preguntas tipo del docente (dataset, despliegue y código)

**¿Por qué este dataset?** Tiene variables numéricas y categóricas, deriva real entre años y meses,
y retraso de etiquetas natural (la cancelación se confirma al llegar, con una mediana de 69 días
después de reservar). Bank Marketing o Adult casi no tienen deriva natural.

**¿Cuántos registros y qué ingeniería aplicaste?** 119.390 reservas, 32 columnas, julio 2015 – agosto 2017.
- **Limpieza** (→ 119.203 filas): nulos de `children`, `meal` "Undefined", tarifas imposibles, reservas sin huéspedes.
- **Variables excluidas** (quedan 21): las que se conocen después de reservar o que contienen el resultado.
- **Partición por grupos**, por las reservas duplicadas.
- **Preprocesamiento dentro del pipeline:** imputación, escalado y *one-hot*.

Todo eso se descubrió en el notebook (secciones 2, 6 y 7).

**¿Hiciste exploración?** Sí: `notebooks/01_exploracion.ipynb`. Cada hallazgo termina en una decisión
(tabla final del notebook). El pipeline reproducible está en `src/`; el notebook importa esas
funciones para no duplicar lógica.

**¿Dónde está su despliegue?** En el Kubernetes de Docker Desktop de esta máquina, namespace
`hotel-mlops`: 3 pods de la API detrás del Service NodePort 30080, y la UI en el 30085.
MLflow no está en el clúster: es un contenedor de Docker Compose en el puerto 5000
(`kubectl -n hotel-mlops get pods,svc` y `docker ps`).

**¿Usaste Compose o Dockerfile?** Los dos, para cosas distintas.
- **Dockerfile:** *construye* nuestras imágenes (`services/api` y `services/ui`).
- **Compose:** *arranca* MLflow con su imagen oficial, que no necesita Dockerfile propio.

Detalle en ARQUITECTURA §2.

**¿En qué momento se construyen las imágenes?** En el paso 7 de `pipeline.ps1`, con
`docker build`, después del registro y antes del despliegue. Quedan en el Docker local, que el
Kubernetes de Docker Desktop comparte. Solo se reconstruyen si cambia el código del servicio;
cambiar de modelo no lo requiere.

**¿Cómo despliega Kubernetes?** `kubectl apply -k k8s/` crea el Namespace, el ConfigMap, el
Deployment y el Service. Luego:
1. El Deployment crea un ReplicaSet, que mantiene 3 pods.
2. Cada pod arranca el contenedor y descarga el modelo por alias.
3. Cuando `/ready` responde 200, entra en los endpoints del Service y recibe tráfico.

**¿Qué significa esta línea?** Ver `docs/RECORRIDO_CODIGO.md`: Compose, Dockerfile, manifiestos
y fragmentos de Python explicados línea por línea.

**¿Por qué esos modelos?**
- **Regresión logística:** línea base interpretable. ¿Cuánto se gana con algo más complejo?
- **Bosque aleatorio** y **HistGradientBoosting:** el notebook muestra relaciones no lineales (la cancelación sube por tramos con la anticipación) y combinaciones entre variables (el depósito *Non Refund* se concentra en grupos y agencias *offline*). Los árboles las capturan sin crear variables a mano.
- **Por qué no XGBoost o redes:** el foco es la ingeniería, y HistGradientBoosting (de scikit-learn) rinde parecido sin otra dependencia. Ganó por ROC-AUC de validación.

**¿Qué es el challenger?** El patrón *champion/challenger*:
- `production` (*champion*) es el modelo que sirve.
- `challenger` es un candidato: aquí, el modelo reentrenado tras la alarma de concept drift.
- Se promueve solo si supera al de producción en lotes nuevos. Aquí no se promovió porque se entrenó con etiquetas simuladas.

### MLflow y el modelo

**¿Qué representa cada run?** Una configuración de hiperparámetros entrenada con los mismos
datos (mismo SHA-256 y semilla 42). Su descripción dice qué pregunta responde (baseline lineal,
bosque poco profundo, etc.).

**¿Por qué elegiste ese modelo?** Por mayor ROC-AUC de validación (0,9065). Los 5 primeros
están a menos de 0,0015, dentro del ruido. Uno con menor brecha train-val y 3 veces más rápido
(`lr=0.1, depth=6`) también sería defendible. Test se miró una sola vez, después de elegir.

**¿Por qué ROC-AUC y no accuracy?** Con 36 % de cancelaciones, accuracy premia predecir
"no cancela". ROC-AUC mide si el modelo ordena bien por riesgo, independientemente del umbral.

**¿Cómo sé que el pod sirve ese modelo y no otro?** `GET /info` devuelve versión y `run_id`.
El servicio resuelve el alias a una versión concreta y carga exactamente esa.

**¿Qué pasa si muevo el alias?** Nada, hasta reiniciar: los pods cargan el modelo al arrancar.
`kubectl rollout restart` los reemplaza de a uno (`maxUnavailable: 0`) y los nuevos cargan la
versión nueva. La evidencia es `*_actualizacion.txt` (v2 → v1 → v2).

**¿Por qué no pickle?** MLflow 3 usa skops, que no ejecuta código arbitrario al cargar; hay
que declarar los tipos permitidos (`SKOPS_TRUSTED_TYPES`).

**¿Qué fuga encontraste?** El 41 % de las filas pertenece a grupos de reservas idénticas (un tercio, 33,6 %, son copias adicionales). Con partición
aleatoria, la gemela de una fila de test estaba en train: ROC-AUC 0,98 en esas filas contra 0,85
en el resto. Se corrigió con `GroupShuffleSplit`.

**¿Por qué excluiste `country`?** PRT cancela 57 % contra 24 % del resto: típicamente la
nacionalidad se completa en el check-in, así que el valor por defecto delata a quien no llegó.

### Docker

**¿Qué hace cada capa del Dockerfile?** Base slim con Python fijado; primero
`requirements.txt` (la capa se reutiliza si no cambian dependencias), luego el código, luego
usuario no root, `HEALTHCHECK` y `CMD` con uvicorn.

**¿De dónde sale `requirements.txt`?** De `uv export` sobre `uv.lock`. La CI falla si se
desincronizan.

**¿Por qué `mlflow-skinny`?** El servicio solo lee del registro; `mlflow` completo trae el
servidor y la UI.

**¿El contenedor depende del host?** No de nada instalado: necesita llegar por red a MLflow,
que también es un contenedor. Sin MLflow arranca igual y `/ready` responde 503 (lo verifica la CI).

### Kubernetes

**¿Cómo reparte el tráfico el Service?** kube-proxy elige un pod listo al azar por cada
**conexión** nueva. Con keep-alive, todas las peticiones de esa conexión van al mismo pod
(lo muestra la demo de balanceo).

**¿Por qué no se pierden peticiones al borrar un pod?** El pod borrado pasa a `Terminating`,
sale de los endpoints y `preStop` espera 5 s antes de cerrar. El pod nuevo no recibe tráfico
hasta que `/ready` confirma el modelo cargado.

**¿Por qué una ejecución de autorreparación tuvo 2 errores?** Fueron *timeouts* de 3 s al comienzo, y el primero empezó antes de borrar el pod: apunta a una demora del NodePort de Docker Desktop, no a la autorreparación. Las otras dos ejecuciones dieron 120/120. Se dejó la evidencia tal cual; en producción el cliente reintentaría las peticiones fallidas.

**¿Diferencia entre liveness y readiness?** Readiness decide si recibe tráfico (modelo
cargado). Liveness decide si se reinicia (proceso vivo). Liveness no depende de MLflow: si
MLflow cae, no tiene sentido reiniciar pods que funcionan.

**¿Por qué NodePort?** Acceso desde el host sin port-forward (que fija un solo pod). En la nube
sería LoadBalancer o Ingress.

**¿Cómo escalarías automáticamente?** Con un HorizontalPodAutoscaler por CPU (los requests ya
están definidos) o por latencia con métricas personalizadas.

### Drift

**¿Por qué KS para continuas y PSI para categóricas?** KS compara distribuciones acumuladas y
necesita orden y valores continuos. PSI compara proporciones por categoría y funciona igual
para categorías y conteos.

**¿De dónde sale el umbral de data drift?** De simular 2.000 lotes sanos con datos de
validación (grupos completos) y tomar el percentil 99,76 de cada estadístico. 99,76 = 1 − 0,05/21
(Bonferroni): como máximo 5 % de falsas alarmas por lote, revisando 21 variables a la vez.

**¿Y el de concept drift?** Media − 2 desviaciones del ROC-AUC en un backtest fuera de tiempo
(0,816 − 2 × 0,031 = 0,754). No se usa el ROC-AUC de test (0,904) porque es del mismo periodo:
en producción el modelo predice el futuro y rinde menos aun sin deriva.

**¿Por qué 3 lotes seguidos?** Un lote bajo el umbral ocurre por azar ~2,3 % de las veces;
tres seguidos, ~1 en 80.000. A cambio, la detección se demora ~6 semanas.

**¿Hay drift real en 2017?** Data drift sí (cancelaciones previas, pedidos especiales, tarifas).
Pero el ROC-AUC se mantuvo en 0,84 de media: sin degradación, no se reentrena.

**¿Qué haces mientras no llegan las etiquetas?** Data drift de entradas, PSI de predicciones y
cancelaciones tempranas como etiquetas parciales (la mediana ocurre 54 días antes de la
llegada). Ninguna ve el concept drift puro: el panel inferior del gráfico es idéntico en los
dos escenarios.

**¿Por qué reentrenar solo con 4 lotes?** Con todo el histórico la relación vieja domina
(ROC-AUC 0,65); con la ventana corta, 0,78.

**¿Por qué no promoviste v3?** Se entrenó con etiquetas simuladas. Queda como `challenger`; se
promovería si supera a producción en lotes nuevos.

### Proceso

**¿Cómo reproduzco todo?** `pipeline.ps1 -Reset`: 6 minutos, mismas métricas (se verificó dos veces).

**¿Qué cambiarías en producción?** MLflow con PostgreSQL + S3 y alta disponibilidad, registro
de imágenes, HPA, registro de predicciones y monitoreo como CronJob.
