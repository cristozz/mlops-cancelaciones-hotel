# Recorrido del código: qué hace cada línea importante

Para responder "¿qué significa esta línea?" con el archivo abierto. Los números de línea
enlazan al archivo (en GitHub llevan a la línea exacta).

Orden sugerido para recorrerlos:
1. `docker-compose.yml`: MLflow.
2. `train.py` y `register.py`: experimentos y registro.
3. `Dockerfile`: imagen de la API.
4. `main.py`: el servicio.
5. Manifiestos de `k8s/`: el despliegue.
6. `drift.py` y `concept.py`: el monitoreo.

## 1. `docker-compose.yml`: servidor MLflow

No construye nada: **arranca** un contenedor a partir de la imagen oficial de MLflow.

| Línea | Qué hace | Por qué |
|---|---|---|
| [13](../docker-compose.yml#L13) `image: ghcr.io/mlflow/mlflow:v3.18.0` | Imagen oficial, versión fija | Mismo servidor en cualquier máquina; no hace falta Dockerfile propio para MLflow |
| [16-17](../docker-compose.yml#L16) `mlflow server --host 0.0.0.0 --port 5000` | Escucha en todas las interfaces del contenedor | Con `127.0.0.1` solo sería accesible desde dentro del contenedor |
| [18](../docker-compose.yml#L18) `--backend-store-uri sqlite:////mlflow/mlflow.db` | Runs, métricas y registro van a una base SQLite | Persistente y sin instalar una base de datos aparte |
| [19-20](../docker-compose.yml#L19) `--artifacts-destination` + `--serve-artifacts` | Los modelos y gráficos se guardan en el volumen y el servidor los entrega por HTTP | Ni el host ni los pods necesitan acceso al disco del servidor |
| [21](../docker-compose.yml#L21) `--allowed-hosts ...host.docker.internal:5000` | Lista de nombres con los que se permite llamar al servidor | MLflow 3 rechaza nombres no listados, y los pods llegan con ese nombre |
| [22-24](../docker-compose.yml#L22) `--workers 2`, `ENABLE_JOB_EXECUTION=false` | Menos procesos | Baja la memoria de 2,4 GB a 0,6 GB para que quepan los pods |
| [26](../docker-compose.yml#L26) `"5000:5000"` | Publica el puerto en el host | UI en http://localhost:5000 |
| [28, 35-36](../docker-compose.yml#L28) `mlflow_data:/mlflow` | Volumen con nombre | Los datos sobreviven a `docker compose down` (solo `down -v` los borra) |
| [29](../docker-compose.yml#L29) `restart: unless-stopped` | Se reinicia solo si se cae o si se reinicia Docker | Disponibilidad básica |
| [30-33](../docker-compose.yml#L30) `healthcheck` | Docker consulta `/health` cada 10 s | Los scripts esperan a que esté `healthy` antes de entrenar |

## 2. `src/hotel_mlops/train.py`: experimentos

| Línea | Qué hace |
|---|---|
| [115](../src/hotel_mlops/train.py#L115) `set_tracking_uri(...)` | A qué servidor MLflow se envía todo (por defecto `http://localhost:5000`) |
| [116](../src/hotel_mlops/train.py#L116) `set_experiment("hotel-cancelacion")` | Agrupa los runs comparables |
| [50](../src/hotel_mlops/train.py#L50) `start_run(run_name=..., description=...)` | Un run por configuración, con una descripción de qué pregunta responde |
| [52-53](../src/hotel_mlops/train.py#L52) `log_params` | Hiperparámetros, semilla, SHA-256 de los datos y tipo de partición |
| [71](../src/hotel_mlops/train.py#L71) `log_input(ds, ...)` | Registra qué datasets se usaron (con su *digest*) |
| [80](../src/hotel_mlops/train.py#L80) `log_metrics` | Métricas de train y validación, y la brecha entre ambas (sobreajuste). **No** las de test |
| [88](../src/hotel_mlops/train.py#L88) `log_figure` | Matriz de confusión como artefacto |
| [92-100](../src/hotel_mlops/train.py#L92) `mlflow.sklearn.log_model(...)` | Guarda el **pipeline completo** (preprocesamiento + modelo) |

Detalles de `log_model`:
- **`signature`**: el contrato de entrada y salida.
- **`input_example`**: ejemplo de entrada guardado junto al modelo.
- **`skops_trusted_types`**: formato seguro de MLflow 3, en lugar de pickle.
- **`pip_requirements`**: versiones exactas que necesita quien cargue el modelo.

El *commit* de Git lo agrega MLflow solo, en el tag `mlflow.source.git.commit`.

## 3. `src/hotel_mlops/register.py`: registro y alias

| Línea | Qué hace |
|---|---|
| [33-34](../src/hotel_mlops/register.py#L33) `search_runs(..., order_by=["metrics.val_roc_auc DESC"])` | Elige el mejor run por la métrica principal en validación |
| [53](../src/hotel_mlops/register.py#L53) `test_metrics` | Evalúa en test **solo** el elegido, una vez, y guarda el resultado en su run |
| [70](../src/hotel_mlops/register.py#L70) `register_model(...)` | Crea una **versión nueva** (inmutable) del modelo registrado |
| [71](../src/hotel_mlops/register.py#L71) `set_registered_model_alias(..., "production", version)` | Mueve el alias: eso es "promover" |
| [83](../src/hotel_mlops/register.py#L83) `set_model_version_tag` | Etiquetas de trazabilidad: familia, métricas y commit |
| [130-131](../src/hotel_mlops/register.py#L130) `--set-alias N` | Promoción o *rollback* sin crear versión |

## 4. `services/api/Dockerfile`: imagen del servicio

Se construye con `docker build -t hotel-api:1.0.0 services/api`.

| Línea | Qué hace | Por qué |
|---|---|---|
| [4](../services/api/Dockerfile#L4) `FROM python:3.12.13-slim-bookworm` | Imagen base con Python exacto | Reproducible (nunca `latest`); *slim* = más liviana |
| [6-10](../services/api/Dockerfile#L6) `ENV ...` | Sin archivos `.pyc`, salida sin búfer (los logs aparecen al instante), pip sin caché | Imagen más chica y logs inmediatos en `kubectl logs` |
| [12](../services/api/Dockerfile#L12) `WORKDIR /app` | Carpeta de trabajo dentro de la imagen | |
| [15-16](../services/api/Dockerfile#L15) `COPY requirements.txt` + `RUN pip install` | Instala dependencias **antes** de copiar el código | Docker reutiliza esta capa mientras no cambien las dependencias: reconstruir tras cambiar código tarda segundos |
| [18](../services/api/Dockerfile#L18) `COPY app/ app/` | Copia el código del servicio | El modelo **no** se copia: se descarga al arrancar |
| [21-22](../services/api/Dockerfile#L21) `useradd` + `USER 10001` | Corre sin privilegios de root | Si alguien explota el servicio, no tiene control del contenedor |
| [24](../services/api/Dockerfile#L24) `EXPOSE 8000` | Documenta el puerto | Informativo; lo que publica el puerto es Kubernetes |
| [25-26](../services/api/Dockerfile#L25) `HEALTHCHECK` | Docker consulta `/ready` | Útil con `docker run`; en Kubernetes mandan las *probes* |
| [28](../services/api/Dockerfile#L28) `CMD ["uvicorn", "app.main:app", ...]` | Comando de arranque | El servicio responde sin pasos manuales |

`services/ui/Dockerfile` es igual, pero arranca `streamlit run app.py` en el puerto 8501.

## 5. `services/api/app/main.py`: el servicio

| Línea | Qué hace |
|---|---|
| [124](../services/api/app/main.py#L124) `get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)` | Pregunta al registro qué versión tiene hoy el alias `production` |
| [125](../services/api/app/main.py#L125) `load_model(f"models:/{MODEL_NAME}/{mv.version}")` | Carga **esa versión concreta**: lo reportado y lo servido siempre coinciden |
| [132](../services/api/app/main.py#L132) `load_with_retry` | Si MLflow no responde, reintenta cada 5 s sin tumbar el proceso |
| [143-145](../services/api/app/main.py#L143) `lifespan` + `threading.Thread(...)` | La carga corre en segundo plano: el servidor arranca enseguida |
| [155](../services/api/app/main.py#L155) `X-Pod-Name` | Cada respuesta dice qué pod la atendió |
| [160](../services/api/app/main.py#L160) `/health` | *Liveness*: el proceso está vivo (no depende de MLflow) |
| [165-167](../services/api/app/main.py#L165) `/ready` → 503 sin modelo | *Readiness*: Kubernetes no envía tráfico hasta que el modelo está cargado |
| [188-194](../services/api/app/main.py#L188) `/predict` | Valida con Pydantic (422 si un dato es inválido), convierte a float como en entrenamiento y devuelve la probabilidad |

## 6. `k8s/`: el despliegue

`kubectl apply -k k8s/` lee [kustomization.yaml](../k8s/kustomization.yaml) y aplica, en orden:
Namespace → ConfigMap → Deployment y Service de la API → Deployment y Service de la UI.

Qué pasa después:
1. El **Deployment** crea un **ReplicaSet**, que mantiene siempre 3 pods.
2. Cada pod arranca el contenedor y descarga el modelo.
3. Cuando `/ready` responde 200, el pod entra en los **endpoints** del **Service**.
4. Desde ese momento recibe tráfico.

### `api-configmap.yaml`

| Línea | Qué hace |
|---|---|
| [9](../k8s/api-configmap.yaml#L9) `MLFLOW_TRACKING_URI: http://host.docker.internal:5000` | Desde un pod, `host.docker.internal` es la máquina anfitriona, donde corre MLflow |
| [10-12](../k8s/api-configmap.yaml#L10) `MODEL_NAME`, `MODEL_ALIAS`, `PREDICTION_THRESHOLD` | Configuración fuera de la imagen: se cambia sin reconstruir |

### `api-deployment.yaml`

| Línea | Qué hace | Por qué |
|---|---|---|
| [8](../k8s/api-deployment.yaml#L8) `replicas: 3` | Tres copias del servicio | Alta disponibilidad: si cae una, atienden las otras |
| [9-10, 17-18](../k8s/api-deployment.yaml#L9) `selector` / `labels: app: hotel-api` | Vincula el Deployment (y el Service) con sus pods por etiqueta | El Service encuentra los pods por la etiqueta, no por nombre |
| [12-15](../k8s/api-deployment.yaml#L12) `RollingUpdate`, `maxUnavailable: 0`, `maxSurge: 1` | Al actualizar, crea uno nuevo antes de borrar uno viejo | Nunca hay menos de 3 pods listos |
| [20-22](../k8s/api-deployment.yaml#L20) `securityContext: runAsNonRoot` | Kubernetes impide correrlo como root | Refuerza el `USER` del Dockerfile |
| [23](../k8s/api-deployment.yaml#L23) `terminationGracePeriodSeconds: 20` | Tiempo máximo para cerrar ordenadamente | |
| [26-27](../k8s/api-deployment.yaml#L26) `image: hotel-api:1.0.0`, `IfNotPresent` | Usa la imagen local construida con `docker build` | Docker Desktop comparte imágenes con su Kubernetes: no hace falta registro |
| [30-31](../k8s/api-deployment.yaml#L30) `envFrom: configMapRef` | Carga el ConfigMap como variables de entorno | |
| [34-37](../k8s/api-deployment.yaml#L34) `POD_NAME`, `NODE_NAME` (Downward API) | El pod conoce su propio nombre | Así cada respuesta dice quién la atendió (demo de balanceo) |
| [39-40](../k8s/api-deployment.yaml#L39) `requests` / `limits` | Reserva 100m CPU y 256 MiB; tope 500m y 512 MiB | El planificador sabe dónde cabe; un pod no acapara la máquina |
| [42-45](../k8s/api-deployment.yaml#L42) `readinessProbe /ready` cada 3 s | Si falla 2 veces, sale del Service | Sin modelo no recibe tráfico |
| [47-50](../k8s/api-deployment.yaml#L47) `livenessProbe /health` | Si el proceso se cuelga, Kubernetes reinicia el contenedor | No depende de MLflow: no reinicia pods sanos si MLflow cae |
| [54-55](../k8s/api-deployment.yaml#L54) `preStop: sleep 5` | Al borrar el pod, espera 5 s antes de cerrar | Da tiempo a que el Service lo saque de sus endpoints: no corta peticiones |

### `api-service.yaml`

| Línea | Qué hace |
|---|---|
| [9](../k8s/api-service.yaml#L9) `type: NodePort` | Expone el servicio fuera del clúster, en un puerto del nodo |
| [10](../k8s/api-service.yaml#L10) `selector: app: hotel-api` | Reparte entre los pods con esa etiqueta **que estén listos** |
| [12-14](../k8s/api-service.yaml#L12) `port 8000 → targetPort 8000`, `nodePort: 30080` | Dentro del clúster: `hotel-api:8000`; desde el host: `localhost:30080` |

El reparto lo hace kube-proxy **por conexión**: con keep-alive, todas las peticiones de una
conexión van al mismo pod (lo muestra `demo_k8s.ps1 -Demo balanceo`).

## 7. Drift

| Archivo y línea | Qué hace |
|---|---|
| [drift.py 37](../src/hotel_mlops/drift.py#L37) `ks_statistic` | D de Kolmogorov-Smirnov: distancia máxima entre distribuciones acumuladas (variables continuas) |
| [drift.py 47](../src/hotel_mlops/drift.py#L47) `psi` | PSI: Σ (p_lote − p_ref)·ln(p_lote/p_ref) (discretas y categóricas) |
| [drift.py 99](../src/hotel_mlops/drift.py#L99) `_group_sample(null_pool, ...)` | Simula 2.000 lotes sanos tomando grupos completos de reservas de validación |
| [drift.py 100](../src/hotel_mlops/drift.py#L100) `q = 1 - alpha / len(features)` | Percentil 99,76 % (Bonferroni: 0,05 / 21 variables) |
| [drift.py 113](../src/hotel_mlops/drift.py#L113) `threshold = quantile(sims, q)` | Umbral de cada variable = lo máximo esperable por azar |
| [drift.py 141, 149](../src/hotel_mlops/drift.py#L141) `drift` / `is_red` | Rojo si alguna variable supera su umbral |
| [concept.py 47-59](../src/hotel_mlops/concept.py#L47) `backtest_threshold` | Entrena hasta junio 2016, mide jul-dic 2016: umbral = media − 2σ del ROC-AUC |
| [concept.py 35-40](../src/hotel_mlops/concept.py#L35) `alarms` | Cuenta lotes seguidos bajo el umbral; alarma al llegar a 3 |
| [monitor.py 161](../src/hotel_mlops/monitor.py#L161) `window = sim_batches[...]` | Tras la alarma, reentrena con los últimos 4 lotes |
| [monitor.py 335](../src/hotel_mlops/monitor.py#L335) `reg(..., "challenger", ...)` | Registra el reentrenado como `challenger`: candidato, no producción |
