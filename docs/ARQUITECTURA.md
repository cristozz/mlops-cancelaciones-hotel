# Arquitectura y decisiones

## 1. Componentes

| Componente | Qué hace | Cómo corre |
|---|---|---|
| Servidor MLflow | Tracking de runs, Model Registry y proxy de artefactos | Contenedor `ghcr.io/mlflow/mlflow:v3.18.0` (docker compose), SQLite + volumen `mlflow_data` |
| `hotel_mlops` (src) | Datos, entrenamiento, registro, drift y monitoreo | Python 3.12 con uv en la máquina local |
| `hotel-api` | Servicio de inferencia FastAPI | Imagen propia `hotel-api:1.0.0`, Deployment de 3 réplicas |
| `hotel-ui` | Interfaz Streamlit (extra) | Imagen propia `hotel-ui:1.0.1`, 1 réplica |
| CI | Lint, pruebas, construcción y arranque de imágenes | GitHub Actions |

Flujo:

```mermaid
sequenceDiagram
    participant Dev as train/register (local)
    participant ML as MLflow :5000
    participant Pod as pod hotel-api
    participant Svc as Service :30080
    participant Cli as cliente
    Dev->>ML: 8 runs (params, métricas, modelo)
    Dev->>ML: registra v1, v2 y mueve alias production -> v2
    Pod->>ML: arranque: get_model_version_by_alias(production) = v2
    Pod->>ML: descarga models:/hotel-cancelacion-clf/2
    Note over Pod: /ready pasa a 200 y el pod recibe tráfico
    Cli->>Svc: POST /predict
    Svc->>Pod: una conexión, un pod
    Pod-->>Cli: probabilidad + pod + versión + run_id
```

## 2. Qué se construye, cuándo y dónde

Orden real de `scripts/pipeline.ps1` (cada fila indica la línea del script):

| Paso | Qué ocurre | Comando | Dónde queda |
|---|---|---|---|
| 1. Servidor MLflow (l. 32) | **No se construye**: la primera vez Docker **descarga** la imagen oficial `ghcr.io/mlflow/mlflow:v3.18.0` (`docker-compose.yml`, l. 13) y arranca un contenedor | `docker compose up -d` | Contenedor `hotel-mlflow` en Docker, **fuera de Kubernetes**, puerto 5000. Datos en el volumen `mlflow_data` |
| 2. Entrenar y registrar (l. 49–53) | 8 runs, versiones 1-3 y alias `production` / `challenger` | `train`, `register`, `monitor` | Dentro de MLflow |
| 3. Imágenes API y UI (l. 54–55) | **Aquí se construyen**: `docker build` lee el `Dockerfile` de cada carpeta | `docker build -t hotel-api:1.0.0 services/api` y `docker build -t hotel-ui:1.0.1 services/ui` | Almacén de imágenes del Docker local. **No se suben a ningún registro** |
| 4. Despliegue (l. 56–59) | `kubectl apply -k k8s/` crea Namespace, ConfigMap, Deployments y Services; los pods usan las imágenes del paso 3 (`k8s/api-deployment.yaml`, l. 26) | `kubectl apply -k k8s/` y `rollout restart` | Pods en el clúster de Docker Desktop, namespace `hotel-mlops` (API :30080, UI :30085) |
| 5. Arranque de cada pod | El servicio resuelve el alias `production` y descarga ese modelo desde MLflow | automático (`services/api/app/main.py`, `load_from_registry`) | En la memoria del pod |

- **Compose y Dockerfile hacen cosas distintas.** Compose *arranca* MLflow con una imagen ya hecha; el Dockerfile *construye* nuestras imágenes (API y UI).
- **El clúster ve las imágenes sin subirlas a un registro.** Docker Desktop comparte su Docker con su Kubernetes, así que basta `imagePullPolicy: IfNotPresent`.
- **La imagen no contiene el modelo**, así que podría construirse antes de entrenar. Lo que debe ir después del registro es el despliegue, porque los pods necesitan que exista el alias.
- **Una imagen se reconstruye solo si cambia su código** (`main.py`, `Dockerfile` o `requirements.txt`). Para cambiar de modelo se mueve el alias y se reinician los pods.
- **`levantar.ps1` no construye nada:** verifica que las imágenes existan, arranca MLflow y despliega.
- **La CI de GitHub construye las imágenes solo para verificarlas**; no se usan para desplegar.
- **MLflow no está dentro del clúster** porque el entrenamiento corre en la máquina local y necesita escribir en él. Así sus datos no dependen del ciclo de vida del clúster: un reinicio de Kubernetes no los borra. Los pods llegan a MLflow como `host.docker.internal:5000`.

## 3. Modelo desplegado y trazabilidad

| Campo | Valor |
|---|---|
| Modelo registrado | `hotel-cancelacion-clf` |
| Alias consumido por el servicio | `production` → **versión 2** |
| Run de origen | `57ab235c4d6c445a8c7d34308393d9d6` (`hist_gb-learni0.03-maxite800-maxlea31-minsam40`) |
| Experimento | `hotel-cancelacion` |
| Algoritmo | HistGradientBoostingClassifier: `learning_rate=0.03`, `max_iter=800`, `max_leaf_nodes=31`, `min_samples_leaf=40` |
| Métricas | val ROC-AUC 0,9065 · test ROC-AUC 0,9037 · val F1 0,7785 |
| Código | commit `c58e504` (tag `git_commit` de la versión y `mlflow.source.git.commit` del run) |
| Datos | `hotels.csv` SHA-256 `7c2ae42a7353…` (parámetro `data_sha256` del run) |

Otras versiones:

| Versión | Alias | Origen | Para qué existe |
|---|---|---|---|
| 1 | (ninguno) | run `296c0c12…` `logreg-C1.0`, val ROC-AUC 0,8614 | Línea base lineal; primer despliegue y destino de rollback |
| 2 | `production` | run `57ab235c…` | Mejor modelo de la experimentación |
| 3 | `challenger` | run `f3666423…` `reentrenamiento-simulado` | Reentrenado tras la alarma de concept drift simulado; no se promueve (ver DRIFT.md §3.5) |

Estado exacto en `reports/registry_state.json` (se regenera con `register --status`).

**Cadena de trazabilidad.** `GET /info` de cualquier pod devuelve la versión y el `run_id` → el
run en MLflow tiene parámetros, métricas, datasets (con digest), commit de Git y el modelo →
el commit reproduce el código y el SHA-256 garantiza los mismos datos.

## 4. Decisiones

**D1. Dataset Hotel Booking Demand.** Tiene variables numéricas y categóricas (permite KS y PSI),
deriva real entre años y meses, y un retraso de etiquetas natural: la cancelación se confirma
recién en la fecha de llegada (mediana de 69 días después de reservar).
*Descartado:* Bank Marketing y Adult Income (son los datasets más usados y casi sin deriva natural).

**D2. Variables excluidas por fuga o poca utilidad.** Se usan 21 variables (13 numéricas y 8 categóricas).

| Variable | Motivo |
|---|---|
| `reservation_status`, `reservation_status_date` | Contienen el resultado |
| `assigned_room_type`, `booking_changes` | Se conocen después de reservar |
| `country` | Sospecha de fuga: PRT cancela 57 % y el resto 24 % (la nacionalidad suele corregirse en el check-in); 178 valores |
| `agent`, `company` | Identificadores con muchos nulos |
| `arrival_date_year`, `week_number`, `day_of_month` | El año no generaliza a años futuros; los otros dos son redundantes o ruido |

**D3. Partición por grupos (corrección de una fuga).** El 33,6 % de las filas son copias
exactas (reservas de grupo cargadas como filas idénticas). Con partición aleatoria, el 38,5 %
de test tenía su gemela en train: en esas filas el ROC-AUC era 0,98 y en el resto 0,85.
Se usa `GroupShuffleSplit`: las reservas idénticas del mismo día van juntas a una sola
partición (70/15/15). El ROC-AUC de test bajó de 0,928 a 0,904, ahora sin inflar.
Además cambió el modelo ganador: antes ganaba el que más memorizaba duplicados.

**D4. Métrica principal ROC-AUC.** Mide si el modelo ordena bien las reservas por riesgo, sin
depender del umbral de decisión, y es estable con clases 36/64. F1, precisión y recall se
registran para el umbral 0,5.

**D5. Selección en validación, test una sola vez.** Los runs solo registran métricas de train y
val. `register.py` evalúa en test únicamente el modelo elegido. Las 5 mejores configuraciones
quedan a menos de 0,0015 de ROC-AUC (dentro del ruido). Se aplicó la regla tal cual (mayor
`val_roc_auc`); una alternativa igualmente defendible sería elegir `hist_gb lr=0.1 depth=6`,
que tiene menor brecha train-val (0,032) y entrena 3 veces más rápido.

**D6. El servicio carga el modelo por alias al arrancar.** Cumple "consumir por referencia" y
permite promover o volver atrás sin reconstruir la imagen
(`register --set-alias N` + `rollout restart`). El servicio resuelve el alias a un número de
versión y carga esa versión, para que lo reportado y lo servido coincidan aunque el alias se
mueva durante la descarga.
*Costo:* un pod nuevo necesita MLflow disponible. Mientras no carga el modelo, `/ready` da 503
y Kubernetes no le envía tráfico, así que no se pierden peticiones.
*Descartado:* copiar el modelo dentro de la imagen (sería una ruta de archivo, no el registro).

**D7. Servidor MLflow en Docker Compose.**
- SQLite como backend y `--serve-artifacts`: clientes y pods suben y bajan artefactos por HTTP, sin acceso al disco del servidor.
- `--allowed-hosts`: MLflow 3 rechaza cabeceras `Host` desconocidas, y los pods llegan como `host.docker.internal:5000`.
- `--workers 2` y `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false`: bajan el consumo de 2,4 GB a 0,6 GB (el ejecutor de jobs solo lo usan las funciones GenAI).

**D8. Serialización skops.** MLflow 3 guarda los modelos sklearn con skops (no ejecuta código
al cargar, a diferencia de pickle) y exige declarar los tipos no estándar. Se declaran los
tres que genera scikit-learn en nuestros modelos (`SKOPS_TRUSTED_TYPES` en `model.py`).

**D9. Imagen del servicio.**
- Base `python:3.12.13-slim-bookworm`, usuario no root.
- `requirements.txt` exportado de `uv.lock` (`mlflow-skinny==3.18.0`, `scikit-learn==1.9.1`, `skops==0.16.0`…).
- La CI verifica que no se desincronice del lock.
- Se usa `mlflow-skinny` en lugar de `mlflow` porque basta para leer el registro.

**D10. Kubernetes.**

| Elemento | Decisión | Motivo |
|---|---|---|
| Réplicas | 3, `maxUnavailable: 0`, `maxSurge: 1` | Nunca menos de 3 listas durante una actualización |
| `readinessProbe` | `/ready` (modelo cargado) | Sin modelo no recibe tráfico |
| `livenessProbe` | `/health` (proceso vivo) | No depende de MLflow: no reinicia pods sanos si MLflow cae |
| `preStop: sleep 5` | Espera antes de cerrar | El Service saca el pod de sus endpoints antes de que corte conexiones |
| Recursos | requests 100m/256Mi, limits 500m/512Mi | El pod usa ~215 MiB; caben 5 réplicas junto a MLflow en 5,7 GB |
| ConfigMap | URI de MLflow, modelo, alias, umbral | Configurar sin reconstruir |
| Downward API | `POD_NAME`, `NODE_NAME` | Cada respuesta dice qué pod la atendió |
| Service | NodePort 30080 | Acceso desde el host sin port-forward |

**D11. Balanceo por conexión.** kube-proxy reparte **conexiones**, no peticiones. Si el cliente
reutiliza la conexión (keep-alive), todas las peticiones van al mismo pod; `kubectl port-forward`
además fija un solo pod. Por eso las demos usan una conexión nueva por petición
(`-DisableKeepAlive`), y la evidencia incluye el contraste con keep-alive.

**D12. UI Streamlit dentro del clúster.** Llama al Service por su DNS interno
(`hotel-api.hotel-mlops.svc.cluster.local`), así que el consumo es real contra el despliegue.
Una página HTML servida por la propia API compartiría la conexión del navegador y mostraría
siempre el mismo pod.

**D13. Umbrales de drift calibrados con los datos.** Ver [DRIFT.md](DRIFT.md).

## 5. Limitaciones y qué cambiaría en producción real

- **MLflow es un único contenedor con SQLite.** En producción: PostgreSQL + almacenamiento de objetos (S3/MinIO), autenticación y alta disponibilidad, porque los pods dependen de él al arrancar.
- **Las imágenes son locales** (el clúster comparte el daemon de Docker). En producción: un registro de imágenes y etiquetas inmutables por commit.
- **No hay autoescalado.** Se agregaría un HPA por CPU o por latencia.
- **El monitoreo es por lotes y fuera del servicio.** En producción el servicio registraría entradas y predicciones, y un CronJob ejecutaría `monitor` a medida que llegan las etiquetas.
- **La corrección de duplicados es por coincidencia exacta.** Pueden quedar casi-duplicados (reservas de grupo con alguna diferencia), lo que explica parte de la brecha entre test (0,90) y el backtest fuera de tiempo (0,82).
