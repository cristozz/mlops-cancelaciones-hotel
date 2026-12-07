# Guía de aprendizaje: el flujo completo, paso a paso

Objetivo: entender cada pieza del proyecto lo suficiente para rehacerlo sin ayuda.
Cada sección dice **qué es**, **por qué se hizo así**, **dónde está en el código** y **cómo
probarlo por tu cuenta**. Conviene leerla con el código abierto al lado.

## 0. El mapa

```
datos  ──►  entrenamiento  ──►  MLflow (runs)  ──►  Model Registry (versiones + alias)
                                                            │
                         imagen Docker (sin modelo) ◄───────┘ el pod lo descarga al arrancar
                                  │
                         Kubernetes: 3 pods detrás de un Service
                                  │
                   monitoreo: ¿cambian las entradas? ¿cae la métrica?
```

| Término | Qué es |
|---|---|
| Experimento (MLflow) | Carpeta lógica de runs comparables (`hotel-cancelacion`) |
| Run | Una ejecución de entrenamiento: parámetros + métricas + artefactos + modelo |
| Artefacto | Archivo guardado por un run (gráfico, modelo, CSV) |
| Modelo registrado | Nombre estable en el registro (`hotel-cancelacion-clf`) |
| Versión | Cada modelo que se registra bajo ese nombre (1, 2, 3…) |
| Alias | Etiqueta móvil que apunta a una versión (`production` → 2) |
| Imagen / contenedor | Plantilla inmutable / proceso que corre a partir de ella |
| Pod | Unidad mínima de Kubernetes: uno o más contenedores con IP propia |
| Deployment | Mantiene N pods iguales vivos y los actualiza de a uno |
| Service | IP y nombre estables que reparten conexiones entre los pods listos |
| Probe | Chequeo HTTP que Kubernetes hace al pod (¿listo? ¿vivo?) |
| Data drift | Cambia la distribución de las entradas X |
| Concept drift | Cambia la relación X → y (las entradas pueden no cambiar) |

## 1. Entorno con uv

**Qué es.** uv instala Python y las dependencias, y las fija en `uv.lock` con versión exacta
(también las transitivas). Cualquiera que ejecute `uv sync --frozen` obtiene el mismo entorno.

**Archivos.** `pyproject.toml` declara qué se necesita, `uv.lock` dice exactamente qué se
instaló y `.python-version` fija Python 3.12.

Grupos de dependencias:
- **principal:** entrenar, con `mlflow` completo.
- **`api`:** lo mínimo para servir, con `mlflow-skinny`.
- **`ui`:** Streamlit.
- **`dev`:** pytest y ruff.

```powershell
uv sync                         # crea .venv con todo
uv run python -m hotel_mlops.data
uv add --group api paquete==1.2.3
uv export --only-group api --no-hashes --no-emit-project -o services/api/requirements.txt
```

**Prueba.** Borra `.venv` y vuelve a ejecutar `uv sync`: queda idéntico.

## 2. Datos (`src/hotel_mlops/data.py`, `config.py`)

1. **Descarga verificada:** si el SHA-256 no coincide, se detiene. Garantiza que todos entrenan con el mismo archivo.
2. **Limpieza:**
   - 4 nulos de `children` → 0.
   - `meal="Undefined"` → `SC` (según el diccionario de datos son lo mismo).
   - Se quitan 180 reservas sin huéspedes, 2 tarifas imposibles y 5 filas con segmento o canal indefinido (119.390 → 119.203).
3. **Variables con fuga** (`config.EXCLUDED`): la pregunta clave es *¿lo sé en el momento de la reserva?*. `reservation_status` dice el resultado; `assigned_room_type` se decide al llegar.
4. **Partición por grupos.** Lo puedes ver tú mismo:

```python
from hotel_mlops import data as D, config as cfg
df = D.load_clean()
ref = df[df.arrival_date < cfg.REFERENCE_END]
ref.duplicated(cfg.FEATURES + ["arrival_date"]).mean()   # 0.336: un tercio son copias
```

Si una copia cae en train y su gemela en test, el modelo "recuerda" la respuesta y la métrica
se infla. Por eso `GroupShuffleSplit` manda cada grupo de copias a una sola partición.

5. **Tres conjuntos y un periodo de "producción":**
   - **train:** ajustar.
   - **val:** comparar y elegir modelos.
   - **test:** reportar una sola vez el elegido.
   - **2017:** simula lo que llega después del despliegue.

## 3. MLflow: experimentos y runs (`train.py`)

Levantar el servidor: `docker compose up -d` y abrir http://localhost:5000.

Lo esencial de `train_one`:

```python
mlflow.set_tracking_uri("http://localhost:5000")   # a qué servidor hablar
mlflow.set_experiment("hotel-cancelacion")          # en qué experimento
with mlflow.start_run(run_name=..., description=...):
    mlflow.log_params({...})                         # hiperparámetros y metadatos (semilla, sha)
    mlflow.log_input(dataset, context="training")    # qué datos (con digest)
    pipe.fit(X_tr, y_tr)
    mlflow.log_metrics({...})                        # resultados
    mlflow.log_figure(fig, "confusion_val.png")      # artefacto
    mlflow.sklearn.log_model(pipe, name="model",
        signature=..., input_example=...,            # contrato de entrada/salida
        skops_trusted_types=[...], pip_requirements=[...])
```

Ideas clave:
- **El preprocesamiento va dentro del pipeline guardado:** la API recibe datos crudos y aplica exactamente la misma transformación.
- **MLflow guarda el commit de Git automáticamente** (`mlflow.source.git.commit`). Por eso conviene hacer commit *antes* de entrenar.
- **Se registran métricas de train y val, no de test:** elegir mirando test es hacer trampa.

**Prueba.** Agrega una configuración a `CANDIDATES` en `model.py`, ejecuta
`uv run python -m hotel_mlops.train --only 9` (entrena las primeras 9) y búscala en la UI.

## 4. Model Registry (`register.py`)

```python
mv = mlflow.register_model("models:/<model_id>", "hotel-cancelacion-clf")   # nueva versión
client.set_registered_model_alias("hotel-cancelacion-clf", "production", mv.version)
```

- **Versión:** es inmutable, cada registro crea una nueva.
- **Alias:** es móvil, "promover" es moverlo. Reemplaza a los antiguos *stages* (Staging/Production), obsoletos desde MLflow 2.9.
- **Rollback:** `uv run python -m hotel_mlops.register --set-alias 1` y reiniciar los pods.

**Prueba.** Mueve el alias a 1, ejecuta `kubectl -n hotel-mlops rollout restart deploy/hotel-api`,
mira `/info` y vuelve a 2.

## 5. Servicio de inferencia (`services/api/app/main.py`)

- **FastAPI + Pydantic:** la clase `Booking` valida tipos, rangos y categorías. Un dato inválido da 422 antes de tocar el modelo.
- **Carga en segundo plano:** al arrancar, un hilo intenta cargar el modelo y reintenta cada 5 s. Mientras tanto, `/health` = 200 (vivo) y `/ready` = 503 (no listo).
- **Trazabilidad:** cada respuesta incluye `pod`, `model_version` y `run_id`.

Correrlo sin Docker:

```powershell
$env:MLFLOW_TRACKING_URI="http://localhost:5000"
uv run uvicorn app.main:app --app-dir services/api --port 8000
# http://localhost:8000/docs
```

## 6. Docker (`services/api/Dockerfile`)

| Línea | Para qué |
|---|---|
| `FROM python:3.12.13-slim-bookworm` | Base mínima con versión exacta (no `latest`) |
| `COPY requirements.txt` + `RUN pip install` | Capa de dependencias: se reutiliza si solo cambia el código |
| `COPY app/ app/` | El código, en una capa aparte |
| `useradd` + `USER 10001` | No correr como root |
| `HEALTHCHECK` | Docker sabe si está listo (Kubernetes usa sus propias probes) |
| `CMD uvicorn …` | Arranca sin pasos manuales |

```powershell
docker build -t hotel-api:1.0.0 services/api
docker run --rm -p 8000:8000 -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 hotel-api:1.0.0
docker logs <id> ; docker exec -it <id> sh
```

`host.docker.internal` es el nombre con el que un contenedor llega a la máquina anfitriona en
Docker Desktop. Así llegan los pods a MLflow.

## 7. Kubernetes (`k8s/`)

Orden lógico de los manifiestos:
1. `namespace.yaml`: aísla todo en `hotel-mlops`.
2. `api-configmap.yaml`: configuración (dónde está MLflow, qué alias usar).
3. `api-deployment.yaml`: 3 réplicas, probes, recursos, `preStop`, Downward API.
4. `api-service.yaml`: NodePort 30080 → puerto 8000 de los pods con `app: hotel-api`.
5. `kustomization.yaml`: permite aplicar todo con `kubectl apply -k k8s/`.

```powershell
kubectl -n hotel-mlops get pods -o wide            # qué pods hay y dónde
kubectl -n hotel-mlops describe pod <pod>          # eventos: por qué no arranca
kubectl -n hotel-mlops logs <pod>                  # salida del servicio
kubectl -n hotel-mlops get endpointslices          # qué IPs recibe el Service (solo pods listos)
kubectl -n hotel-mlops scale deploy/hotel-api --replicas=5
kubectl -n hotel-mlops rollout restart deploy/hotel-api
kubectl -n hotel-mlops delete pod <pod>
```

**Experimentos para entender** (cada uno se revierte solo o con `levantar.ps1`):
- **Apaga MLflow y reinicia los pods** (`docker compose stop`, luego `rollout restart`). Los pods nuevos quedan `0/1`: vivos pero no listos. Los viejos siguen atendiendo gracias a `maxUnavailable: 0`. Al volver MLflow (`docker compose start`), se ponen listos solos.
- **Escala a 0** y prueba `curl`: no hay endpoints. Escala a 3 de nuevo.
- **Haz 10 peticiones en una sola conexión** (`curl.exe url url url …`): todas van al mismo pod. Así se ve que el Service balancea por conexión.

## 8. Drift (`drift.py`, `concept.py`)

### KS a mano
Referencia `[1, 2, 3, 4]`, lote `[3, 4, 5, 6]`.

| x | F_ref | F_lote | diferencia |
|---|---|---|---|
| 2 | 0,50 | 0,00 | 0,50 |
| 3 | 0,75 | 0,25 | 0,50 |
| 4 | 1,00 | 0,50 | 0,50 |
| 5 | 1,00 | 0,75 | 0,25 |

D = 0,50: la mayor distancia vertical entre las dos curvas acumuladas.

### PSI a mano
Proporciones de referencia `[0,5; 0,3; 0,2]` y del lote `[0,3; 0,3; 0,4]`:
(0,3 − 0,5)·ln(0,3/0,5) + 0 + (0,4 − 0,2)·ln(0,4/0,2) = 0,102 + 0,139 = **0,24**.

### El umbral
- **Problema:** con 2.000 filas, el azar ya produce algún D o PSI distinto de 0. ¿Cuánto es normal?
- **Respuesta:** se simulan miles de lotes sanos y se mira hasta dónde llega el estadístico. Ese percentil es el umbral.
- **Bonferroni:** con 21 variables, cada una necesita un percentil más alto (99,76 %) para que el lote completo no dé falsas alarmas más del 5 % de las veces.

### Concept drift
1. Medir el ROC-AUC por lote cuando llegan las etiquetas.
2. Comparar contra lo **esperado fuera de tiempo** (backtest), no contra test.
3. Disparar la alarma solo si cae 3 lotes seguidos.
4. Reentrenar con los datos recientes.

### Para practicar
- Ejecuta `uv run python -m hotel_mlops.monitor` y abre `reports/drift/concept_drift.png`.
- Cambia `CONCEPT_START_BATCH` o `CONCEPT_STEP` en `scenarios.py` y observa cuándo salta la alarma.

## 9. Pruebas y CI

- `uv run pytest`: 24 pruebas en unos 20 s. No necesitan MLflow: entrenan un modelo chico en memoria.
- `.github/workflows/ci.yml` corre en cada push:
  - ruff (estilo);
  - verificación de que los `requirements.txt` coinciden con `uv.lock`;
  - pytest;
  - construcción de las dos imágenes;
  - comprobación de que la API arranca sin MLflow con `/ready` = 503.

## 10. Rehacerlo desde cero, a mano

1. `uv sync`
2. `docker compose up -d` → http://localhost:5000
3. `uv run python -m hotel_mlops.data`
4. `git commit` (para que los runs queden ligados a un commit)
5. `uv run python -m hotel_mlops.train`
6. `uv run python -m hotel_mlops.register --family logreg` y luego `uv run python -m hotel_mlops.register`
7. `uv run python -m hotel_mlops.monitor --register-challenger`
8. `docker build -t hotel-api:1.0.0 services/api` y `docker build -t hotel-ui:1.0.1 services/ui`
9. `kubectl apply -k k8s/` y `kubectl -n hotel-mlops rollout status deploy/hotel-api`
10. `curl.exe http://localhost:30080/info`
11. `uv run pytest`

## 11. Errores reales que aparecieron (y qué enseñan)

| Problema | Causa | Solución | Lección |
|---|---|---|---|
| `uv add` falla: disco lleno | D: sin espacio (~1 GB por entorno) | Liberar espacio | Revisar espacio antes de crear entornos |
| `UnicodeEncodeError` al terminar un run | La consola de Windows (cp1252) no imprime los emojis de MLflow | Forzar UTF-8 en `hotel_mlops/__init__.py` | Probar en el sistema real, no solo en Linux |
| `Untrusted types found` al guardar el modelo | MLflow 3 usa skops y exige declarar tipos | `SKOPS_TRUSTED_TYPES` | Formatos seguros > pickle; declarar es explícito |
| Aviso `runs:/…/model has no artifacts` | En MLflow 3 el modelo es una entidad propia (LoggedModel) | Registrar con `models:/<model_id>` | Leer las notas de versión mayor |
| MLflow usa 2,4 GB | 4 workers + ejecutor de jobs GenAI | `--workers 2`, `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` | Medir recursos (`docker stats`) |
| Test con ROC-AUC 0,93 "demasiado bueno" | Reservas duplicadas en train y test | Partición por grupos | Desconfiar de métricas altas; buscar fugas |
| 9/30 lotes sanos en rojo | La calibración muestreaba filas, pero los datos llegan en grupos | Muestrear grupos completos | La simulación debe imitar cómo llegan los datos |
| Todo 2017 en rojo | Lotes de 2 semanas contra 18 meses mezclados (estacionalidad) | Referencia del mismo mes | Comparar peras con peras |
| Alarma permanente de concept drift | Referencia = test del mismo periodo (optimista) | Umbral por backtest fuera de tiempo | La métrica de producción se compara con lo esperable en producción |
| El concept drift simulado no bajaba el AUC | Se cambiaban etiquetas en un segmento ya clasificado como riesgoso | Invertir la relación en el segmento | ROC-AUC mide orden, no calibración |
| `Start-Transcript` no guardaba la salida de kubectl | Limitación de PowerShell 5.1 | Registro propio en `demo_k8s.ps1` | Verificar que la evidencia contiene lo esperado |
| `NativeCommandError` con salida normal de uv | PS 5.1 trata stderr como error si `ErrorAction=Stop` | Decidir por `$LASTEXITCODE` | stderr ≠ error |
| `.ps1 cannot be loaded` | Política de ejecución de Windows | `powershell -ExecutionPolicy Bypass -File …` | Documentar el comando exacto |

## 12. Ejercicios sugeridos

1. Agrega una variable nueva (por ejemplo `arrival_date_week_number`). Pasos: `config.py`, el `Booking` de la API, reentrenar y registrar. ¿Qué prueba de `test_consistency.py` falla si olvidas la API?
2. Cambia el umbral de decisión a 0,4 en el ConfigMap, aplica y reinicia. ¿Qué pasa con `will_cancel` sin reconstruir nada?
3. Agrega un HorizontalPodAutoscaler para `hotel-api` (mín. 3, máx. 6, CPU 70 %).
4. Inyecta otro data drift (por ejemplo, todo `Resort Hotel`) y comprueba qué variables se marcan.
5. Calcula a mano el PSI de `hotel` entre train y el lote de agosto 2017.
