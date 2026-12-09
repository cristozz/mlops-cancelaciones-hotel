# Predicción de cancelaciones hoteleras: MLOps de punta a punta

Modelo que estima la probabilidad de que una reserva de hotel se cancele, llevado desde el
entrenamiento hasta un servicio en Kubernetes con 3 réplicas, trazable en MLflow y vigilado
con pruebas de *data drift* y *concept drift*.

Proyecto final del Módulo 14 (trabajo individual). El foco es la ingeniería alrededor del
modelo, no su exactitud.

| Pieza | Tecnología | Dónde |
|---|---|---|
| Experimentos, registro y versiones | MLflow 3.18 (servidor en Docker) | `src/hotel_mlops/train.py`, `register.py`, `docker-compose.yml` |
| Servicio de inferencia | FastAPI en contenedor propio | `services/api/` |
| Despliegue con réplicas | Kubernetes (Docker Desktop) | `k8s/` |
| Data drift y concept drift | KS, PSI, ROC-AUC por lote + pytest | `src/hotel_mlops/drift.py`, `concept.py`, `monitor.py`, `tests/` |
| Interfaz (extra) | Streamlit dentro del clúster | `services/ui/` |
| Integración continua | GitHub Actions | `.github/workflows/ci.yml` |

## Arquitectura

```mermaid
flowchart LR
    subgraph host["Máquina local"]
        T["train.py / register.py / monitor.py<br/>(uv, Python 3.12)"]
        M[("MLflow server :5000<br/>runs + Model Registry<br/>SQLite + artefactos")]
        T -- "runs, métricas, modelos" --> M
    end
    subgraph k8s["Kubernetes · namespace hotel-mlops"]
        S{{"Service hotel-api<br/>NodePort 30080"}}
        P1["pod api #1"]
        P2["pod api #2"]
        P3["pod api #3"]
        U["pod UI Streamlit<br/>NodePort 30085"]
        S --> P1 & P2 & P3
        U -- "DNS interno" --> S
    end
    P1 & P2 & P3 -- "al arrancar: models:/hotel-cancelacion-clf@production" --> M
    C(["cliente / curl"]) --> S
    B(["navegador"]) --> U
```

La imagen de la API no contiene el modelo. Cada pod, al arrancar, resuelve el alias
`production` en el Model Registry, descarga esa versión y responde con el nombre del pod,
la versión y el `run_id` de origen. Para cambiar de modelo se mueve el alias y se reinician
los pods (`kubectl rollout restart`), sin reconstruir la imagen.

Qué se construye, cuándo y dónde (MLflow con Compose; API y UI con su Dockerfile; despliegue con
`kubectl`): [ARQUITECTURA.md §2](docs/ARQUITECTURA.md#2-qué-se-construye-cuándo-y-dónde).

## Requisitos

- Windows con **Docker Desktop** y su Kubernetes activado (contexto `docker-desktop`), con unos 6 GB de RAM asignados.
- **uv** ≥ 0.11 (instala Python 3.12 y las dependencias exactas de `uv.lock`).
- Puertos libres: 5000 (MLflow), 30080 (API) y 30085 (UI).

## Reproducir todo

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\pipeline.ps1 -Reset
```

Unos 6 minutos. (`-ExecutionPolicy Bypass` solo afecta a ese proceso: Windows bloquea los
`.ps1` por defecto.) Para volver a levantar lo ya construido sin reentrenar, por ejemplo tras
reiniciar el equipo: `powershell -ExecutionPolicy Bypass -File .\scripts\levantar.ps1`.

`pipeline.ps1` ejecuta, en orden, los pasos de la siguiente tabla; cada uno se puede correr por separado:

| Paso | Comando |
|---|---|
| Dependencias | `uv sync --frozen` |
| Servidor MLflow | `docker compose up -d` (UI en http://localhost:5000) |
| Datos (SHA-256 verificado) | `uv run python -m hotel_mlops.data` |
| 8 runs de entrenamiento | `uv run python -m hotel_mlops.train` |
| v1 = mejor modelo lineal | `uv run python -m hotel_mlops.register --family logreg` |
| v2 = mejor modelo → `production` | `uv run python -m hotel_mlops.register` |
| Drift + v3 `challenger` | `uv run python -m hotel_mlops.monitor --register-challenger` |
| Imágenes | `docker build -t hotel-api:1.0.0 services/api` · `docker build -t hotel-ui:1.0.1 services/ui` |
| Despliegue | `kubectl apply -k k8s/` · `kubectl -n hotel-mlops rollout restart deploy/hotel-api` |
| Pruebas | `uv run pytest` |

Probar el servicio:

```powershell
curl.exe http://localhost:30080/info
curl.exe -X POST http://localhost:30080/predict -H "Content-Type: application/json" -d "@examples/reservas.json"
```

Documentación interactiva de la API: http://localhost:30080/docs · UI: http://localhost:30085

## Demostraciones de Kubernetes

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\demo_k8s.ps1 -Demo todo
powershell -ExecutionPolicy Bypass -File .\scripts\demo_k8s.ps1 -Demo actualizacion -Version 1
```

La primera ejecuta réplicas, balanceo, autorreparación y escalado. La segunda hace un rollback
(`production` → v1 y recarga de los pods); con `-Version 2` se vuelve al modelo actual.

Cada demo guarda su salida en `evidencias/k8s/`.

## Resultados

| | Resultado |
|---|---|
| Modelo en producción | `hotel-cancelacion-clf` **v2** (HistGradientBoosting), run `57ab235c4d6c445a8c7d34308393d9d6` |
| ROC-AUC validación / test | 0,9065 / 0,9037 (partición por grupos, sin fuga de duplicados) |
| ROC-AUC esperado fuera de tiempo | 0,816 ± 0,031 (backtest jul–dic 2016) |
| Réplicas / balanceo | 3 pods `Running`; peticiones repartidas entre los 3 |
| Autorreparación | Pod borrado con tráfico en curso: 120/120 peticiones OK en 2 de 3 ejecuciones; en la otra, 2 *timeouts* al inicio (ver `evidencias/README.md`) |
| Data drift | Lote sano: verde. Lote con deriva inyectada: rojo en las 3 variables alteradas |
| Concept drift simulado | Alarma 3 lotes después de iniciado el cambio; reentrenar recupera ROC-AUC de 0,61 a 0,78 |

El detalle está en [docs/ARQUITECTURA.md](docs/ARQUITECTURA.md) y [docs/DRIFT.md](docs/DRIFT.md).

## Estructura

```
├── src/hotel_mlops/      config, datos, modelo, entrenamiento, registro, drift, monitoreo
├── services/api/         servicio FastAPI + Dockerfile + requirements.txt
├── services/ui/          interfaz Streamlit + Dockerfile + requirements.txt
├── k8s/                  manifiestos (kubectl apply -k k8s/)
├── tests/                pytest: datos, data drift, concept drift, API, consistencia
├── scripts/              pipeline.ps1 (desde cero), levantar.ps1 (sin reentrenar), demo_k8s.ps1
├── reports/              salidas generadas: registro, runs, drift (csv, png, json)
├── evidencias/           registros de terminal de las demos
├── docs/                 arquitectura, drift, guía de defensa, guía de aprendizaje, reparto
├── notebooks/            exploración inicial de los datos (con salidas guardadas)
├── presentacion/         presentación de 8 diapositivas (html → pdf con Edge)
├── informe/              informe del proyecto (md, docx, pdf)
└── examples/             peticiones de ejemplo
```

## Documentación

- [01_exploracion.ipynb](notebooks/01_exploracion.ipynb): exploración inicial; cada hallazgo termina en una decisión.
- [ARQUITECTURA.md](docs/ARQUITECTURA.md): componentes, qué se construye y cuándo, decisiones y trazabilidad.
- [RECORRIDO_CODIGO.md](docs/RECORRIDO_CODIGO.md): Compose, Dockerfile, manifiestos y código explicados línea por línea.
- [DRIFT.md](docs/DRIFT.md): pruebas de data y concept drift, umbrales, resultados y retraso de etiquetas.
- [GUIA_DEFENSA.md](docs/GUIA_DEFENSA.md): guion de la demo en vivo y preguntas probables.
- [GUIA_APRENDIZAJE.md](docs/GUIA_APRENDIZAJE.md): el flujo completo explicado para rehacerlo desde cero.
- [REPARTO.md](docs/REPARTO.md): reparto del trabajo.
- [presentacion.pdf](presentacion/presentacion.pdf): 8 diapositivas (se regenera con `scripts/presentacion.ps1`).

## Datos

*Hotel Booking Demand* (Antonio, Almeida y Nunes, 2019, *Data in Brief* 22:41-49, licencia CC BY 4.0).
119.390 reservas de dos hoteles de Portugal (julio 2015 – agosto 2017). El archivo se descarga
de la copia publicada por TidyTuesday y se verifica por SHA-256; no se versiona en el repositorio.
