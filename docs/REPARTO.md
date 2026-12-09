# Reparto del trabajo

Trabajo **individual**: todos los componentes los construyó un único integrante.

| Componente | Integrante | Evidencia (commits / archivos) |
|---|---|---|
| Datos, limpieza y partición por grupos | Christofer Toledo Luna | `src/hotel_mlops/data.py`, `config.py` |
| Entrenamiento y seguimiento en MLflow | Christofer Toledo Luna | `src/hotel_mlops/train.py`, `model.py`, `docker-compose.yml` |
| Registro, versiones y alias | Christofer Toledo Luna | `src/hotel_mlops/register.py` |
| Servicio de inferencia y Dockerfile | Christofer Toledo Luna | `services/api/` |
| Despliegue en Kubernetes y demos | Christofer Toledo Luna | `k8s/`, `scripts/demo_k8s.ps1`, `evidencias/k8s/` |
| Data drift y concept drift | Christofer Toledo Luna | `src/hotel_mlops/drift.py`, `concept.py`, `scenarios.py`, `monitor.py` |
| Pruebas automatizadas y CI | Christofer Toledo Luna | `tests/`, `.github/workflows/ci.yml` |
| Interfaz (extra) | Christofer Toledo Luna | `services/ui/` |
| Exploración de datos | Christofer Toledo Luna | `notebooks/01_exploracion.ipynb` |
| Documentación, informe y presentación | Christofer Toledo Luna | `README.md`, `docs/`, `informe/`, `presentacion/` |

El historial de commits sigue el orden de las fases (`git log --oneline`).
