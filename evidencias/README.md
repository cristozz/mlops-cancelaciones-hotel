# Evidencias

| Requisito | Evidencia |
|---|---|
| ≥ 3 réplicas en `Running` | `k8s/*_replicas.txt` |
| Balanceo entre réplicas | `k8s/*_balanceo.txt` (30 peticiones repartidas en 3 pods + contraste keep-alive) |
| Autorreparación sin cortar el servicio | `k8s/*_autorreparacion.txt` (pod borrado; 120/120 peticiones OK, con hora y pod de cada una) |
| Escalado | `k8s/*_escalado.txt` (3 → 5 → 3) |
| Cambio de versión por alias (rollback y vuelta) | `k8s/*_actualizacion.txt` (v2 → v1 y v1 → v2) |
| Runs comparables en MLflow | `../reports/runs_experimento.csv` (exportado del servidor, ordenado por `val_roc_auc`) |
| Versiones y alias del registro | `../reports/registry_state.json` |
| Data drift (verde / rojo / 2017) | `../reports/drift/data_drift_*.csv`, `data_drift_2017_mensual.png`, `umbrales.json` |
| Concept drift (gráfica temporal, alarma, reentreno) | `../reports/drift/concept_drift.png`, `concept_drift_lotes.csv`, `resumen.json` |
| Capturas de las interfaces | `../informe/capturas/` (ver GUIA_DEFENSA §5) |

Los archivos de `k8s/` se generan con `scripts/demo_k8s.ps1`. Cada uno empieza con la fecha, el
contexto de Kubernetes y el commit con el que se ejecutó.
