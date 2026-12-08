# Evidencias

| Requisito | Evidencia |
|---|---|
| ≥ 3 réplicas en `Running` | `k8s/*_replicas.txt` |
| Balanceo entre réplicas | `k8s/*_balanceo.txt` (30 peticiones repartidas en 3 pods + contraste keep-alive) |
| Autorreparación sin cortar el servicio | `k8s/*_autorreparacion.txt`: 3 ejecuciones con la hora y el pod de cada petición. Dos con 120/120 OK; la de las 19:57, 118/120 (ver nota) |
| Escalado | `k8s/*_escalado.txt` (3 → 5 → 3) |
| Cambio de versión por alias (rollback y vuelta) | `k8s/*_actualizacion.txt` (v2 → v1 y v1 → v2) |
| Runs comparables en MLflow | `../reports/runs_experimento.csv` (exportado del servidor, ordenado por `val_roc_auc`) |
| Versiones y alias del registro | `../reports/registry_state.json` |
| Data drift (verde / rojo / 2017) | `../reports/drift/data_drift_*.csv`, `data_drift_2017_mensual.png`, `umbrales.json` |
| Concept drift (gráfica temporal, alarma, reentreno) | `../reports/drift/concept_drift.png`, `concept_drift_lotes.csv`, `resumen.json` |
| Capturas de las interfaces | `../informe/capturas/` (ver GUIA_DEFENSA §5) |

Los archivos de `k8s/` se generan con `scripts/demo_k8s.ps1`. Cada uno empieza con la fecha, el
contexto de Kubernetes y el commit con el que se ejecutó.

**Nota sobre la ejecución de las 19:57.** Hubo 2 *timeouts* (el cliente espera como máximo 3 s) a las 19:57:29 y
19:57:32. Esa corrida no registraba la hora del borrado; por la estructura del script ocurre unos 4 s después de
iniciar la demo (≈ 19:57:31), así que el primer *timeout* empezó antes del borrado. La causa más probable es
una demora momentánea del NodePort de Docker Desktop tras la demo de balanceo. Las dos repeticiones, que ya registran
la hora exacta del borrado, dieron 120/120. En producción, el cliente reintentaría las peticiones fallidas.
