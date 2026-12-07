<#
Levanta lo ya construido, SIN reentrenar (p. ej. tras reiniciar el equipo o antes de la defensa):
MLflow (con sus datos), despliegue en Kubernetes y recarga del modelo por alias.

Uso (desde la raiz del repo):  .\scripts\levantar.ps1
#>
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Invoke-Step([string]$name, [scriptblock]$cmd) {
    Write-Host "`n>>> $name" -ForegroundColor Cyan
    $ErrorActionPreference = "Continue"
    & $cmd
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($code -ne 0) { throw "Fallo el paso: $name (codigo $code)" }
}

Invoke-Step "Kubernetes disponible" { kubectl get nodes }
Invoke-Step "Servidor MLflow" { docker compose up -d }
$ok = $false
for ($i = 0; $i -lt 40 -and -not $ok; $i++) {
    $ok = (docker inspect -f "{{.State.Health.Status}}" hotel-mlflow) -eq "healthy"
    if (-not $ok) { Start-Sleep -Seconds 3 }
}
if (-not $ok) { throw "MLflow no quedo saludable" }
Invoke-Step "Imagenes presentes" { docker image inspect hotel-api:1.0.0 hotel-ui:1.0.1 --format "{{.RepoTags}}" }
Invoke-Step "Despliegue" { kubectl apply -k k8s/ }
Invoke-Step "Recargar modelo" { kubectl -n hotel-mlops rollout restart deployment hotel-api }
Invoke-Step "Esperar replicas" { kubectl -n hotel-mlops rollout status deployment hotel-api --timeout=300s }
Invoke-Step "Esperar UI" { kubectl -n hotel-mlops rollout status deployment hotel-ui --timeout=180s }
kubectl -n hotel-mlops get pods
Invoke-RestMethod http://localhost:30080/info -DisableKeepAlive | Format-List pod, model_version, run_id
Write-Host "MLflow: http://localhost:5000 | API: http://localhost:30080/docs | UI: http://localhost:30085" -ForegroundColor Green
