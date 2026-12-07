<#
Reproduce el proyecto completo desde cero, en orden:
  1. dependencias (uv)          2. servidor MLflow (docker compose)
  3. datos (SHA-256)            4. 8 runs de entrenamiento
  5. registro v1 (baseline) y v2 (mejor) con alias production
  6. monitoreo de drift (+ v3 challenger)
  7. imagenes Docker            8. despliegue en Kubernetes y prueba de humo

Uso (desde la raiz del repo):
  .\scripts\pipeline.ps1 -Reset     # borra el volumen de MLflow y parte de cero
  .\scripts\pipeline.ps1            # solo si MLflow esta vacio (si no, se detiene para no duplicar)
Para levantar lo ya construido sin reentrenar: .\scripts\levantar.ps1
#>
param([switch]$Reset)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Invoke-Step([string]$name, [scriptblock]$cmd) {
    Write-Host "`n>>> $name" -ForegroundColor Cyan
    # uv, docker y MLflow escriben progreso en stderr: no es error. Se decide por el codigo de salida.
    $ErrorActionPreference = "Continue"
    & $cmd
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($code -ne 0) { throw "Fallo el paso: $name (codigo $code)" }
}

Invoke-Step "1. Dependencias" { uv sync --frozen }

if ($Reset) { Invoke-Step "2a. Borrar estado de MLflow" { docker compose down -v } }
Invoke-Step "2. Servidor MLflow" { docker compose up -d }
$ok = $false
for ($i = 0; $i -lt 40 -and -not $ok; $i++) {
    $ok = (docker inspect -f "{{.State.Health.Status}}" hotel-mlflow) -eq "healthy"
    if (-not $ok) { Start-Sleep -Seconds 3 }
}
if (-not $ok) { throw "MLflow no quedo saludable" }

if (-not $Reset) {
    # Sin -Reset y con runs previos se duplicarian runs y versiones del registro.
    $prev = $null
    try { $prev = Invoke-RestMethod "http://localhost:5000/api/2.0/mlflow/experiments/get-by-name?experiment_name=hotel-cancelacion" } catch { }
    if ($prev) {
        throw "MLflow ya tiene el experimento. Use -Reset para reconstruir desde cero, o .\scripts\levantar.ps1 para solo levantar lo existente."
    }
}

Invoke-Step "3. Datos" { uv run python -m hotel_mlops.data }
Invoke-Step "4. Entrenamiento (8 runs)" { uv run python -m hotel_mlops.train }
Invoke-Step "5a. Registro v1: baseline lineal" { uv run python -m hotel_mlops.register --family logreg }
Invoke-Step "5b. Registro v2: mejor modelo -> production" { uv run python -m hotel_mlops.register }
Invoke-Step "6. Monitoreo de drift + challenger" { uv run python -m hotel_mlops.monitor --register-challenger }
Invoke-Step "7a. Imagen API" { docker build -t hotel-api:1.0.0 services/api }
Invoke-Step "7b. Imagen UI" { docker build -t hotel-ui:1.0.1 services/ui }
Invoke-Step "8a. Despliegue" { kubectl apply -k k8s/ }
Invoke-Step "8b. Recargar modelo (los pods resuelven el alias al arrancar)" { kubectl -n hotel-mlops rollout restart deployment hotel-api }
Invoke-Step "8c. Esperar replicas" { kubectl -n hotel-mlops rollout status deployment hotel-api --timeout=300s }
Invoke-Step "8d. Esperar UI" { kubectl -n hotel-mlops rollout status deployment hotel-ui --timeout=180s }

Write-Host "`n>>> Prueba de humo" -ForegroundColor Cyan
Invoke-RestMethod http://localhost:30080/info -DisableKeepAlive | Format-List pod, model_version, run_id
Write-Host "MLflow: http://localhost:5000 | API: http://localhost:30080/docs | UI: http://localhost:30085" -ForegroundColor Green
