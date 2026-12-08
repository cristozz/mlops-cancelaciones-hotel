<#
Demostraciones de la Fase 3 (Kubernetes). Cada demo guarda su salida en evidencias/k8s/.

Uso (desde la raiz del repo):
  .\scripts\demo_k8s.ps1 -Demo replicas
  .\scripts\demo_k8s.ps1 -Demo balanceo
  .\scripts\demo_k8s.ps1 -Demo autorreparacion
  .\scripts\demo_k8s.ps1 -Demo escalado
  .\scripts\demo_k8s.ps1 -Demo actualizacion                # rollout restart sin cortes
  .\scripts\demo_k8s.ps1 -Demo actualizacion -Version 1     # mueve 'production' a v1 (rollback) y recarga
  .\scripts\demo_k8s.ps1 -Demo todo

Nota: el script evita tildes a proposito (PowerShell 5.1 lee los .ps1 sin BOM como ANSI).
#>
param(
    [ValidateSet("replicas", "balanceo", "autorreparacion", "escalado", "actualizacion", "todo")]
    [string]$Demo = "todo",
    [string]$Url = "http://localhost:30080",
    [int]$Peticiones = 30,
    [string]$Version = ""
)

$ErrorActionPreference = "Stop"
$Ns = "hotel-mlops"
$Root = Split-Path -Parent $PSScriptRoot
$OutDir = Join-Path $Root "evidencias\k8s"
New-Item -ItemType Directory -Force $OutDir | Out-Null

$script:Buffer = New-Object System.Collections.Generic.List[string]

# Escribe en consola y acumula para el archivo de evidencia (Start-Transcript de PS 5.1 no
# captura la salida de ejecutables como kubectl, por eso se registra explicitamente).
# El archivo se escribe una sola vez al final de cada demo.
function Log([string]$text) {
    Write-Host $text
    $script:Buffer.Add($text)
}
function Write-Title($text) { Log ""; Log "=== $text ===" }
# Muestra el comando (como en una terminal) y registra su salida.
function Run([string]$cmd) {
    Log "PS> $cmd"
    # En PS 5.1, stderr redirigido de un ejecutable se vuelve error terminante con "Stop".
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    $out = Invoke-Expression $cmd 2>&1 | ForEach-Object { "$_" } | Out-String -Width 200
    $ErrorActionPreference = $prev
    Log $out.TrimEnd()
}

function Get-PodCount([int]$n) {
    # Una conexion NUEVA por peticion (-DisableKeepAlive): kube-proxy balancea por conexion,
    # asi que reutilizar la conexion haria que todas las peticiones caigan en el mismo pod.
    $pods = for ($i = 1; $i -le $n; $i++) {
        (Invoke-RestMethod -Uri "$Url/info" -DisableKeepAlive -TimeoutSec 5).pod
    }
    Log ($pods | Group-Object | Sort-Object Name | Format-Table Count, Name -AutoSize | Out-String).TrimEnd()
}

function Show-Replicas {
    Write-Title "1. Replicas en estado Running"
    Run "kubectl -n $Ns get deployment hotel-api"
    Run "kubectl -n $Ns get pods -l app=hotel-api -o wide"
    Write-Title "Endpoints del Service (pods listos que reciben trafico)"
    Run "kubectl -n $Ns get endpointslices -l kubernetes.io/service-name=hotel-api"
}

function Show-Balanceo {
    Write-Title "2. Balanceo: $Peticiones peticiones a $Url/info (conexion nueva cada una)"
    Get-PodCount $Peticiones
    Write-Title "Contraste: 10 peticiones reutilizando UNA conexion (keep-alive)"
    $urls = @(1..10 | ForEach-Object { "$Url/info" })
    $out = & curl.exe -s @urls
    Log (($out -join "") -split "}{" | ForEach-Object { ($_ -replace '.*"pod":"([^"]+)".*', '$1') } |
        Group-Object | Format-Table Count, Name -AutoSize | Out-String).TrimEnd()
    Log "Con keep-alive todas van al mismo pod: el balanceo de un Service es por conexion, no por peticion."
}

function Show-Autorreparacion {
    Write-Title "3. Autorreparacion: borrar un pod mientras se envian peticiones"
    $body = Get-Content (Join-Path $Root "examples\reservas.json") -Raw
    $job = Start-Job -ArgumentList $Url, $body -ScriptBlock {
        param($u, $b)
        for ($i = 0; $i -lt 120; $i++) {
            $t = (Get-Date).ToString("HH:mm:ss.fff")
            try {
                $r = Invoke-RestMethod -Uri "$u/predict" -Method Post -Body $b -ContentType "application/json" -DisableKeepAlive -TimeoutSec 3
                "$t OK    $($r.pod)"
            } catch {
                "$t ERROR $($_.Exception.Message)"
            }
            Start-Sleep -Milliseconds 200
        }
    }
    Start-Sleep -Seconds 3
    $victim = (kubectl -n $Ns get pods -l app=hotel-api -o jsonpath="{.items[0].metadata.name}")
    Log "Pods antes:"; Run "kubectl -n $Ns get pods -l app=hotel-api"
    Log ("Hora del borrado: " + (Get-Date).ToString("HH:mm:ss.fff"))
    Run "kubectl -n $Ns delete pod $victim --wait=false"
    for ($k = 0; $k -lt 6; $k++) {
        Start-Sleep -Seconds 4
        Log "`n[+$((($k + 1) * 4))s]"; Run "kubectl -n $Ns get pods -l app=hotel-api"
    }
    $lines = Receive-Job -Job $job -Wait -AutoRemoveJob
    $ok = @($lines | Where-Object { $_ -match " OK " }).Count
    $err = @($lines | Where-Object { $_ -match " ERROR " }).Count
    Write-Title "Peticiones durante la prueba: $($lines.Count) | OK: $ok | errores: $err"
    Log "Registro completo de peticiones (hora, resultado, pod que respondio):"
    $lines | ForEach-Object { Log $_ }
    Log "`nPods que respondieron:"
    Log ($lines | Where-Object { $_ -match " OK " } | ForEach-Object { ($_ -split "\s+")[2] } | Group-Object |
        Format-Table Count, Name -AutoSize | Out-String).TrimEnd()
}

function Show-Escalado {
    Write-Title "4. Escalado 3 -> 5 replicas"
    Run "kubectl -n $Ns scale deployment hotel-api --replicas=5"
    Run "kubectl -n $Ns rollout status deployment hotel-api --timeout=180s"
    Start-Sleep -Seconds 5   # margen para que kube-proxy incorpore los nuevos endpoints
    Run "kubectl -n $Ns get pods -l app=hotel-api"
    Log "Distribucion con 5 replicas:"; Get-PodCount ($Peticiones + 20)
    Write-Title "Escalado 5 -> 3 replicas"
    Run "kubectl -n $Ns scale deployment hotel-api --replicas=3"
    Start-Sleep -Seconds 12
    Run "kubectl -n $Ns get pods -l app=hotel-api"
    Run "kubectl -n $Ns get deployment hotel-api"
}

function Show-Actualizacion {
    Write-Title "5. Rollout restart: los pods nuevos vuelven a resolver el alias del registro"
    if ($Version) {
        Run "uv run python -m hotel_mlops.register --set-alias $Version"
    }
    Log "Version servida antes:"
    Log (Invoke-RestMethod "$Url/info" -DisableKeepAlive | Format-List pod, model_version, run_id | Out-String).TrimEnd()
    Run "kubectl -n $Ns rollout restart deployment hotel-api"
    Run "kubectl -n $Ns rollout status deployment hotel-api --timeout=240s"
    Start-Sleep -Seconds 5
    Log "Version servida despues:"; Get-PodCount 10
    Log (Invoke-RestMethod "$Url/info" -DisableKeepAlive | Format-List pod, model_version, run_id, loaded_at | Out-String).TrimEnd()
}

$demos = if ($Demo -eq "todo") { @("replicas", "balanceo", "autorreparacion", "escalado") } else { @($Demo) }
foreach ($d in $demos) {
    $file = Join-Path $OutDir ("{0}_{1}.txt" -f (Get-Date -Format "yyyyMMdd-HHmmss"), $d)
    $script:Buffer.Clear()
    Log "# Demo: $d | fecha: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') | contexto: $(kubectl config current-context) | commit: $(git -C $Root rev-parse --short HEAD)"
    switch ($d) {
        "replicas" { Show-Replicas }
        "balanceo" { Show-Balanceo }
        "autorreparacion" { Show-Autorreparacion }
        "escalado" { Show-Escalado }
        "actualizacion" { Show-Actualizacion }
    }
    $script:Buffer | Out-File -FilePath $file -Encoding utf8
    Write-Host "Evidencia guardada en $file" -ForegroundColor Green
}
