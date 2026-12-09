<#
Arma el comprimido de entrega: documentacion, informe y evidencias.
Uso (desde la raiz del repo):  powershell -ExecutionPolicy Bypass -File .\scripts\empaquetar.ps1
Salida: entrega\mlops-cancelaciones-hotel_entrega.zip
#>
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$stage = Join-Path $root "entrega\mlops-cancelaciones-hotel"
if (Test-Path (Join-Path $root "entrega")) { Remove-Item (Join-Path $root "entrega") -Recurse -Force }
New-Item -ItemType Directory -Force $stage | Out-Null

Copy-Item README.md $stage
foreach ($dir in @("docs", "informe", "evidencias", "reports", "notebooks", "presentacion")) {
    Copy-Item $dir (Join-Path $stage $dir) -Recurse
}
$commit = git rev-parse --short HEAD
"Repositorio: $(git remote get-url origin 2>$null)`r`nCommit: $commit`r`nGenerado: $(Get-Date -Format 'yyyy-MM-dd HH:mm')" |
    Out-File (Join-Path $stage "VERSION.txt") -Encoding utf8

$zip = Join-Path $root "entrega\mlops-cancelaciones-hotel_entrega.zip"
Compress-Archive -Path $stage -DestinationPath $zip
Remove-Item $stage -Recurse -Force
Write-Host "Comprimido: $zip ($([math]::Round((Get-Item $zip).Length / 1MB, 1)) MB)" -ForegroundColor Green
