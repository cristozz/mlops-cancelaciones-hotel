<#
Convierte presentacion\presentacion.html en presentacion\presentacion.pdf con Microsoft Edge
(modo headless). No requiere Office ni instalar nada.

Uso (desde la raiz del repo):  powershell -ExecutionPolicy Bypass -File .\scripts\presentacion.ps1
#>
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$html = Join-Path $root "presentacion\presentacion.html"
$pdf = Join-Path $root "presentacion\presentacion.pdf"

$edge = @(
    "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
    "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $edge) { throw "No se encontro Microsoft Edge." }

$url = "file:///" + ($html -replace "\\", "/")
$profileDir = Join-Path $env:TEMP "edge-pdf-presentacion"
if (Test-Path $pdf) { Remove-Item $pdf }
# Edge escribe avisos en stderr; en PS 5.1 eso es error con "Stop". Se decide por el archivo generado.
$ErrorActionPreference = "Continue"
& $edge --headless --disable-gpu --no-pdf-header-footer --print-to-pdf-no-header `
    "--user-data-dir=$profileDir" "--print-to-pdf=$pdf" $url 2>&1 | Out-Null
$ErrorActionPreference = "Stop"
for ($i = 0; $i -lt 20 -and -not (Test-Path $pdf); $i++) { Start-Sleep -Milliseconds 500 }
if (-not (Test-Path $pdf)) { throw "Edge no genero el PDF." }
Write-Host "PDF: $pdf ($([math]::Round((Get-Item $pdf).Length / 1MB, 1)) MB)" -ForegroundColor Green
