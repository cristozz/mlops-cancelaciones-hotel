<#
Guarda la imagen del portapapeles como PNG en informe\capturas\<Nombre>.png
(el generador del informe solo acepta PNG).

Uso:
  1. Win+Shift+S y seleccionar la zona (queda copiada en el portapapeles)
  2. powershell -ExecutionPolicy Bypass -File .\scripts\guardar_captura.ps1 01_mlflow_runs
#>
param([Parameter(Mandatory = $true)][string]$Nombre)

Add-Type -AssemblyName System.Windows.Forms, System.Drawing
$img = [System.Windows.Forms.Clipboard]::GetImage()
if (-not $img) {
    Write-Host "No hay una imagen en el portapapeles. Primero Win+Shift+S y seleccionar la zona." -ForegroundColor Red
    exit 1
}
$dir = Join-Path (Split-Path -Parent $PSScriptRoot) "informe\capturas"
New-Item -ItemType Directory -Force $dir | Out-Null
$file = Join-Path $dir ($Nombre -replace '\.png$', '')
$file = "$file.png"
$img.Save($file, [System.Drawing.Imaging.ImageFormat]::Png)
Write-Host "Guardada: $file ($($img.Width)x$($img.Height) px)" -ForegroundColor Green
