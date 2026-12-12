# Cierra la app de All-In Vision y vuelve a dejar el puerto 7860 solo para este equipo.
# Uso (en PowerShell, desde la carpeta del repo):  powershell -ExecutionPolicy Bypass -File demo_fin.ps1
Set-Location $PSScriptRoot

# 1. Parar la app dentro del contenedor (busca el proceso de src/app.py y lo termina)
$parar = "import os, signal`nfor p in os.listdir('/proc'):`n    if p.isdigit():`n        try: c = open(f'/proc/{p}/cmdline', 'rb').read()`n        except OSError: continue`n        if b'src/app.py' in c: os.kill(int(p), signal.SIGTERM)"
docker compose exec -T jupyter python -c $parar

# 2. Recrear los contenedores sin APP_HOST: el puerto vuelve a 127.0.0.1 (nadie de la red puede entrar)
$env:APP_HOST = $null
# Al cambiar el puerto, Docker a veces tarda en soltar el anterior: se reintenta unas veces
$ok = $false
for ($i = 0; $i -lt 4 -and -not $ok; $i++) {
    if ($i -gt 0) { Start-Sleep -Seconds 3 }
    docker compose up -d
    $ok = $LASTEXITCODE -eq 0
}
if (-not $ok) { Write-Host "No se pudieron recrear los contenedores: ejecuta 'docker compose up -d'." -ForegroundColor Yellow; exit 1 }

docker compose ps --format "{{.Service}} {{.Ports}}"
Write-Host "App cerrada. El puerto 7860 vuelve a estar solo en este equipo." -ForegroundColor Green
