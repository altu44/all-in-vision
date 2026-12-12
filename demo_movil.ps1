# Arranca la app de All-In Vision para usarla desde el móvil y enseña la dirección que hay que abrir.
# Uso (en PowerShell, desde la carpeta del repo):  powershell -ExecutionPolicy Bypass -File demo_movil.ps1
# Al acabar la demo:                                powershell -ExecutionPolicy Bypass -File demo_fin.ps1
Set-Location $PSScriptRoot

# 1. Docker Desktop tiene que estar abierto
docker info *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Docker no responde: abre Docker Desktop, espera a que arranque y vuelve a ejecutar este script." -ForegroundColor Yellow
    exit 1
}

# 2. Contenedores con el puerto de la app abierto a la red local (Jupyter y MLflow siguen solo en este equipo)
$env:APP_HOST = "0.0.0.0"
# Al cambiar el puerto, Docker a veces tarda en soltar el anterior: se reintenta unas veces
$ok = $false
for ($i = 0; $i -lt 4 -and -not $ok; $i++) {
    if ($i -gt 0) { Start-Sleep -Seconds 3 }
    docker compose up -d
    $ok = $LASTEXITCODE -eq 0
}
if (-not $ok) { Write-Host "No se pudieron arrancar los contenedores." -ForegroundColor Yellow; exit 1 }

# 3. Lanzar la app en segundo plano dentro del contenedor (si ya estaba en marcha, no se lanza otra)
$enMarcha = $false
try { $enMarcha = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 http://127.0.0.1:7860).StatusCode -eq 200 } catch {}
if (-not $enMarcha) {
    docker compose exec -d jupyter python /proyecto/src/app.py
    Write-Host "Cargando el modelo..." -NoNewline
    for ($i = 0; $i -lt 60 -and -not $enMarcha; $i++) {
        Start-Sleep -Seconds 2
        Write-Host "." -NoNewline
        try { $enMarcha = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 http://127.0.0.1:7860).StatusCode -eq 200 } catch {}
    }
    Write-Host ""
}
if (-not $enMarcha) { Write-Host "La app no responde. Prueba otra vez o pregunta." -ForegroundColor Yellow; exit 1 }

# 4. Dirección para el móvil: la IP de este PC en la red actual (wifi de casa o zona wifi del móvil)
$ips = Get-NetIPAddress -AddressFamily IPv4 | Where-Object {
    $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" -and
    $_.InterfaceAlias -notmatch "vEthernet|WSL|Docker|Loopback"
} | Select-Object -ExpandProperty IPAddress

Write-Host ""
Write-Host "App lista. En el PC: http://127.0.0.1:7860" -ForegroundColor Green
foreach ($ip in $ips) { Write-Host "En el móvil (misma red): http://${ip}:7860" -ForegroundColor Green }
Write-Host ""
Write-Host "Si la IP es nueva: añádela en chrome://flags (Insecure origins treated as secure) y vuelve a instalar la app."
Write-Host "Al acabar: powershell -ExecutionPolicy Bypass -File demo_fin.ps1"
