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

# 3. IPs de este PC en la red actual (wifi de casa o zona wifi del móvil): van al certificado HTTPS y a los avisos
$ips = @(Get-NetIPAddress -AddressFamily IPv4 | Where-Object {
    $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" -and
    $_.InterfaceAlias -notmatch "vEthernet|WSL|Docker|Loopback"
} | Select-Object -ExpandProperty IPAddress)

# 4. Lanzar la app (HTTPS, certificado autofirmado) en segundo plano dentro del contenedor; si ya estaba en marcha, no se lanza otra
# PowerShell 5.1 no tiene -SkipCertificateCheck: se acepta el certificado propio SOLO en 127.0.0.1 y se fuerza TLS 1.2
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
# (un scriptblock como callback falla en PS 5.1 porque se ejecuta en otro hilo: se usa una clase C#)
Add-Type @"
using System.Net; using System.Security.Cryptography.X509Certificates;
public class AceptaTodo : ICertificatePolicy { public bool CheckValidationResult(ServicePoint s, X509Certificate c, WebRequest r, int p) { return p == 0 || (r != null && r.RequestUri.IsLoopback); } }
"@
[System.Net.ServicePointManager]::CertificatePolicy = New-Object AceptaTodo
$enMarcha = $false
try { $enMarcha = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 https://127.0.0.1:7860).StatusCode -eq 200 } catch {}
if (-not $enMarcha) {
    docker compose exec -d jupyter python /proyecto/src/app.py --https --ips ($ips -join ",")
    Write-Host "Cargando el modelo..." -NoNewline
    for ($i = 0; $i -lt 60 -and -not $enMarcha; $i++) {
        Start-Sleep -Seconds 2
        Write-Host "." -NoNewline
        try { $enMarcha = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 https://127.0.0.1:7860).StatusCode -eq 200 } catch {}
    }
    Write-Host ""
}
if (-not $enMarcha) { Write-Host "La app no responde. Prueba otra vez o pregunta." -ForegroundColor Yellow; exit 1 }

Write-Host ""
Write-Host "App lista. En el PC: https://127.0.0.1:7860" -ForegroundColor Green
foreach ($ip in $ips) { Write-Host "En el móvil (misma red): https://${ip}:7860" -ForegroundColor Green }
Write-Host ""
Write-Host "La primera vez, Chrome dirá 'La conexión no es privada' (el certificado es propio): pulsa 'Configuración avanzada' y 'Acceder a <IP> (sitio no seguro)'."
Write-Host "Ya no hace falta chrome://flags: con HTTPS la cámara de la pestaña Tiempo real funciona. Si la IP cambia, se vuelve a lanzar este script."
Write-Host "Al acabar: powershell -ExecutionPolicy Bypass -File demo_fin.ps1"

# Si el script se ejecutó dentro de una consola abierta, no dejar nada cambiado en ella
[System.Net.ServicePointManager]::CertificatePolicy = $null
$env:APP_HOST = $null
