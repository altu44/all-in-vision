# Exporta la presentación a PNG (render/) y a PDF con PowerPoint por COM
$ErrorActionPreference = "Stop"
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$pptx = Join-Path $dir "all-in-vision.pptx"
$render = Join-Path $dir "render"
$pdf = Join-Path $dir "all-in-vision.pdf"
New-Item -ItemType Directory -Force $render | Out-Null
Get-ChildItem $render -Filter *.png | Remove-Item
$app = New-Object -ComObject PowerPoint.Application
try {
  # Open(ruta, SoloLectura, SinTítulo, ConVentana)
  $pres = $app.Presentations.Open($pptx, $true, $false, $false)
  foreach ($s in $pres.Slides) {
    $s.Export((Join-Path $render ("slide-{0:D2}.png" -f $s.SlideIndex)), "PNG", 1600, 900)
  }
  $pres.SaveAs($pdf, 32)
  $pres.Close()
} finally { $app.Quit() }
Write-Host "Exportado: $render y $pdf"
