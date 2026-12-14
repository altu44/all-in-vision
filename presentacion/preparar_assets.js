// Rasteriza logos SVG y reduce la foto de ejemplo (se ejecuta una vez: node preparar_assets.js)
const sharp = require("sharp"), fs = require("fs"), path = require("path");
const raiz = path.join(__dirname, "..");
(async () => {
  for (const n of ["logo-mark", "logo-horizontal"]) {
    const svg = fs.readFileSync(path.join(raiz, "docs/assets", n + ".svg"));
    await sharp(svg, { density: 288 }).png().toFile(path.join(__dirname, "assets", n + ".png"));
  }
  const dir = path.join(raiz, "data/propias/val_propia/images");
  const f = "s04_001_jpg.rf.5dbf117983d2263a71117e40b66ff54e_orig.jpg";
  await sharp(path.join(dir, f)).rotate().extract({ left: 0, top: 371, width: 720, height: 550 }).resize({ width: 1000 }) /* recorte a la mesa: sin manos ni personas */.jpeg({ quality: 85 }).toFile(path.join(__dirname, "assets/foto_s04_001.jpg"));
})();
// La curva callar/equivocarse se copia tal cual desde los informes
fs.copyFileSync(path.join(raiz, "reports/figures/curva_callar_equivocarse.png"), path.join(__dirname, "assets/curva_callar_equivocarse.png"));
