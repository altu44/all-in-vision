// Genera la presentación de All-In Vision (node generar.js -> all-in-vision.pptx)
// Para rellenar los datos pendientes basta con editar el objeto RESULTADOS y volver a generar.
const path = require("path");
const pptxgen = require("pptxgenjs");
const sharp = require("sharp");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const fa = require("react-icons/fa");
const gi = require("react-icons/gi");
const { applyTheme } = require("./apply_theme.js");

// ───────────────────────── DATOS (null = pendiente) ─────────────────────────
const RESULTADOS = {
  // Baseline: reports/entrenamiento/baseline_val*.csv y docs/informe.md (6.1)
  baseline: { valPublica640: 0.959, valPropia640: 0.038, valPropia960: 0.179, valPublicaAum960: 0.765 },
  // Mejora 1 (scale 0,9): reports/entrenamiento/mejora1_escala_val_elegir_960.csv
  mejora1: { valPropia960: 0.194, valPublicaAum960: 0.774 },
  // Caso de uso en val propia, 23 originales (caso_uso_baseline_val_propia_orig_resumen.csv), en %
  casoUso: {
    etiqueta: "Baseline",
    sinReglas: { correctas: 0, abstencion: 0, silenciosos: 100 },
    conReglas: { correctas: 0, abstencion: 69.6, silenciosos: 30.4 },
  },
  // Test final (84 fotos originales), se ejecuta una sola vez
  test: { precision: null, recall: null, mAP50: null, fotosCorrectas: null /* % */, confusiones69: null, fps: null },
  fpsProvisional: "14,5", // inferencia de la mejora 1 con la CPU libre (fps_formatos.csv)
};

// ───────────────────────── Estilo ─────────────────────────
const SALVIA = "D4DED6", BOSQUE = "204232", NEGRO_V = "223C31", LILA = "9882CA", PETROLEO = "10495A";
const GRIS_V = "88B0A7", LILA_G = "A5A2BF", CLARO = "D0E3D0", BLANCO = "FFFFFF", MEDIO = "5B7F72", ROJO = "B5483F";
const F = "Montserrat", FX = "Montserrat ExtraBold";
const THEME = {
  name: "All-In Vision", headFontFace: F, bodyFontFace: F,
  colors: { dk1: BOSQUE, lt1: BLANCO, dk2: NEGRO_V, lt2: SALVIA, accent1: LILA, accent2: PETROLEO, accent3: GRIS_V,
    accent4: LILA_G, accent5: CLARO, accent6: MEDIO, hlink: PETROLEO, folHlink: LILA },
};
const A = (f) => path.join(__dirname, "assets", f);

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13,33 x 7,5 in
pres.theme = { headFontFace: F, bodyFontFace: F };
pres.title = "All-In Vision";
pres.author = "Julen Altuna Torres y Daniel Magariño Baranda";

// ───────────────────────── Utilidades ─────────────────────────
// Texto: siempre caja de texto, sin margen interno y con la tipografía corporativa
const T = (s, text, o) => s.addText(text, { isTextBox: true, margin: 0, fontFace: F, color: BOSQUE, fontSize: 14, valign: "top", ...o });

// Tarjeta de esquinas redondeadas
const tarjeta = (s, x, y, w, h, fill = BLANCO) =>
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill, width: 0 } });

// Motivo repetido: marco de detección del logo (4 esquinas en L + etiqueta tipo YOLO)
function marcoDeteccion(s, x, y, w, h, etiqueta, color = BOSQUE, relleno = CLARO, tinta = BOSQUE) {
  const brazo = 0.25;
  s.addShape(pres.ShapeType.rect, { x, y, w, h, line: { color, width: 0.75 } });
  const L = (x1, y1, dx, dy) => s.addShape(pres.ShapeType.line, {
    x: Math.min(x1, x1 + dx), y: Math.min(y1, y1 + dy), w: Math.abs(dx), h: Math.abs(dy), line: { color, width: 3 } });
  L(x, y, brazo, 0); L(x, y, 0, brazo);
  L(x + w, y, -brazo, 0); L(x + w, y, 0, brazo);
  L(x, y + h, brazo, 0); L(x, y + h, 0, -brazo);
  L(x + w, y + h, -brazo, 0); L(x + w, y + h, 0, -brazo);
  const lw = etiqueta.length * 0.095 + 0.3;
  s.addShape(pres.ShapeType.rect, { x, y: y - 0.27, w: lw, h: 0.27, fill: { color: relleno }, line: { color, width: 1 } });
  T(s, etiqueta, { x, y: y - 0.27, w: lw, h: 0.27, fontSize: 10.5, bold: true, color: tinta, align: "center", valign: "middle" });
}

// Icono react-icons -> PNG (base64) para meter en círculos verde bosque
async function icono(Comp, color = SALVIA) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: 256 }));
  const png = await sharp(Buffer.from(svg)).resize(256, 256).png().toBuffer();
  return "image/png;base64," + png.toString("base64");
}
async function circuloIcono(s, Comp, x, y, d = 0.7, fondo = BOSQUE, tinta = SALVIA) {
  s.addShape(pres.ShapeType.ellipse, { x, y, w: d, h: d, fill: { color: fondo }, line: { color: fondo, width: 0 } });
  const t = d * 0.5;
  s.addImage({ data: await icono(Comp, tinta), x: x + (d - t) / 2, y: y + (d - t) / 2, w: t, h: t });
}

// Formato de números a la española; null -> "pendiente"
const num = (v, dec = 3) => v.toLocaleString("es-ES", { minimumFractionDigits: dec, maximumFractionDigits: dec });
// Cifra o etiqueta lila "pendiente"
function valor(s, v, fmt, x, y, w, h, size = 54) {
  if (v === null || v === undefined) T(s, "pendiente", { x, y, w, h, fontSize: 28, bold: true, color: LILA, valign: "middle" });
  else T(s, fmt(v), { x, y, w, h, fontSize: size, fontFace: FX, valign: "middle" });
}

// Opciones comunes de los gráficos (siempre objetos nuevos)
const opcionesGrafico = (titulo) => ({
  showTitle: true, title: titulo, titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: NEGRO_V,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 12, dataLabelFontSize: 14, legendFontSize: 12,
  catAxisLabelColor: BOSQUE, valAxisLabelColor: BOSQUE, legendColor: BOSQUE,
  valGridLine: { color: GRIS_V, size: 0.5 }, catGridLine: { style: "none" },
});

// ───────────────────────── Layouts ─────────────────────────
const titulo = (o) => ({ placeholder: { options: { name: "title", type: "title", margin: 0, fontFace: F, bold: true, valign: "top", align: "left", ...o }, text: "" } });
pres.defineSlideMaster({
  title: "PORTADA_CIERRE", background: { color: BOSQUE },
  objects: [titulo({ x: 0.85, y: 3.85, w: 11.4, h: 1.4, fontSize: 40, color: SALVIA })],
});
pres.defineSlideMaster({
  title: "CIERRE", background: { color: BOSQUE },
  objects: [titulo({ x: 0.6, y: 0.45, w: 11.4, h: 1.2, fontSize: 36, color: SALVIA })],
});
pres.defineSlideMaster({
  title: "CONTENIDO", background: { color: SALVIA },
  objects: [
    titulo({ x: 0.6, y: 0.45, w: 11.4, h: 1.2, fontSize: 36, color: BOSQUE }),
    { image: { path: A("logo-mark.png"), x: 12.3, y: 0.5, w: 0.43, h: 0.466 } },
  ],
  slideNumber: { x: 12.03, y: 6.9, w: 0.7, h: 0.3, fontFace: F, fontSize: 11, color: NEGRO_V, align: "right" },
});

let ordenNotas = 0;
const nueva = (master, seccion, notas) => {
  const s = pres.addSlide({ masterName: master, sectionTitle: seccion });
  s.addNotes(notas);
  ordenNotas++;
  return s;
};

(async () => {
  // Secciones del índice de PowerPoint
  ["Introducción", "Datos y enfoque", "Resultados", "Lógica, demo y riesgo", "Cierre"].forEach((t) => pres.addSection({ title: t }));
  // (las secciones se declaran arriba; cada diapositiva indica la suya con sectionTitle)

  // ─── 1. Portada ───
  {
    const s = nueva("PORTADA_CIERRE", "Introducción",
      "Julen: Buenas, somos Julen y Dani y presentamos All-In Vision. Es una app que reconoce las cartas de una mesa con YOLO desde la cámara del móvil y ayuda a jugar mejor al póker y al blackjack. Vamos a contar cómo lo hemos hecho, qué ha funcionado y qué no.");
    tarjeta(s, 0.6, 0.6, 5.6, 2.1, SALVIA);
    s.addImage({ path: A("logo-horizontal.png"), x: 0.75, y: 0.72, w: 5.3, h: 1.914 });
    s.addText("Detectar cartas con YOLO para jugar mejor al póker y al blackjack", { placeholder: "title" });
    marcoDeteccion(s, 0.6, 3.5, 12.13, 1.85, "ALL-IN 0.99", SALVIA, BOSQUE, SALVIA);
    T(s, "Julen Altuna Torres · Daniel Magariño Baranda", { x: 0.6, y: 5.8, w: 11.5, h: 0.4, fontSize: 18, bold: true, color: SALVIA });
    T(s, "Especialización en IA y Big Data · SAA, Unidad 5 · CEBANC · Diciembre de 2026", { x: 0.6, y: 6.3, w: 11.5, h: 0.35, fontSize: 14, color: GRIS_V });
  }

  // ─── 2. El problema ───
  {
    const s = nueva("CONTENIDO", "Introducción",
      "Julen: Estás en una partida y tienes que saber qué probabilidad hay de ganar con esta mano, con muchas cartas a la vista. De cabeza es difícil y lento. La app lo hace por ti a partir del vídeo del móvil, y además sirve para aprender probabilidades y como ayuda de accesibilidad. Esta es una foto real nuestra, y cada esquina es un objeto que YOLO tiene que reconocer.");
    s.addText("¿Qué probabilidad tienes de ganar con esta mano?", { placeholder: "title" });
    const filas = [
      [fa.FaBrain, "Calcularlo de cabeza es difícil", "Muchas cartas a la vista y poco tiempo para decidir."],
      [fa.FaMobileAlt, "La app lo hace desde el móvil", "Apuntas a la mesa y el vídeo en directo hace el resto."],
      [fa.FaUniversalAccess, "Aprender y ser accesible", "Enseña probabilidades y dice la jugada en voz alta."],
    ];
    for (let i = 0; i < 3; i++) {
      const y = 2.0 + i * 1.55;
      await circuloIcono(s, filas[i][0], 0.6, y, 0.8);
      T(s, filas[i][1], { x: 1.7, y, w: 4.7, h: 0.4, fontSize: 18, bold: true });
      T(s, filas[i][2], { x: 1.7, y: y + 0.45, w: 4.7, h: 0.7, fontSize: 14, color: NEGRO_V });
    }
    s.addImage({ path: A("foto_s04_001.jpg"), x: 6.9, y: 2.0, w: 5.7, h: 4.355, altText: "Foto propia de cartas sobre una silla" });
    marcoDeteccion(s, 6.8, 1.9, 5.9, 4.555, "4C 4D QH 7C JC");
  }

  // ─── 3. Cómo funciona ───
  {
    const s = nueva("CONTENIDO", "Introducción",
      "Julen: El flujo tiene cinco pasos. La cámara da vídeo en tiempo real y YOLO26n detecta las 52 cartas, con una caja por cada esquina visible. Después unas reglas de la baraja descartan detecciones imposibles y la lógica de póker o blackjack calcula la recomendación. Lo importante: YOLO solo ve, y todo lo demás es código aparte, sin IA.");
    s.addText("El móvil ve, el código decide", { placeholder: "title" });
    const pasos = [
      [fa.FaVideo, "Cámara", "Vídeo en tiempo real del móvil"],
      [fa.FaEye, "YOLO26n", "Detecta las 52 cartas: una caja por esquina visible"],
      [fa.FaClipboardCheck, "Reglas de la baraja", "R1-R4 descartan detecciones imposibles"],
      [gi.GiCardAceSpades, "Póker / Blackjack", "Probabilidad, pot odds y estrategia básica"],
      [fa.FaLightbulb, "Recomendación", "O «vuelve a enfocar» si hay dudas"],
    ];
    const cw = 2.0, gap = 0.525;
    for (let i = 0; i < 5; i++) {
      const x = 0.6 + i * (cw + gap);
      tarjeta(s, x, 2.0, cw, 3.1);
      await circuloIcono(s, pasos[i][0], x + 0.25, 2.25, 0.7);
      T(s, pasos[i][1], { x: x + 0.25, y: 3.2, w: cw - 0.3, h: 0.65, fontSize: 14, bold: true });
      T(s, pasos[i][2], { x: x + 0.25, y: 3.9, w: cw - 0.4, h: 1.05, fontSize: 14, color: NEGRO_V });
      if (i < 4) s.addShape(pres.ShapeType.rightArrow, { x: x + cw + 0.14, y: 3.4, w: 0.25, h: 0.25, fill: { color: GRIS_V }, line: { color: GRIS_V, width: 0 } });
    }
    marcoDeteccion(s, 0.6 + (cw + gap) - 0.1, 1.9, cw + 0.2, 3.3, "YOLO26n");
    tarjeta(s, 0.6, 5.65, 12.13, 0.9, CLARO);
    T(s, [{ text: "YOLO solo ve. ", options: { bold: true } }, { text: "Las probabilidades, la suma y la estrategia son código aparte, sin IA." }],
      { x: 0.9, y: 5.65, w: 11.5, h: 0.9, fontSize: 16, valign: "middle" });
  }

  // ─── 4. Definiciones previas ───
  {
    const s = nueva("CONTENIDO", "Datos y enfoque",
      "Dani: Antes de entrenar fijamos seis definiciones. La entrada es vídeo en tiempo real; el objetivo, las 52 cartas y su posición; las condiciones, luz de interior y cartas solapadas. El error que más nos importa es confundir una carta con otra, sobre todo 6 y 9, porque da un cálculo equivocado con total seguridad. Y el éxito se mide con fotos totalmente correctas, al menos un 80 %, y al menos 3 FPS.");
    s.addText("Antes de entrenar, fijamos qué es acertar", { placeholder: "title" });
    const defs = [
      ["ENTRADA", "Vídeo en tiempo real de la cámara del móvil, fotograma a fotograma"],
      ["OBJETIVO", "Detectar qué cartas hay (52 clases) y dónde, para calcular la mano y la suma"],
      ["CONDICIONES", "Luz de interior, cartas solapadas, cámara algo inclinada. Fuera: contar fichas"],
      ["DECISIÓN DEL USUARIO", "Póker: probabilidad y apuesta. Blackjack: pedir, plantarse, doblar o separar"],
      ["ERROR DE MAYOR IMPACTO", "Confundir una carta con otra, sobre todo 6↔9: cálculo equivocado con total seguridad"],
      ["MEDIDA DE ÉXITO", "≥ 80 % de fotos con todas las cartas bien y ≥ 3 FPS"],
    ];
    const w = 3.843, g = 0.3;
    defs.forEach((d, i) => {
      const x = 0.6 + (i % 3) * (w + g), y = 1.8 + Math.floor(i / 3) * 2.6;
      tarjeta(s, x, y, w, 2.2);
      T(s, d[0], { x: x + 0.25, y: y + 0.25, w: w - 0.5, h: 0.3, fontSize: 12, bold: true, color: MEDIO });
      T(s, d[1], { x: x + 0.25, y: y + 0.7, w: w - 0.5, h: 1.4, fontSize: 16 });
    });
    marcoDeteccion(s, 0.6 + (w + g) - 0.1, 4.4 - 0.1, w + 0.2, 2.4, "6↔9");
  }

  // ─── 5. Datos ───
  {
    const s = nueva("CONTENIDO", "Datos y enfoque",
      "Dani: Entrenamos con 10.100 imágenes sintéticas del dataset público de Roboflow, con las 52 clases, y medimos con 107 fotos nuestras de dos barajas y cuatro sesiones. Las particiones van por sesión: la s04 sirve para elegir modelo y las s01 a s03 son el test, que se usa una sola vez. De cada foto sacamos variantes giradas, con poca luz o desenfocadas, pero no cuentan como fotos nuevas: solo miden la robustez, y la métrica principal usa las originales. Quitamos el GPS, no hay personas identificables y no usamos volteos en espejo porque una carta reflejada no existe.");
    s.addText("Entrenamos con cartas sintéticas y medimos con las nuestras", { placeholder: "title" });
    const col = [
      [0.6, "10.100", "ENTRENAR", "imágenes sintéticas", "Roboflow · 52 clases · dominio público"],
      [6.88, "107", "MEDIR", "fotos nuestras", "2 barajas · 4 sesiones (s01-s04)"],
    ];
    col.forEach(([x, n, et, l1, l2]) => {
      tarjeta(s, x, 1.8, 5.85, 2.7);
      T(s, n, { x: x + 0.55, y: 2.35, w: 4.5, h: 1.0, fontSize: 60, fontFace: FX, valign: "middle" });
      marcoDeteccion(s, x + 0.4, 2.3, 3.3, 1.1, et);
      T(s, l1, { x: x + 0.4, y: 3.6, w: 5.0, h: 0.35, fontSize: 18, bold: true });
      T(s, l2, { x: x + 0.4, y: 4.0, w: 5.0, h: 0.3, fontSize: 14, color: NEGRO_V });
    });
    // Tercera línea: variantes (giros, luz, desenfoque) que solo miden robustez, no son fotos nuevas
    const chips = [
      ["Dataset público", "train 7.070 · val pública 2.020", "entrenar y validar", BLANCO],
      ["s04 · 23 fotos", "validación propia: elegir modelo", "+ 270 variantes de robustez", BLANCO],
      ["s01-s03 · 84 fotos", "test: una sola vez", "+ 1.384 variantes de robustez", CLARO],
    ];
    chips.forEach(([a, b, c, f], i) => {
      const x = 0.6 + i * 4.1;
      tarjeta(s, x, 4.8, 3.93, 1.45, f);
      T(s, a, { x: x + 0.25, y: 4.95, w: 3.5, h: 0.35, fontSize: 16, bold: true });
      T(s, b, { x: x + 0.25, y: 5.4, w: 3.5, h: 0.3, fontSize: 14, color: NEGRO_V });
      T(s, c, { x: x + 0.25, y: 5.75, w: 3.5, h: 0.3, fontSize: 14, color: NEGRO_V, italic: true });
    });
    T(s, "Variantes = la misma foto girada, oscurecida o desenfocada: la métrica principal usa solo las originales", { x: 0.6, y: 6.45, w: 11.4, h: 0.3, fontSize: 12, color: NEGRO_V });
  }

  // ─── 6. YOLO frente a DETR ───
  {
    const s = nueva("CONTENIDO", "Datos y enfoque",
      "Dani: Comparamos YOLO con DETR, que usa transformers. Medido en nuestra CPU con modelos preentrenados, YOLO26n tarda 71 milisegundos por imagen y RT-DETR-l 654, unas nueve veces más, con trece veces más parámetros. Como la entrada es vídeo en tiempo real y no tenemos GPU, elegimos YOLO. RT-DETR queda como trabajo futuro en GPU.");
    s.addText("YOLO es 9 veces más rápido que DETR", { placeholder: "title" });
    const mods = [
      [0.6, "YOLO26n", "71 ms", "2,6 M parámetros · 6,2 GFLOPs", "~14 FPS"],
      [7.28, "RT-DETR-l", "654 ms", "33 M parámetros · 110 GFLOPs", "~1,5 FPS"],
    ];
    mods.forEach(([x, n, ms, det, fps], i) => {
      tarjeta(s, x, 1.8, 5.45, 3.75);
      T(s, n, { x: x + 0.5, y: 2.1, w: 4.4, h: 0.4, fontSize: 20, bold: true });
      T(s, ms, { x: x + 0.65, y: 2.85, w: 4.0, h: 1.1, fontSize: 66, fontFace: FX, valign: "middle" });
      T(s, "por imagen, en CPU", { x: x + 0.5, y: 4.2, w: 4.4, h: 0.3, fontSize: 14, color: NEGRO_V });
      T(s, det, { x: x + 0.5, y: 4.75, w: 4.4, h: 0.3, fontSize: 14, bold: true });
      if (i === 0) marcoDeteccion(s, x + 0.5, 2.8, 3.1, 1.2, fps);
      else marcoDeteccion(s, x + 0.5, 2.8, 3.9, 1.2, fps, GRIS_V, SALVIA);
    });
    s.addShape(pres.ShapeType.ellipse, { x: 6.07, y: 3.0, w: 1.2, h: 1.2, fill: { color: LILA }, line: { color: LILA, width: 0 } });
    T(s, "9×", { x: 6.07, y: 3.0, w: 1.2, h: 1.2, fontSize: 28, fontFace: FX, align: "center", valign: "middle" });
    tarjeta(s, 0.6, 5.85, 12.13, 0.75, CLARO);
    T(s, [{ text: "Conclusión: ", options: { bold: true } }, { text: "YOLO para vídeo en tiempo real sin GPU. RT-DETR queda para entrenarlo en GPU." }],
      { x: 0.9, y: 5.85, w: 11.5, h: 0.75, fontSize: 16, valign: "middle" });
  }

  // ─── 7. Baseline: salto de dominio ───
  {
    const b = RESULTADOS.baseline;
    const s = nueva("CONTENIDO", "Resultados",
      "Julen: Este es el baseline. En el dataset público el mAP50-95 es 0,959, casi perfecto. Con nuestras fotos, evaluadas a 640 píxeles, baja a 0,038. No es un fallo de etiquetas: nuestras fotos son de 720 por 1280 y a 640 las esquinas quedan muy pequeñas. Solo con evaluar a 960 píxeles el resultado se multiplica por cinco, hasta 0,179. Es el salto de dominio: de cartas sintéticas a fotos reales.");
    s.addText("Casi perfecto en el dataset público, perdido con nuestras fotos", { placeholder: "title" });
    tarjeta(s, 0.6, 1.8, 7.7, 4.8);
    s.addChart(pres.charts.BAR, [{ name: "mAP50-95", labels: ["Val pública (640)", "Val propia (640)", "Val propia (960)"],
      values: [b.valPublica640, b.valPropia640, b.valPropia960] }], {
      ...opcionesGrafico("Baseline · mAP50-95"), x: 0.8, y: 1.95, w: 7.3, h: 4.5, barDir: "col", barGapWidthPct: 60,
      chartColors: [GRIS_V, GRIS_V, BOSQUE], showLegend: false, showValue: true, dataLabelPosition: "outEnd",
      dataLabelColor: BOSQUE, dataLabelFormatCode: "0.000", valAxisMaxVal: 1.1, valAxisMinVal: 0, valAxisMajorUnit: 0.25,
      valAxisLabelFormatCode: "0.00",
    });
    T(s, "×5", { x: 9.0, y: 2.3, w: 3.0, h: 1.2, fontSize: 72, fontFace: FX, valign: "middle" });
    marcoDeteccion(s, 8.85, 2.25, 2.1, 1.3, "0,038 → 0,179");
    T(s, "solo con evaluar a 960 px", { x: 8.85, y: 3.85, w: 3.9, h: 0.35, fontSize: 18, bold: true });
    T(s, "Nuestras fotos son de 720 × 1280: a 640 px las esquinas quedan mucho más pequeñas que en el dataset público.",
      { x: 8.85, y: 4.4, w: 3.88, h: 1.5, fontSize: 14, color: NEGRO_V });
  }

  // ─── 8. Mejora 1 ───
  {
    const b = RESULTADOS.baseline, m = RESULTADOS.mejora1;
    const hayMejora = m.valPropia960 !== null && m.valPublicaAum960 !== null;
    const s = nueva("CONTENIDO", "Resultados",
      "Julen: Cambiamos una sola cosa: el zoom aleatorio, de 0,5 a 0,9, para que el modelo vea cartas pequeñas. " +
      (hayMejora ? "Gana en las dos validaciones, de 0,179 a 0,194 en nuestras fotos, así que es el modelo elegido según el criterio que fijamos antes. Pero no gana ninguna foto correcta: está más segura de sí misma, se calla menos y se equivoca algo más. Por eso medimos también el caso de uso, y por eso la mejora 2 son fotos reales." : "Los resultados de la mejora todavía están pendientes."));
    s.addText("Mejora 1: más mAP, no más aciertos", { placeholder: "title" });
    tarjeta(s, 0.6, 1.8, 4.7, 4.8);
    T(s, "0,5 → 0,9", { x: 1.1, y: 2.4, w: 3.9, h: 1.1, fontSize: 54, fontFace: FX, valign: "middle" });
    marcoDeteccion(s, 0.95, 2.35, 3.85, 1.2, "scale");
    T(s, "Solo cambia esto", { x: 0.9, y: 3.95, w: 4.1, h: 0.35, fontSize: 18, bold: true });
    T(s, "Zoom aleatorio del 10 % al 190 % para que el modelo vea también cartas pequeñas. Todo lo demás igual que el baseline; se evalúa a 960 px.",
      { x: 0.9, y: 4.45, w: 4.1, h: 1.9, fontSize: 14, color: NEGRO_V });
    tarjeta(s, 5.6, 1.8, 7.13, 4.8);
    const cats = ["Val propia (960)", "Val pública aumentada (960)"];
    const datos = [{ name: "Baseline", labels: cats, values: [b.valPropia960, b.valPublicaAum960] }];
    const colores = [GRIS_V];
    if (hayMejora) { datos.push({ name: "Mejora 1", labels: cats, values: [m.valPropia960, m.valPublicaAum960] }); colores.push(BOSQUE); }
    s.addChart(pres.charts.BAR, datos, {
      ...opcionesGrafico("mAP50-95 · baseline frente a mejora 1"), x: 5.75, y: 1.95, w: 6.83, h: 4.5, barDir: "col", barGapWidthPct: 70,
      chartColors: colores, showLegend: true, legendPos: "b", showValue: true, dataLabelPosition: "outEnd",
      dataLabelColor: BOSQUE, dataLabelFormatCode: "0.000", valAxisMaxVal: 1.1, valAxisMinVal: 0, valAxisMajorUnit: 0.25,
      valAxisLabelFormatCode: "0.00",
    });
    if (!hayMejora) {
      // Hueco lila donde irá la mejora
      s.addShape(pres.ShapeType.roundRect, { x: 6.6, y: 3.6, w: 2.9, h: 0.5, rectRadius: 0.1, fill: { color: LILA }, line: { color: LILA, width: 0 } });
      T(s, "Mejora 1: pendiente", { x: 6.6, y: 3.6, w: 2.9, h: 0.5, fontSize: 14, bold: true, color: BOSQUE, align: "center", valign: "middle" });
    }
  }

  // ─── 9. Mejor callar que mentir ───
  {
    const c = RESULTADOS.casoUso;
    const s = nueva("CONTENIDO", "Resultados",
      "Julen: Aquí medimos lo que importa en el caso de uso, con las 23 fotos originales de la validación propia. Sin reglas, todas las fotos acaban con algún error que el usuario no ve: 100 % de errores silenciosos. Con las reglas de la baraja, la app prefiere decir vuelve a enfocar en el 70 % de los casos y los errores silenciosos bajan al 30 %. Mejor callar que mentir. Todavía no son fotos correctas: eso depende de mejorar el modelo.");
    s.addText("Mejor callar que mentir", { placeholder: "title" });
    tarjeta(s, 0.6, 1.8, 7.2, 4.8);
    s.addChart(pres.charts.BAR, [
      { name: "Correctas", labels: ["Sin reglas", "Con reglas"], values: [c.sinReglas.correctas, c.conReglas.correctas] },
      { name: "«Vuelve a enfocar»", labels: ["Sin reglas", "Con reglas"], values: [c.sinReglas.abstencion, c.conReglas.abstencion] },
      { name: "Errores silenciosos", labels: ["Sin reglas", "Con reglas"], values: [c.sinReglas.silenciosos, c.conReglas.silenciosos] },
    ], {
      ...opcionesGrafico(`${c.etiqueta} · 23 fotos originales de val propia (%)`), x: 0.75, y: 1.95, w: 6.9, h: 4.5,
      barDir: "bar", barGrouping: "percentStacked", barGapWidthPct: 50, chartColors: [BOSQUE, MEDIO, ROJO],
      showLegend: true, legendPos: "b", showValue: true, dataLabelPosition: "ctr", dataLabelColor: BLANCO,
      dataLabelFormatCode: '0.0" %";-0.0" %";;', catAxisOrientation: "maxMin", valAxisHidden: true,
      valGridLine: { style: "none" },
    });
    T(s, "100 → 30 %", { x: 8.2, y: 2.05, w: 4.5, h: 1.0, fontSize: 54, fontFace: FX, valign: "middle" });
    marcoDeteccion(s, 8.05, 2.0, 4.4, 1.1, "errores silenciosos");
    tarjeta(s, 8.05, 3.55, 4.68, 3.05, CLARO);
    const reglas = [["R1", "dos clases en la misma esquina: gana la más segura y avisa"], ["R2", "agrupa las cajas de una misma carta"],
      ["R3", "más de 2 esquinas es imposible: avisa"], ["R4", "6 o 9 con confianza < 0,6: avisa"]];
    T(s, reglas.flatMap(([r, t], i) => [
      { text: r + "  ", options: { bold: true } }, { text: t, options: { breakLine: i < 3 } }]),
      { x: 8.3, y: 3.8, w: 4.2, h: 2.6, fontSize: 16, paraSpaceAfter: 10 });
  }

  // ─── 10. Lógica del juego ───
  {
    const s = nueva("CONTENIDO", "Lógica, demo y riesgo",
      "Dani: La lógica del juego es código aparte, sin IA. En póker calculamos la probabilidad de ganar por Monte Carlo: AK del mismo palo gana un 67 % contra una mano al azar, como esperábamos, y la recomendación compara con las pot odds. En blackjack usamos estrategia básica, contrastada celda a celda con BlackjackInfo, y la cuenta Hi-Lo. Además votamos entre fotogramas, que baja los avisos de 13 a 8, y tenemos 51 pruebas automáticas.");
    s.addText("La lógica del juego es código contrastado, no IA", { placeholder: "title" });
    // Póker
    tarjeta(s, 0.6, 1.8, 5.915, 3.0);
    await circuloIcono(s, gi.GiCardAceSpades, 0.9, 2.05, 0.6);
    T(s, "Póker", { x: 1.7, y: 2.2, w: 4.0, h: 0.35, fontSize: 20, bold: true });
    T(s, "67 %", { x: 1.2, y: 3.35, w: 2.4, h: 0.9, fontSize: 54, fontFace: FX, valign: "middle" });
    marcoDeteccion(s, 1.05, 3.3, 2.4, 1.0, "AK mismo palo");
    T(s, "Monte Carlo: probabilidad de ganar contra una mano al azar. Recomendación con pot odds.",
      { x: 3.8, y: 3.3, w: 2.5, h: 1.4, fontSize: 14, color: NEGRO_V });
    // Blackjack
    tarjeta(s, 6.815, 1.8, 5.915, 3.0);
    await circuloIcono(s, fa.FaRegClone, 7.115, 2.05, 0.6);
    T(s, "Blackjack", { x: 7.915, y: 2.2, w: 4.0, h: 0.35, fontSize: 20, bold: true });
    T(s, "100 %", { x: 7.45, y: 3.35, w: 2.5, h: 0.9, fontSize: 54, fontFace: FX, valign: "middle" });
    marcoDeteccion(s, 7.3, 3.3, 2.5, 1.0, "estrategia básica");
    T(s, "de las celdas coinciden con BlackjackInfo. Cuenta Hi-Lo con cuenta real.",
      { x: 10.05, y: 3.3, w: 2.45, h: 1.4, fontSize: 14, color: NEGRO_V });
    // Franja de cifras
    const franja = [
      ["13 → 8", "avisos «vuelve a enfocar» con votación de 3 de 5 fotogramas", 0.6],
      ["51", "pruebas automáticas (tests)", 6.815],
    ];
    franja.forEach(([n, t, x]) => {
      tarjeta(s, x, 5.15, 5.915, 1.45, CLARO);
      T(s, n, { x: x + 0.4, y: 5.3, w: 2.6, h: 1.15, align: "center", fontSize: 40, fontFace: FX, valign: "middle" });
      T(s, t, { x: x + 3.1, y: 5.3, w: 2.5, h: 1.15, fontSize: 14, valign: "middle" });
    });
    marcoDeteccion(s, 0.8, 5.3, 2.6, 1.15, "votación");
    marcoDeteccion(s, 7.215, 5.3, 2.6, 1.15, "tests");
  }

  // ─── 11. Demo ───
  {
    const s = nueva("CONTENIDO", "Lógica, demo y riesgo",
      "Dani: Primero, la app web en directo: subimos una foto y en un par de segundos vemos las cartas, el marcador con el riesgo de pasarse o la probabilidad de ganar, y la jugada, que además lo dice en voz alta. Funciona sin internet, en el portátil. Después, el vídeo del fallo. En el fallo, el baseline ve un 3 de diamantes como 2 de diamantes, pero la app no da una recomendación equivocada: dice vuelve a enfocar. Si el vídeo no se reproduce, tenemos una captura de reserva de cada caso.");
    s.addText("Demo: un acierto y un fallo", { placeholder: "title" });
    [[0.7, "acierto", "Acierto: la app web lee las cartas, enseña el marcador y dice la jugada en voz alta"],
     [6.93, "fallo", "Fallo: un 3♦ visto como 2♦; la app no recomienda y pide volver a enfocar"]].forEach(([x, et, pie]) => {
      tarjeta(s, x, 2.2, 5.7, 3.2, CLARO);
      if (et === "acierto") {
        // Captura de la app web con una imagen pública (1240x655): se encaja en la tarjeta sin deformarla
        s.addImage({ path: A("app_web_demo.png"), x, y: 2.2 + (3.2 - 5.7 * 655 / 1240) / 2, w: 5.7, h: 5.7 * 655 / 1240,
          altText: "App web: foto de tres cartas, cajas de YOLO y marcador con 46 % de riesgo de pasarse y la jugada plantarse" });
      } else {
        await_placeholder(s, x);
      }
      marcoDeteccion(s, x - 0.1, 2.1, 5.9, 3.4, et);
      T(s, pie, { x: x - 0.1, y: 5.8, w: 5.9, h: 0.8, fontSize: 14, color: NEGRO_V });
    });
  }
  function await_placeholder(s, x) {
    T(s, "vídeo pendiente", { x, y: 2.2, w: 5.7, h: 3.2, fontSize: 24, bold: true, color: LILA, align: "center", valign: "middle" });
  }

  // ─── 12. Test final y FPS ───
  {
    const t = RESULTADOS.test;
    const s = nueva("CONTENIDO", "Resultados",
      "Dani: El test se ejecuta una sola vez, con las 84 fotos originales de las sesiones s01 a s03 y el modelo elegido. Medimos precisión, recall y mAP50, y sobre todo las dos medidas del caso de uso: fotos totalmente correctas, con objetivo de al menos 80 %, y confusiones entre 6 y 9. También los FPS, con objetivo de al menos 3. Estos datos están pendientes.");
    s.addText("Test final: el examen se hace una sola vez", { placeholder: "title" });
    const pct = (v) => num(v, 1) + " %", dec = (v) => num(v, 3), ent = (v) => String(v);
    const pequenas = [["PRECISIÓN", t.precision, dec], ["RECALL", t.recall, dec], ["mAP50", t.mAP50, dec]];
    pequenas.forEach(([n, v, f], i) => {
      const x = 0.6 + i * 4.143;
      tarjeta(s, x, 1.8, 3.843, 1.7);
      T(s, n, { x: x + 0.3, y: 2.0, w: 3.2, h: 0.3, fontSize: 12, bold: true, color: MEDIO });
      valor(s, v, f, x + 0.3, 2.4, 3.2, 0.9, 40);
    });
    const grandes = [
      ["FOTOS TOTALMENTE CORRECTAS", t.fotosCorrectas, pct, "objetivo ≥ 80 % de las 84 fotos originales", "todas bien"],
      ["CONFUSIONES 6↔9", t.confusiones69, ent, "el error de mayor impacto", "6↔9"],
      ["FPS", t.fps, (v) => num(v, 1), "objetivo ≥ 3 · en validación ~" + RESULTADOS.fpsProvisional + " (solo el modelo)", "≥ 3 FPS"],
    ];
    grandes.forEach(([n, v, f, nota, et], i) => {
      const x = 0.6 + i * 4.143;
      tarjeta(s, x, 3.8, 3.843, 2.8);
      T(s, n, { x: x + 0.3, y: 4.05, w: 3.3, h: 0.5, fontSize: 12, bold: true, color: MEDIO });
      valor(s, v, f, x + 0.45, 4.75, 3.0, 1.0, 54);
      T(s, nota, { x: x + 0.3, y: 5.9, w: 3.3, h: 0.55, fontSize: 12, color: NEGRO_V });
      marcoDeteccion(s, x + 0.3, 4.7, 3.2, 1.1, et);
    });
  }

  // ─── 13. Riesgo RIA ───
  {
    const s = nueva("CONTENIDO", "Lógica, demo y riesgo",
      "Dani: Según el Reglamento de IA europeo, All-In Vision es de riesgo mínimo: no es una práctica prohibida, no está en el anexo III de alto riesgo y no entra en los casos obligatorios de transparencia. De momento queda fuera del RIA porque es un desarrollo sin comercializar, artículo 2.8. Aun así aplicamos tres medidas: no recomendar si hay dudas, sin dinero real y solo para mayores de edad.");
    s.addText("Riesgo mínimo según el RIA", { placeholder: "title" });
    const niveles = [["Prohibido · art. 5", 3.2, BOSQUE, SALVIA], ["Alto riesgo · anexo III", 4.2, MEDIO, BLANCO],
      ["Transparencia · art. 50", 5.2, GRIS_V, BOSQUE], ["Mínimo", 6.2, BLANCO, BOSQUE]];
    niveles.forEach(([n, w, fill, tinta], i) => {
      const y = 1.95 + i * 1.25, x = 4.0 - w / 2 + 0.2;
      s.addShape(pres.ShapeType.rect, { x, y, w, h: 0.85, fill: { color: fill }, line: { color: fill, width: 0 } });
      T(s, n, { x, y, w, h: 0.85, fontSize: 16, bold: true, color: tinta, align: "center", valign: "middle" });
    });
    marcoDeteccion(s, 4.2 - 3.1 - 0.1, 1.95 + 3 * 1.25 - 0.08, 6.4, 1.01, "All-In Vision");
    const med = [[fa.FaBan, "No recomienda si hay dudas", "Reglas R1-R4: «vuelve a enfocar»"], [fa.FaCoins, "Sin dinero real", "Herramienta de aprendizaje"], [fa.FaIdCard, "Solo mayores de edad", "No usar en partidas con dinero"]];
    for (let i = 0; i < 3; i++) {
      const y = 1.95 + i * 1.2;
      await circuloIcono(s, med[i][0], 8.1, y, 0.7);
      T(s, med[i][1], { x: 9.05, y, w: 3.65, h: 0.35, fontSize: 16, bold: true });
      T(s, med[i][2], { x: 9.05, y: y + 0.4, w: 3.65, h: 0.55, fontSize: 14, color: NEGRO_V });
    }
    tarjeta(s, 8.1, 5.6, 4.63, 0.9, CLARO);
    T(s, "Hoy queda fuera del RIA: desarrollo sin comercializar (art. 2(8))", { x: 8.35, y: 5.6, w: 4.15, h: 0.9, fontSize: 14, valign: "middle" });
  }

  // ─── 14. Cierre ───
  {
    const s = nueva("CIERRE", "Cierre",
      "Julen: Nos llevamos tres ideas. Primera: el salto de dominio manda, de 0,959 en el dataset público a 0,038 con nuestras fotos. Segunda: mejor callar que mentir, con las reglas los errores silenciosos bajan del 100 % al 30 %. Tercera: medir con fotos propias y por sesiones, y tocar el test una sola vez. Lo siguiente es meter fotos reales en el entrenamiento y hacer la app móvil. Gracias, ¿alguna pregunta?");
    s.addText("Lo que hemos aprendido", { placeholder: "title" });
    const ideas = ["El salto de dominio manda: 0,959 en el dataset público, 0,038 en nuestras fotos",
      "Mejor callar que mentir: los errores silenciosos bajan del 100 % al 30 %",
      "Medir con fotos propias y por sesiones, y el test una sola vez"];
    ideas.forEach((t, i) => {
      const y = 1.9 + i * 1.1;
      s.addShape(pres.ShapeType.ellipse, { x: 0.6, y, w: 0.6, h: 0.6, fill: { color: SALVIA }, line: { color: SALVIA, width: 0 } });
      T(s, String(i + 1), { x: 0.6, y, w: 0.6, h: 0.6, fontSize: 18, bold: true, align: "center", valign: "middle" });
      T(s, t, { x: 1.5, y, w: 6.3, h: 0.9, fontSize: 16, color: SALVIA, valign: "top" });
    });
    tarjeta(s, 0.6, 5.35, 7.2, 1.25, NEGRO_V);
    T(s, "SIGUIENTE PASO", { x: 0.9, y: 5.55, w: 6.6, h: 0.3, fontSize: 12, bold: true, color: GRIS_V });
    T(s, "Fotos reales en el entrenamiento y app móvil", { x: 0.9, y: 5.95, w: 6.6, h: 0.4, fontSize: 18, bold: true, color: SALVIA });
    tarjeta(s, 8.3, 1.9, 4.43, 4.7, SALVIA);
    s.addImage({ path: A("logo-horizontal.png"), x: 8.5, y: 2.2, w: 4.03, h: 1.455 });
    T(s, "Gracias", { x: 8.8, y: 4.55, w: 3.8, h: 0.6, fontSize: 32, fontFace: FX });
    T(s, "¿Preguntas?", { x: 8.8, y: 5.2, w: 3.8, h: 0.6, fontSize: 32, fontFace: FX });
    marcoDeteccion(s, 8.6, 4.45, 3.5, 1.5, "preguntas");
  }

  const salida = path.join(__dirname, "all-in-vision.pptx");
  await pres.writeFile({ fileName: salida });
  await applyTheme(salida, THEME);
  console.log("Generado", salida);
})();
