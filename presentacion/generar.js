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
const NOTAS = require("./notas.js");

// ───────────────────────── DATOS (null = pendiente) ─────────────────────────
const RESULTADOS = {
  // Baseline: reports/entrenamiento/baseline_val*.csv y docs/informe.md (6.1)
  baseline: { valPublica640: 0.959, valPropia640: 0.038, valPropia960: 0.179, valPublicaAum960: 0.765 },
  // Mejora 1 (scale 0,9): reports/entrenamiento/mejora1_escala_val_elegir_960.csv
  mejora1: { valPropia960: 0.194, valPublicaAum960: 0.774 },
  // Mejora 2 (126 fotos reales s05-s10): valPropia960 y valPublicaAum960 de las tablas de la mejora 2
  mejora2: { valPropia960: 0.350, valPublicaAum960: 0.788 },
  // Mejora 3 (960 px en Colab), superada por la mejora 5: mejora3_960_val_elegir_960.csv y caso_uso_mejora3_val_propia_orig_resumen.csv
  mejora3: { valPropia960: 0.362, valPublicaAum960: 0.793, correctas: "5/23", abstencion: 65.2, silenciosos: 13.0, fps: "15,8" },
  // Mejora 4 (giros y perspectiva, descartada) y mejora 3 predicha a 1280 px (descartada)
  mejora4: { valPropia960: 0.340, valPublicaAum960: 0.755, correctas: "2/23", silenciosos: 26.1 },
  m3_1280: { valPropia960: 0.365, valPublicaAum960: 0.791, correctas: "6/23", silenciosos: 34.8, fps: "10,6" },
  // Mejora 5 (aumento offline de las fotos propias, Colab), ELEGIDA: mejora5_aumento_val_elegir_960.csv y caso_uso_mejora5_val_propia_orig_resumen.csv
  mejora5: { valPropia960: 0.370, valPublicaAum960: 0.795, correctas: "7/23", abstencion: 47.8, silenciosos: 21.7 },
  // Caso de uso en val propia, 23 originales (caso_uso_baseline_val_propia_orig_resumen.csv), en %
  casoUso: {
    etiqueta: "Baseline",
    sinReglas: { correctas: 0, abstencion: 0, silenciosos: 100 },
    conReglas: { correctas: 0, abstencion: 69.6, silenciosos: 30.4 },
  },
  // Test final (84 fotos originales), ejecutado una sola vez con la mejora 5: mejora5_aumento_test.csv y caso_uso_mejora5_test_orig_resumen.csv
  test: { precision: 0.866, recall: 0.823, mAP50: 0.894, fotosCorrectas: 51.2 /* % */, silenciosos: 11.9, silenciososSinReglas: 47.6, confusiones69: 0, fps: 15.8 },
  fpsProvisional: "15,8", // PyTorch de la mejora 3 en CPU (fps_formatos_mejora3.csv); de la mejora 2: ONNX 14,1 y OpenVINO 10,5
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
// Las notas del orador están en notas.js, en el mismo orden que las diapositivas
const nueva = (master, seccion) => {
  const s = pres.addSlide({ masterName: master, sectionTitle: seccion });
  if (!NOTAS[ordenNotas]) throw new Error("Falta la nota de la diapositiva " + (ordenNotas + 1));
  s.addNotes(NOTAS[ordenNotas]);
  ordenNotas++;
  return s;
};

(async () => {
  // Secciones del índice de PowerPoint
  ["Introducción", "Datos y enfoque", "Resultados", "App y demo", "Cierre"].forEach((t) => pres.addSection({ title: t }));
  // (las secciones se declaran arriba; cada diapositiva indica la suya con sectionTitle)

  // ─── 1. Portada ───
  {
    const s = nueva("PORTADA_CIERRE", "Introducción");
    tarjeta(s, 0.6, 0.6, 5.6, 2.1, SALVIA);
    s.addImage({ path: A("logo-horizontal.png"), x: 0.75, y: 0.72, w: 5.3, h: 1.914 });
    s.addText("Detectar cartas con YOLO para jugar mejor al póker y al blackjack", { placeholder: "title" });
    marcoDeteccion(s, 0.6, 3.5, 12.13, 1.85, "ALL-IN 0.99", SALVIA, BOSQUE, SALVIA);
    T(s, "Julen Altuna Torres · Daniel Magariño Baranda", { x: 0.6, y: 5.8, w: 11.5, h: 0.4, fontSize: 18, bold: true, color: SALVIA });
    T(s, "Especialización en IA y Big Data · SAA, Unidad 5 · CEBANC · Diciembre de 2026", { x: 0.6, y: 6.3, w: 11.5, h: 0.35, fontSize: 14, color: GRIS_V });
  }

  // ─── 2. Índice ───
  {
    const s = nueva("CONTENIDO", "Introducción");
    s.addText("Del laboratorio a una mesa real", { placeholder: "title" });
    const bloques = [
      [fa.FaQuestion, "Problema", "Qué queremos y cómo funciona", "3-4"],
      [fa.FaDatabase, "Datos y enfoque", "Definiciones, datos, YOLO frente a DETR y cómo trabajamos", "5-8"],
      [fa.FaChartBar, "Resultados", "Baseline, tres mejoras y lo que no funcionó", "9-14"],
      [fa.FaMobileAlt, "App y demo", "Lógica, app, demo en directo, vídeo y test final", "15-19"],
      [fa.FaFlagCheckered, "Cierre", "Riesgo según el RIA y conclusiones", "20-21"],
    ];
    const cw = 2.2, gap = 0.2825;
    for (let i = 0; i < 5; i++) {
      const x = 0.6 + i * (cw + gap);
      tarjeta(s, x, 2.0, cw, 3.9);
      await circuloIcono(s, bloques[i][0], x + 0.25, 2.3, 0.7);
      T(s, String(i + 1), { x: x + 1.2, y: 2.3, w: 0.75, h: 0.7, fontSize: 36, fontFace: FX, color: GRIS_V, align: "right", valign: "middle" });
      T(s, bloques[i][1], { x: x + 0.25, y: 3.3, w: cw - 0.4, h: 0.65, fontSize: 18, bold: true });
      T(s, bloques[i][2], { x: x + 0.25, y: 4.05, w: cw - 0.4, h: 1.2, fontSize: 14, color: NEGRO_V });
      T(s, "Diapositivas " + bloques[i][3], { x: x + 0.25, y: 5.4, w: cw - 0.4, h: 0.3, fontSize: 12, bold: true, color: MEDIO });
    }
    marcoDeteccion(s, 0.5, 1.9, cw + 0.2, 4.1, "empezamos");
  }

  // ─── 3. El problema ───
  {
    const s = nueva("CONTENIDO", "Introducción");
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

  // ─── 4. Cómo funciona ───
  {
    const s = nueva("CONTENIDO", "Introducción");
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

  // ─── 5. Definiciones previas ───
  {
    const s = nueva("CONTENIDO", "Datos y enfoque");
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

  // ─── 6. Datos ───
  {
    const s = nueva("CONTENIDO", "Datos y enfoque");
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
      tarjeta(s, x, 4.7, 3.93, 1.3, f);
      T(s, a, { x: x + 0.25, y: 4.82, w: 3.5, h: 0.35, fontSize: 16, bold: true });
      T(s, b, { x: x + 0.25, y: 5.25, w: 3.5, h: 0.3, fontSize: 14, color: NEGRO_V });
      T(s, c, { x: x + 0.25, y: 5.6, w: 3.5, h: 0.3, fontSize: 14, color: NEGRO_V, italic: true });
    });
    // Mejora 2: fotos reales nuevas en el entrenamiento, de sesiones distintas a las de medir
    tarjeta(s, 0.6, 6.15, 12.13, 0.5, BOSQUE);
    T(s, [{ text: "Mejora 2: ", options: { bold: true } }, { text: "+126 fotos reales nuevas (sesiones s05-s10) en el entrenamiento, nunca s01-s04" }],
      { x: 0.85, y: 6.15, w: 11.6, h: 0.5, fontSize: 14, color: SALVIA, valign: "middle" });
    T(s, "Variantes = la misma foto girada, oscurecida o desenfocada: la métrica principal usa solo las originales", { x: 0.6, y: 6.8, w: 11.2, h: 0.25, fontSize: 11, color: NEGRO_V });
  }

  // ─── 7. YOLO frente a DETR ───
  {
    const s = nueva("CONTENIDO", "Datos y enfoque");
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

  // ─── 8. Cómo trabajamos ───
  {
    const s = nueva("CONTENIDO", "Datos y enfoque");
    s.addText("Cómo trabajamos: todo se puede repetir", { placeholder: "title" });
    const herr = [
      [fa.FaDocker, "Docker", "Ultralytics 8.4.230 en CPU, JupyterLab y MLflow: el mismo entorno en cualquier máquina"],
      [fa.FaChartLine, "MLflow", "Registra cada run con sus parámetros y métricas para comparar baseline y mejoras"],
      [fa.FaCloud, "Colab con GPU T4", "Para entrenar las mejoras 2 a 5, que en CPU tardarían demasiado"],
      [fa.FaGithub, "Git y GitHub", "Código, informes y scripts versionados, con un commit por cada paso"],
    ];
    const w = 2.85, g = 0.2433;
    for (let i = 0; i < 4; i++) {
      const x = 0.6 + i * (w + g);
      tarjeta(s, x, 1.8, w, 2.95);
      await circuloIcono(s, herr[i][0], x + 0.25, 2.0, 0.7);
      T(s, herr[i][1], { x: x + 0.25, y: 2.85, w: w - 0.4, h: 0.4, fontSize: 18, bold: true });
      T(s, herr[i][2], { x: x + 0.25, y: 3.35, w: w - 0.45, h: 1.3, fontSize: 14, color: NEGRO_V });
    }
    // Recuadro oscuro con el reparto del trabajo
    tarjeta(s, 0.6, 5.05, 12.13, 1.55, NEGRO_V);
    T(s, "REPARTO DEL TRABAJO", { x: 0.9, y: 5.25, w: 11.5, h: 0.3, fontSize: 12, bold: true, color: GRIS_V });
    T(s, "Todo en pareja: decisiones, código, entrenamientos e informe. Los dos hicimos y etiquetamos fotos (con dos barajas); las mejoras 2 a 4 se entrenaron con la cuenta de Colab de Julen y la 5 con la de Dani.",
      { x: 0.9, y: 5.6, w: 11.5, h: 0.9, fontSize: 15, color: BLANCO, valign: "middle" });
  }

  // ─── 9. Baseline: salto de dominio ───
  {
    const b = RESULTADOS.baseline;
    const s = nueva("CONTENIDO", "Resultados");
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

  // ─── 10. Mejora 1 ───
  {
    const b = RESULTADOS.baseline, m = RESULTADOS.mejora1;
    const hayMejora = m.valPropia960 !== null && m.valPublicaAum960 !== null;
    const s = nueva("CONTENIDO", "Resultados");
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

  // ─── 11. Mejor callar que mentir ───
  {
    const c = RESULTADOS.casoUso;
    const s = nueva("CONTENIDO", "Resultados");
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

  // ─── 12. Mejora 2: fotos reales ───
  {
    const b = RESULTADOS.baseline, m1 = RESULTADOS.mejora1, m2 = RESULTADOS.mejora2;
    const s = nueva("CONTENIDO", "Resultados");
    s.addText("Mejora 2: fotos reales, casi el doble", { placeholder: "title" });
    tarjeta(s, 0.6, 1.8, 5.0, 4.8);
    s.addChart(pres.charts.BAR, [{ name: "mAP50-95", labels: ["Baseline", "Mejora 1", "Mejora 2"],
      values: [b.valPropia960, m1.valPropia960, m2.valPropia960] }], {
      ...opcionesGrafico("mAP50-95 · val propia (960)"), x: 0.7, y: 1.95, w: 4.8, h: 4.5, barDir: "col", barGapWidthPct: 50,
      chartColors: [GRIS_V, GRIS_V, BOSQUE], showLegend: false, showValue: true, dataLabelPosition: "outEnd",
      dataLabelColor: BOSQUE, dataLabelFormatCode: "0.000", valAxisMaxVal: 0.5, valAxisMinVal: 0, valAxisMajorUnit: 0.1,
      valAxisLabelFormatCode: "0.0",
    });
    // Tabla del caso de uso (23 originales de val propia, con reglas, umbral 0,25)
    tarjeta(s, 5.9, 1.8, 6.83, 3.55);
    T(s, "Caso de uso · 23 fotos · con reglas · umbral 0,25", { x: 6.15, y: 1.95, w: 6.4, h: 0.3, fontSize: 12, bold: true, color: MEDIO });
    const cx = [9.0, 10.15, 11.3]; // columnas de baseline, mejora 1 y mejora 2
    ["Baseline", "Mejora 1"].forEach((h, i) => T(s, h, { x: cx[i], y: 2.4, w: 1.1, h: 0.27, fontSize: 12, bold: true, color: MEDIO, align: "center", valign: "middle" }));
    const filas = [
      ["Fotos correctas", ["0/23", "0/23", "2/23"]],
      ["Errores silenciosos", ["30,4 %", "39,1 %", "13,0 %"]],
      ["Abstenciones", ["69,6 %", "60,9 %", "78,3 %"]],
      ["Confusiones 6↔9 (cajas)", ["5", "4", "0"]],
    ];
    filas.forEach(([n, v], r) => {
      const y = 2.75 + r * 0.6;
      T(s, n, { x: 6.15, y, w: 2.8, h: 0.5, fontSize: 13, bold: true, valign: "middle" });
      v.forEach((c, i) => T(s, c, { x: cx[i], y, w: 1.1, h: 0.5, fontSize: 16, bold: i === 2, fontFace: i === 2 ? FX : F, align: "center", valign: "middle" }));
    });
    marcoDeteccion(s, cx[2] - 0.05, 2.7, 1.2, 2.5, "mejora 2");
    // Val pública y elección
    tarjeta(s, 5.9, 5.55, 6.83, 1.05, CLARO);
    T(s, [{ text: "Val pública aumentada: ", options: { bold: true } }, { text: `${num(b.valPublicaAum960)} → ${num(m1.valPublicaAum960)} → ${num(m2.valPublicaAum960)}`, options: { breakLine: true } },
      { text: "Mejora 5 (elegida): ", options: { bold: true } }, { text: `${num(RESULTADOS.mejora5.valPropia960)} en val propia` }],
      { x: 6.15, y: 5.55, w: 6.4, h: 1.05, fontSize: 13, valign: "middle", paraSpaceAfter: 4 });
  }

  // ─── 13. Curva callar o equivocarse ───
  {
    const s = nueva("CONTENIDO", "Resultados");
    s.addText("El umbral solo cambia cómo falla", { placeholder: "title" });
    const ih = 4.7, iw = ih * 1800 / 1100; // la figura mide 1800 x 1100 px
    tarjeta(s, 0.6, 1.8, iw + 0.2, ih + 0.2, BLANCO);
    s.addImage({ path: A("curva_callar_equivocarse.png"), x: 0.7, y: 1.9, w: iw, h: ih,
      altText: "Curva del efecto del umbral de confianza en errores silenciosos, abstenciones y fotos correctas de los tres modelos" });
    const x0 = 0.6 + iw + 0.2 + 0.35, w0 = 12.73 - x0;
    T(s, "0,25", { x: x0 + 0.15, y: 2.05, w: w0 - 0.3, h: 1.0, fontSize: 54, fontFace: FX, valign: "middle" });
    marcoDeteccion(s, x0, 2.0, w0, 1.1, "umbral elegido");
    T(s, "Subir el umbral da más fotos correctas, pero también más errores silenciosos.", { x: x0, y: 3.5, w: w0, h: 1.2, fontSize: 14, color: NEGRO_V });
    T(s, "Bajarlo calla más y miente menos. Nos quedamos en 0,25.", { x: x0, y: 4.8, w: w0, h: 0.9, fontSize: 14, bold: true });
  }

  // ─── 14. Lo que no funcionó ───
  {
    const m3 = RESULTADOS.mejora3, m4 = RESULTADOS.mejora4, g = RESULTADOS.m3_1280, m5 = RESULTADOS.mejora5;
    const s = nueva("CONTENIDO", "Resultados");
    s.addText("Lo que no funcionó, y lo que viene", { placeholder: "title" });
    const items = [
      [fa.FaBan, "R5: esquina contradictoria", "2 de 3", "aciertos", "Quitó una QH real. Lección: no jugarse una carta real por quitar un aviso."],
      [fa.FaClone, "TTA (promediar versiones)", "7,3 FPS", "más lento", "El 100 % acaba en abstención. Lección: más cajas no es mejor."],
      [fa.FaSyncAlt, "Mejora 4: giros ±10°", num(m4.valPropia960, 3), "val propia (0,362)", "Cajas más holgadas. Lección: girar agranda las cajas de las esquinas."],
      [fa.FaExpand, "Predecir a 1280 px", num(g.silenciosos, 1) + " %", "errores silenciosos", "Empate en mAP (0,365) y errores del 13 % al 35 %. Lección: callar menos no compensa."],
    ];
    for (let i = 0; i < 4; i++) {
      const [ic, tit, big, et, txt] = items[i];
      const x = 0.6 + i * 3.077;
      tarjeta(s, x, 1.8, 2.9, 3.55, BLANCO);
      await circuloIcono(s, ic, x + 0.2, 1.95, 0.6);
      T(s, tit, { x: x + 0.9, y: 1.95, w: 1.9, h: 0.6, fontSize: 13, bold: true, valign: "middle" });
      T(s, big, { x: x + 0.25, y: 2.85, w: 2.5, h: 0.7, fontSize: 32, fontFace: FX, valign: "middle" });
      marcoDeteccion(s, x + 0.15, 2.8, 2.6, 0.8, et);
      T(s, txt, { x: x + 0.25, y: 3.8, w: 2.45, h: 1.45, fontSize: 12, color: NEGRO_V });
    }
    // Mejora 3 superada y mejora 5 elegida
    tarjeta(s, 0.6, 5.55, 6.0, 1.05, CLARO);
    T(s, [{ text: "Superada: mejora 3 (960 px)", options: { bold: true, breakLine: true } },
      { text: `val propia ${num(m3.valPropia960, 3)} · ${m3.correctas} fotos correctas · ${m3.fps} FPS` }],
      { x: 0.85, y: 5.55, w: 5.5, h: 1.05, fontSize: 14, valign: "middle", paraSpaceAfter: 4 });
    tarjeta(s, 6.73, 5.55, 6.0, 1.05, CLARO);
    await circuloIcono(s, fa.FaCheck, 6.95, 5.77, 0.6);
    T(s, [{ text: "Elegida: mejora 5", options: { bold: true, breakLine: true } },
      { text: `20 variantes por foto, sin giros · ${m5.correctas} correctas, más errores silenciosos (${num(m5.silenciosos, 1)} %)` }], { x: 7.75, y: 5.55, w: 2.9, h: 1.05, fontSize: 13, valign: "middle", paraSpaceAfter: 4 });
    valor(s, m5.valPropia960, (v) => num(v, 3), 10.7, 5.6, 1.9, 0.95, 24);
  }

  // ─── 15. Lógica del juego ───
  {
    const s = nueva("CONTENIDO", "App y demo");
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
      ["92", "pruebas automáticas (tests)", 6.815],
    ];
    franja.forEach(([n, t, x]) => {
      tarjeta(s, x, 5.15, 5.915, 1.45, CLARO);
      T(s, n, { x: x + 0.4, y: 5.3, w: 2.6, h: 1.15, align: "center", fontSize: 40, fontFace: FX, valign: "middle" });
      T(s, t, { x: x + 3.1, y: 5.3, w: 2.5, h: 1.15, fontSize: 14, valign: "middle" });
    });
    marcoDeteccion(s, 0.8, 5.3, 2.6, 1.15, "votación");
    marcoDeteccion(s, 7.215, 5.3, 2.6, 1.15, "tests");
  }

  // ─── 16. La app ───
  {
    const s = nueva("CONTENIDO", "App y demo");
    s.addText("El móvil ve, el portátil decide, sin internet", { placeholder: "title" });
    tarjeta(s, 0.6, 1.95, 5.2, 2.35);
    await circuloIcono(s, fa.FaMobileAlt, 0.9, 2.2, 0.7);
    T(s, "Móvil", { x: 1.8, y: 2.2, w: 3.8, h: 0.7, fontSize: 20, bold: true, valign: "middle" });
    T(s, "Hace la foto: webcam del Pixel por USB, o web instalable (PWA) por wifi", { x: 0.9, y: 3.15, w: 4.7, h: 1.0, fontSize: 14, color: NEGRO_V });
    tarjeta(s, 7.53, 1.95, 5.2, 2.35);
    await circuloIcono(s, fa.FaLaptop, 7.83, 2.2, 0.7);
    T(s, "Portátil", { x: 8.73, y: 2.2, w: 3.8, h: 0.7, fontSize: 20, bold: true, valign: "middle" });
    T(s, "Ejecuta YOLO, las reglas y el juego", { x: 7.83, y: 3.15, w: 4.7, h: 1.0, fontSize: 14, color: NEGRO_V });
    marcoDeteccion(s, 7.43, 1.85, 5.4, 2.55, "sin internet");
    T(s, "USB o wifi", { x: 5.85, y: 2.45, w: 1.63, h: 0.5, fontSize: 12, bold: true, align: "center", valign: "middle" });
    s.addShape(pres.ShapeType.rightArrow, { x: 6.2, y: 3.1, w: 0.9, h: 0.35, fill: { color: LILA }, line: { color: LILA, width: 0 } });
    const extra = [
      [fa.FaDice, "Lobby de casino", "Diseño oscuro, selector de juego y opciones solo de cada juego"],
      [fa.FaRegClone, "Blackjack resuelve", "Con 2+ cartas del crupier (S17): gana, pierde o empata; natural 3 a 2"],
      [fa.FaQuestionCircle, "«¿Por qué?» y tabla", "Monte Carlo, pot odds, outs y probabilidad de cada jugada al river"],
      [fa.FaVolumeUp, "Voz del navegador", "Dice la jugada en voz alta, para accesibilidad"],
    ];
    for (let i = 0; i < 4; i++) {
      const x = 0.6 + i * 3.077;
      tarjeta(s, x, 4.65, 2.9, 1.95, CLARO);
      await circuloIcono(s, extra[i][0], x + 0.2, 4.8, 0.55);
      T(s, extra[i][1], { x: x + 0.85, y: 4.8, w: 1.95, h: 0.55, fontSize: 13, bold: true, valign: "middle" });
      T(s, extra[i][2], { x: x + 0.2, y: 5.45, w: 2.55, h: 1.1, fontSize: 12, color: NEGRO_V });
    }
  }

  // ─── 17. Demo en directo ───
  {
    const s = nueva("CONTENIDO", "App y demo");
    s.addText("Demo en directo", { placeholder: "title" });
    const pasos = ["Foto con la webcam del Pixel (USB) de una mano de póker", "Resultado, explicación «¿Por qué?» y tabla de probabilidad", "Una mano de blackjack: la app resuelve contra el crupier"];
    pasos.forEach((p, i) => {
      const y = 1.9 + i * 1.6;
      tarjeta(s, 0.6, y, 7.4, 1.35);
      s.addShape(pres.ShapeType.ellipse, { x: 0.9, y: y + 0.325, w: 0.7, h: 0.7, fill: { color: BOSQUE }, line: { color: BOSQUE, width: 0 } });
      T(s, String(i + 1), { x: 0.9, y: y + 0.325, w: 0.7, h: 0.7, fontSize: 24, bold: true, color: SALVIA, align: "center", valign: "middle" });
      T(s, p, { x: 1.9, y, w: 5.9, h: 1.35, fontSize: 18, bold: true, valign: "middle" });
    });
    tarjeta(s, 8.4, 1.9, 4.33, 4.55, CLARO);
    await circuloIcono(s, fa.FaFilm, 8.7, 2.2, 0.8);
    T(s, "Plan B", { x: 9.7, y: 2.2, w: 2.8, h: 0.8, fontSize: 28, fontFace: FX, valign: "middle" });
    T(s, "Móvil por wifi con https si falla el USB. Y si falla todo: vídeo grabado y capturas.", { x: 8.7, y: 3.5, w: 3.75, h: 1.6, fontSize: 16, color: NEGRO_V });
    marcoDeteccion(s, 8.6, 5.3, 3.93, 0.8, "si algo falla");
    T(s, "wifi · vídeo", { x: 8.6, y: 5.3, w: 3.93, h: 0.8, fontSize: 20, bold: true, align: "center", valign: "middle" });
  }

  // ─── 18. Vídeo: acierto y fallo ───
  {
    const s = nueva("CONTENIDO", "App y demo");
    s.addText("Vídeo: un acierto y un fallo", { placeholder: "title" });
    // Fotograma de cada vídeo (vertical, sin deformar) a la izquierda y enlace a YouTube a la derecha
    [[0.7, "acierto", "video_acierto.jpg", 1080 / 1120, "https://youtube.com/shorts/EI-VAAr92N4",
      "Acierto: lee las 7 cartas de flop, turn y river y recomienda pasar (34 %)",
      "Fotograma final del vídeo de acierto: mano KC QH, mesa 8H AC 5D 7C JD, marcador con 34 % y PASAR"],
     [6.93, "fallo", "video_fallo.jpg", 1080 / 1470, "https://youtube.com/shorts/89AHG1ZHd48",
      "Fallo: cartas en abanico; el modelo ve 3 esquinas de A♦ y la regla R3 pide volver a enfocar",
      "Fotograma del vídeo de fallo: tres cajas AD, un 6/9 dudoso y el marcador VUELVE A ENFOCAR"]]
      .forEach(([x, et, img, aspecto, url, pie, alt]) => {
      tarjeta(s, x, 2.2, 5.7, 3.2, CLARO);
      const w = 3.2 * aspecto;
      s.addImage({ path: A(img), x, y: 2.2, w, h: 3.2, altText: alt });
      T(s, "Ver vídeo", { x: x + w + 0.2, y: 3.3, w: 5.5 - w, h: 0.5, fontSize: 20, bold: true, color: BOSQUE,
        hyperlink: { url, tooltip: "Abrir en YouTube" } });
      T(s, url.replace("https://", ""), { x: x + w + 0.2, y: 3.8, w: 5.5 - w, h: 0.6, fontSize: 11, color: MEDIO,
        hyperlink: { url } });
      marcoDeteccion(s, x - 0.1, 2.1, 5.9, 3.4, et);
      T(s, pie, { x: x - 0.1, y: 5.8, w: 5.9, h: 0.8, fontSize: 14, color: NEGRO_V });
    });
  }

  // ─── 19. Test final y FPS ───
  {
    const t = RESULTADOS.test;
    const s = nueva("CONTENIDO", "App y demo");
    s.addText("Test final: el examen se hace una sola vez", { placeholder: "title" });
    const pct = (v) => num(v, 1) + " %", dec = (v) => num(v, 3), ent = (v) => String(v);
    const pequenas = [["PRECISIÓN", t.precision, dec], ["RECALL", t.recall, dec], ["mAP50", t.mAP50, dec]];
    pequenas.forEach(([n, v, f], i) => {
      const x = 0.6 + i * 4.143;
      tarjeta(s, x, 1.8, 3.843, 1.5);
      T(s, n, { x: x + 0.3, y: 1.95, w: 3.2, h: 0.3, fontSize: 12, bold: true, color: MEDIO });
      valor(s, v, f, x + 0.3, 2.3, 3.2, 0.85, 40);
    });
    const grandes = [
      ["FOTOS TOTALMENTE CORRECTAS", t.fotosCorrectas, pct, "43 de 84 fotos originales · objetivo ≥ 80 %: no llegamos", "todas bien"],
      ["ERRORES SILENCIOSOS", t.silenciosos, pct, `con reglas; sin reglas ${num(t.silenciososSinReglas, 1)} % · confusiones 6↔9: ${t.confusiones69}`, "mejor callar"],
      ["FPS", t.fps, (v) => num(v, 1), "objetivo ≥ 3 · PyTorch en CPU libre (misma arquitectura en las mejoras 3 y 5) · ONNX y OpenVINO no son más rápidos", "≥ 3 FPS"],
    ];
    grandes.forEach(([n, v, f, nota, et], i) => {
      const x = 0.6 + i * 4.143;
      tarjeta(s, x, 3.5, 3.843, 3.1);
      T(s, n, { x: x + 0.3, y: 3.7, w: 3.3, h: 0.3, fontSize: 12, bold: true, color: MEDIO });
      valor(s, v, f, x + 0.45, 4.4, 3.0, 0.95, 54);
      marcoDeteccion(s, x + 0.3, 4.35, 3.2, 1.05, et);
      T(s, nota, { x: x + 0.3, y: 5.6, w: 3.3, h: 0.9, fontSize: 12, color: NEGRO_V });
    });
  }

  // ─── 20. Riesgo RIA ───
  {
    const s = nueva("CONTENIDO", "Cierre");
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

  // ─── 21. Cierre ───
  {
    const s = nueva("CIERRE", "Cierre");
    s.addText("Lo que hemos aprendido", { placeholder: "title" });
    const ideas = ["El salto de dominio manda y se cura con datos reales: 0,179 → 0,350 con 126 fotos",
      "Mejor callar que mentir: errores silenciosos del 100 % sin reglas al 22 % con la mejora 5 y reglas",
      "Medir con fotos propias por sesiones, y el test una sola vez"];
    ideas.forEach((t, i) => {
      const y = 1.9 + i * 1.1;
      s.addShape(pres.ShapeType.ellipse, { x: 0.6, y, w: 0.6, h: 0.6, fill: { color: SALVIA }, line: { color: SALVIA, width: 0 } });
      T(s, String(i + 1), { x: 0.6, y, w: 0.6, h: 0.6, fontSize: 18, bold: true, align: "center", valign: "middle" });
      T(s, t, { x: 1.5, y, w: 6.3, h: 0.9, fontSize: 16, color: SALVIA, valign: "top" });
    });
    tarjeta(s, 0.6, 5.35, 7.2, 1.25, NEGRO_V);
    T(s, "SIGUIENTE PASO", { x: 0.9, y: 5.55, w: 6.6, h: 0.3, fontSize: 12, bold: true, color: GRIS_V });
    T(s, "Más fotos reales y el modelo dentro del móvil", { x: 0.9, y: 5.95, w: 6.6, h: 0.4, fontSize: 18, bold: true, color: SALVIA });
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
