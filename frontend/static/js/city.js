// deck.gl ile 3D bilgi şehri: her kaynak bir bina
const regionNames = ["ML & DEEP LEARNING", "LLMs", "RAG & HALLUCINATION", "PROMPTING"];
const regionColors = [[232, 176, 75], [240, 120, 85], [229, 103, 154], [140, 196, 106]];
const foundColor = [25, 200, 255];
const citedColor = [125, 249, 255];

const box = document.getElementById("atlasMain");

let buildings = [];
let regionTitles = [];
let found = new Set();
let used = new Map();
let onPick = null;
let searching = false;
let sweepAngle = 0;
let hovering = false;
let dragging = false;
let view = { target: [0, 0, 0], rotationX: 35, rotationOrbit: 0, zoom: 0 };
const stopMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const cityMap = new deck.Deck({
  parent: box,
  views: new deck.OrbitView(),
  viewState: view,
  onViewStateChange: ({ viewState }) => {
    view = viewState;
    cityMap.setProps({ viewState: view });
  },
  onHover: ({ object }) => {
    hovering = Boolean(object && object.doc);
  },
  onDragStart: () => {
    dragging = true;
  },
  onDragEnd: () => {
    dragging = false;
  },
  controller: { scrollZoom: false, doubleClickZoom: false },
  layers: [],
  getTooltip: showInfo,
  onClick: openBuilding,
  onResize: fitCity
});

// pdf.html'deki listeden her pdf'in mahallesini okuma 
function readRegions() {
  const places = {};
  for (const item of document.querySelectorAll("#pdfList li")) {
    const name = item.dataset.mahalle.toUpperCase();
    places[item.dataset.doc] = regionNames.findIndex(region => region.toUpperCase() === name);
  }
  return places;
}

// her kaynağa mahallesinde bir yer verme 
function loadCity(list) {
  buildings = [];
  regionTitles = [];
  const places = readRegions();
  for (let region = 0; region < regionNames.length; region++) {
    const docs = list.filter(doc => (places[doc.doc_id] ?? 1) === region);
    if (!docs.length) {
      continue;
    }
    const angle = region / regionNames.length * Math.PI * 2;
    const centerX = Math.cos(angle) * 250;
    const centerY = Math.sin(angle) * 250;
    const columns = Math.ceil(Math.sqrt(docs.length));
    for (let i = 0; i < docs.length; i++) {
      const x = centerX + (i % columns - (columns - 1) / 2) * 24;
      const y = centerY + (Math.floor(i / columns) - (columns - 1) / 2) * 24;
      const height = 10 + Math.sqrt(docs[i].passages || 20) * 4;
      buildings.push({ doc: docs[i], region, x, y, height });
    }
    regionTitles.push({
      text: regionNames[region] + " · " + docs.length,
      position: [centerX, centerY, 130],
      color: regionColors[region]
    });
  }
  draw();
}

// binanın rengini seçme fonksiyonu
function buildingColor(building) {
  const id = building.doc.doc_id;
  if (used.has(id)) {
    return citedColor;
  }
  if (found.has(id)) {
    return foundColor;
  }
  if (found.size) {
    return [...regionColors[building.region], 90];
  }
  return regionColors[building.region];
}

// binanın boyunu belirleme fonksiyonu
function buildingHeight(building) {
  const id = building.doc.doc_id;
  if (used.has(id)) {
    return building.height + 70;
  }
  if (found.has(id)) {
    return building.height + 20;
  }
  return building.height;
}

// platformu, binaları ve yazıları çizme fonksiyonu
function draw() {
  const platform = new deck.SolidPolygonLayer({
    id: "platform",
    data: [makeCircle(430)],
    getPolygon: points => points,
    getFillColor: [22, 27, 61]
  });

  const sweep = new deck.SolidPolygonLayer({
    id: "sweep",
    data: searching ? [makeSlice(430, sweepAngle)] : [],
    getPolygon: points => points,
    getFillColor: [...foundColor, 90],
    parameters: { depthCompare: "always" }
  });

  const beams = new deck.ColumnLayer({
    id: "beams",
    data: buildings.filter(building => used.has(building.doc.doc_id)),
    getPosition: building => [building.x, building.y, buildingHeight(building)],
    getElevation: 110,
    getFillColor: [...foundColor, 140],
    radius: 4,
    extruded: true
  });

  const towers = new deck.ColumnLayer({
    id: "buildings",
    data: buildings,
    getPosition: building => [building.x, building.y, 1],
    getElevation: buildingHeight,
    getFillColor: buildingColor,
    radius: 11,
    diskResolution: 4,
    angle: 45,
    extruded: true,
    pickable: true,
    autoHighlight: true,
    updateTriggers: { getElevation: [found, used], getFillColor: [found, used] }
  });

  const titles = new deck.TextLayer({
    id: "titles",
    data: regionTitles,
    getPosition: title => title.position,
    getText: title => title.text,
    getColor: title => title.color,
    getSize: 12,
    fontWeight: "bold",
    fontFamily: "IBM Plex Mono, monospace",
    characterSet: "auto",
    background: true,
    getBackgroundColor: [11, 14, 36, 220],
    backgroundPadding: [6, 3],
    parameters: { depthCompare: "always" }
  });

  const numbers = new deck.TextLayer({
    id: "numbers",
    data: buildings.filter(building => used.has(building.doc.doc_id)),
    getPosition: building => [building.x, building.y, buildingHeight(building) + 125],
    getText: building => used.get(building.doc.doc_id).join(", "),
    getSize: 12,
    characterSet: "auto",
    background: true,
    getBackgroundColor: [255, 255, 255],
    parameters: { depthCompare: "always" }
  });

  cityMap.setProps({ layers: [platform, sweep, towers, beams, titles, numbers] });
}

// yuvarlak platformun köşe noktalarını hesaplama 
function makeCircle(radius) {
  const points = [];
  for (let i = 0; i < 64; i++) {
    const angle = i / 64 * Math.PI * 2;
    points.push([Math.cos(angle) * radius, Math.sin(angle) * radius]);
  }
  return points;
}

// arama ışığının dilim şeklini hesaplama 
function makeSlice(radius, start) {
  const points = [[0, 0, 2]];
  for (let i = 0; i <= 12; i++) {
    const angle = start + i / 12 * 0.9;
    points.push([Math.cos(angle) * radius, Math.sin(angle) * radius, 2]);
  }
  return points;
}

// şehri döndürme ve arama ışığını oynatma
function animate() {
  if (!stopMotion && !hovering && !dragging) {
    view = { ...view, rotationOrbit: view.rotationOrbit + 0.1 };
    cityMap.setProps({ viewState: view });
  }
  if (searching) {
    sweepAngle += 0.05;
    draw();
  }
  requestAnimationFrame(animate);
}

// şehri ekrana sığdırma fonksiyonu
function fitCity({ width, height }) {
  if (!width || !height) {
    return;
  }
  const chat = document.body.classList.contains("chat");
  const left = chat && width > 900 ? Math.min(660, width * 0.56) : 0;
  // ana sayfada şehri arama kutusunun üstünde kalacak kadar yukarı kaydır
  const shift = chat ? 0 : height * 0.11;
  const zoom = Math.log2(Math.min((width - left) / 900, height / (chat ? 760 : 900)));
  view = { ...view, zoom };
  cityMap.setProps({
    views: new deck.OrbitView({ x: left, y: -2 * shift, width: width - left, height: height + 2 * shift }),
    viewState: view
  });
}

// farenin üstündeki binanın bilgisini gösterme
function showInfo({ object }) {
  if (!object || !object.doc) {
    return null;
  }
  const doc = object.doc;
  return {
    text: doc.title + "\n" + (doc.passages || "?") + " passages · " + regionNames[object.region]
  };
}

// tıklanan binanın kaynağını açma
function openBuilding({ object }) {
  if (!object || !object.doc) {
    return;
  }
  const doc = object.doc;
  const cited = used.get(doc.doc_id);
  if (cited && onPick) {
    onPick(cited[0]);
  } else if (doc.file) {
    openPdf(doc.file, null, doc.title, doc.type !== "makale" ? doc.chapter : String(doc.year || ""));
  }
}

const exampleQuestions = [
  "Why divide attention scores by √dₖ?",
  "How does LoRA stay so cheap?",
  "RLHF vs Constitutional AI: what's the difference?"
];

// örnek soruları ekleme fonksiyonu
function addExamples() {
  const exampleBox = document.getElementById("examples");
  if (!exampleBox) return;
  for (const text of exampleQuestions) {
    const b = document.createElement("button");
    b.className = "example";
    b.type = "button";
    b.textContent = text;
    b.addEventListener("click", () => ask(text));
    exampleBox.appendChild(b);
  }
}

// cevapta bulunan kaynakları yakma 
function showInCity(foundList, usedMap, pickHandler) {
  found = new Set(foundList);
  used = usedMap;
  onPick = pickHandler || null;
  draw();
}

// arama ışığını açıp kapatma 
function scanCity(on) {
  searching = on;
  draw();
}

window.loadCity = loadCity;
window.showInCity = showInCity;
window.scanCity = scanCity;
window.addExamples = addExamples;
animate();
