let readerPrevFocus = null;

// pdf penceresini veya panelini açma fonksiyonu
function openPdf(file, page, title, sub, srcUrl, takeFocus = true, realPage = null, note = "", top = null, popup = false) {
  readerPrevFocus = document.activeElement;
  const url = `${srcUrl || `/static/pdfs/${encodeURIComponent(file)}`}${page ? `#page=${page}` : ""}`;

  const real = realPage || page;
  const fullUrl = `/static/pdfs/${encodeURIComponent(file)}${real ? `#page=${real}` : ""}`;
  document.getElementById("readerTitle").textContent = title || file;
  const subEl = document.getElementById("readerSub");
  subEl.textContent = [shorten(sub), real ? `page ${real}` : ""].filter(Boolean).join(" · ");
  const noteEl = document.getElementById("readerNote");
  noteEl.textContent = note;
  noteEl.hidden = !note;
  document.getElementById("readerNewTab").href = fullUrl;
  showPdf(srcUrl || `/static/pdfs/${encodeURIComponent(file)}`, page, top);
  const o = document.getElementById("reader");
  o.classList.remove("hidden-behind");

  const side =
    !popup &&
    document.body.classList.contains("chat") &&
    innerWidth >= 1100 &&
    !document.querySelector(".modal.show");
  o.classList.toggle("side", side);
  o.classList.toggle("popup", popup);
  o.setAttribute("aria-modal", side ? "false" : "true");
  o.style.top = side
    ? `${Math.round(document.querySelector("header").getBoundingClientRect().bottom)}px`
    : "";
  document.body.classList.toggle("panel-open", side);
  o.classList.add("open");
  if (takeFocus || !side) o.querySelector("[data-close]").focus();
}

document.addEventListener("click", e => {
  const a = e.target.closest("a[data-file]");
  if (!a || e.metaKey || e.ctrlKey || e.shiftKey) return;
  e.preventDefault();
  const popup = a.classList.contains("pdf");
  openPdf(a.dataset.file, a.dataset.page, a.dataset.title, a.dataset.sub, "", true, null, "", null, popup);
});

const readerBox = document.querySelector("#reader .reader"),
  compactButton = document.getElementById("readerCompact");

// başlığı gizleyip gösterme fonksiyonu
function setCompact(compact) {
  readerBox.classList.toggle("compact", compact);
  compactButton.textContent = compact ? "Show title" : "Hide title";
  compactButton.setAttribute("aria-pressed", String(compact));
  try {
    localStorage.setItem("readerCompact", compact ? "1" : "0");
  } catch {}
}

try {
  setCompact(localStorage.getItem("readerCompact") === "1");
} catch {}

compactButton.addEventListener("click", () => setCompact(!readerBox.classList.contains("compact")));

const wideButton = document.getElementById("readerWide");

// pdf panelini genişletme fonksiyonu
wideButton.addEventListener("click", function () {
  const wide = document.body.classList.toggle("wide-reader");
  wideButton.textContent = wide ? "Narrow" : "Widen";
  wideButton.setAttribute("aria-pressed", String(wide));
  drawPages(null);
});

const zoomInput = document.getElementById("readerZoom");

const zoomValue = document.getElementById("readerZoomValue");

const zoomBox = document.getElementById("readerZoomBox");

const pagesBox = document.getElementById("readerPages");

let pdfDoc = null;

let zoomPercent = 100;

let drawnPercent = 100;

let drawCount = 0;

let zoomTimer = null;

let savedTop = null;

let savedLeft = null;

// pdf'teki yeri kaydetme fonksiyonu
function rememberPlace() {
  if (savedTop !== null || zoomBox.scrollHeight === 0) {
    return;
  }
  savedTop = zoomBox.scrollTop / zoomBox.scrollHeight;
  savedLeft = (zoomBox.scrollLeft + zoomBox.clientWidth / 2) / zoomBox.scrollWidth;
}

// kaydedilen yere dönme fonksiyonu
function restorePlace() {
  if (savedTop === null) {
    return;
  }
  zoomBox.scrollTop = savedTop * zoomBox.scrollHeight;
  zoomBox.scrollLeft = savedLeft * zoomBox.scrollWidth - zoomBox.clientWidth / 2;
}

if (window.pdfjsLib) {
  pdfjsLib.GlobalWorkerOptions.workerSrc = "/static/kutuphaneler/pdfjs/pdf.worker.min.js";
}

// pdf sayfalarını temizleme fonksiyonu
function clearPages() {
  drawCount = drawCount + 1;
  pdfDoc = null;
  pagesBox.innerHTML = "";
}

// pdf'i tarayıcının görüntüleyicisinde açma fonksiyonu
function showInFrame(url, page) {
  const frame = document.getElementById("readerFrame");
  pagesBox.style.display = "none";
  frame.style.display = "block";
  if (page) {
    frame.src = url + "#page=" + page;
  } else {
    frame.src = url;
  }
}

// pdf dosyasını yükleme fonksiyonu
async function showPdf(url, page, top) {
  if (!window.pdfjsLib) {
    showInFrame(url, page);
    return;
  }

  document.getElementById("readerFrame").style.display = "none";
  pagesBox.style.display = "block";
  clearPages();
  const myDraw = drawCount;

  try {
    const loaded = await pdfjsLib.getDocument(url).promise;
    if (myDraw !== drawCount) {
      return;
    }
    pdfDoc = loaded;
    await drawPages(Number(page) || 1, top);
  } catch (error) {
    console.log("pdf.js could not open the pdf", error);
    showInFrame(url, page);
  }
}

// pdf sayfalarını çizme fonksiyonu
async function drawPages(goPage, goTop) {
  if (!pdfDoc) {
    return;
  }
  drawCount = drawCount + 1;
  const myDraw = drawCount;

  if (!goPage) {
    rememberPlace();
  }

  const width = zoomBox.clientWidth - 32;
  const pixelRatio = window.devicePixelRatio || 1;

  const pages = [];
  for (let i = 1; i <= pdfDoc.numPages; i++) {
    const page = await pdfDoc.getPage(i);
    if (myDraw !== drawCount) {
      return;
    }
    const base = page.getViewport({ scale: 1 });
    const scale = (width / base.width) * (zoomPercent / 100);
    const viewport = page.getViewport({ scale: scale });

    const canvas = document.createElement("canvas");
    canvas.width = Math.floor(viewport.width * pixelRatio);
    canvas.height = Math.floor(viewport.height * pixelRatio);
    canvas.style.width = Math.floor(viewport.width) + "px";
    canvas.style.height = Math.floor(viewport.height) + "px";
    canvas.dataset.width = Math.floor(viewport.width);
    canvas.dataset.height = Math.floor(viewport.height);

    const box = document.createElement("div");
    box.className = "pdfPage";
    box.style.width = canvas.style.width;
    box.style.height = canvas.style.height;
    const textLayer = document.createElement("div");
    textLayer.className = "textLayer";
    textLayer.style.setProperty("--scale-factor", scale);
    box.appendChild(canvas);
    box.appendChild(textLayer);
    pages.push({ page: page, canvas: canvas, box: box, textLayer: textLayer, viewport: viewport });
  }

  pagesBox.innerHTML = "";
  for (const item of pages) {
    pagesBox.appendChild(item.box);
  }
  drawnPercent = zoomPercent;

  if (goPage) {
    const target = pages[Math.min(goPage, pages.length) - 1];
    zoomBox.scrollTop = target.box.offsetTop - 16;

    if (typeof goTop === "number") {
      const height = target.box.offsetHeight;
      zoomBox.scrollTop = target.box.offsetTop + goTop * height - zoomBox.clientHeight * 0.25;
    }
    zoomBox.scrollLeft = (zoomBox.scrollWidth - zoomBox.clientWidth) / 2;
  } else {
    restorePlace();
  }
  savedTop = null;
  savedLeft = null;

  for (const item of pages) {
    if (myDraw !== drawCount) {
      return;
    }
    const context = item.canvas.getContext("2d");
    await item.page.render({
      canvasContext: context,
      viewport: item.viewport,
      transform: [pixelRatio, 0, 0, pixelRatio, 0, 0]
    }).promise;

    try {
      const text = await item.page.getTextContent();
      if (myDraw !== drawCount) {
        return;
      }
      await pdfjsLib.renderTextLayer({
        textContentSource: text,
        container: item.textLayer,
        viewport: item.viewport,
        textDivs: []
      }).promise;
    } catch (error) {
      console.log("text layer could not be drawn", error);
    }
  }
}

// yakınlaştırma oranını uygulama fonksiyonu
function setZoom(percent) {
  zoomPercent = percent;
  zoomInput.value = percent;
  zoomValue.textContent = percent + "%";

  rememberPlace();
  for (const canvas of pagesBox.querySelectorAll("canvas")) {
    const factor = percent / drawnPercent;
    canvas.style.width = Math.floor(canvas.dataset.width * factor) + "px";
    canvas.style.height = Math.floor(canvas.dataset.height * factor) + "px";
    canvas.parentElement.style.width = canvas.style.width;
    canvas.parentElement.style.height = canvas.style.height;
  }
  for (const layer of pagesBox.querySelectorAll(".textLayer")) {
    layer.style.visibility = "hidden";
  }
  restorePlace();
  clearTimeout(zoomTimer);
  zoomTimer = setTimeout(function () {
    drawPages(null);
  }, 200);

  try {
    localStorage.setItem("readerZoom", String(percent));
  } catch {}
}

zoomInput.addEventListener("input", function () {
  setZoom(Number(zoomInput.value));
});

// iki parmakla yakınlaştırma fonksiyonu
function pinchZoom(percent) {
  const min = Number(zoomInput.min);
  const max = Number(zoomInput.max);
  percent = Math.round(Math.min(max, Math.max(min, percent)));
  if (percent !== zoomPercent) {
    setZoom(percent);
  }
}

zoomBox.addEventListener("wheel", function (e) {
  if (!e.ctrlKey) {
    return;
  }
  e.preventDefault();
  pinchZoom(zoomPercent * Math.exp(-e.deltaY * 0.01));
}, { passive: false });

let gestureStart = 100;

zoomBox.addEventListener("gesturestart", function (e) {
  e.preventDefault();
  gestureStart = zoomPercent;
});

zoomBox.addEventListener("gesturechange", function (e) {
  e.preventDefault();
  pinchZoom(gestureStart * e.scale);
});

zoomBox.addEventListener("gestureend", function (e) {
  e.preventDefault();
});

let resizeTimer = null;

window.addEventListener("resize", function () {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(function () {
    drawPages(null);
  }, 250);
});

try {
  const savedZoom = Number(localStorage.getItem("readerZoom"));
  if (savedZoom >= 100 && savedZoom <= 250) {
    zoomPercent = savedZoom;
    zoomInput.value = savedZoom;
    zoomValue.textContent = savedZoom + "%";
  }
} catch {}

const reader = document.getElementById("reader");

// açık yan paneli pencere açılırken gizleme fonksiyonu
function hideSidePanel() {
  if (reader.classList.contains("open") && reader.classList.contains("side")) {
    reader.classList.add("hidden-behind");
    document.body.classList.remove("panel-open");
  }
}

// yan paneli geri getirme fonksiyonu
function restoreSidePanel() {
  if (!reader.classList.contains("hidden-behind")) return;
  reader.classList.remove("hidden-behind");
  document.body.classList.add("panel-open");
}

// pdf penceresini kapatma fonksiyonu
function closeReader() {
  reader.classList.remove("open", "side", "popup");
  document.body.classList.remove("panel-open");
  document.getElementById("readerFrame").src = "about:blank";
  clearPages();
  if (readerPrevFocus) readerPrevFocus.focus();
}

// kütüphane ve nasıl çalışır pencereleri Bootstrap ile açılıyor
document.addEventListener("show.bs.modal", hideSidePanel);
document.addEventListener("hidden.bs.modal", restoreSidePanel);

reader.querySelector("[data-close]").addEventListener("click", closeReader);
reader.addEventListener("click", e => {
  if (e.target === reader) closeReader();
});
addEventListener("keydown", e => {
  if (e.key !== "Escape" || !reader.classList.contains("open") || reader.classList.contains("hidden-behind")) return;
  e.stopPropagation();
  closeReader();
}, true);
