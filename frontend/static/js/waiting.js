// bekleme ızgarasının değerlerini üretme fonksiyonu
function attentionWeights(n) {
  const w = [];
  for (let r = 0; r < n; r++) {
    w.push([]);
    for (let c = 0; c < n; c++) {
      const near = Math.exp(-Math.abs(r - c) * 0.9);
      const far = (r * 7 + c * 13) % 11 === 0 ? 0.55 : 0;
      w[r].push(Math.min(1, Math.max(0.1, near + far)));
    }
  }
  return w;
}

// bekleme ızgarasını oluşturma fonksiyonu
function attentionGrid(n = 5) {
  let h = "";
  attentionWeights(n).forEach((row, r) =>
    row.forEach((a, c) => {
      h += `<i data-a="${a.toFixed(2)}" style="animation-delay:${((r + c) * 0.09).toFixed(2)}s"></i>`;
    })
  );
  return `<span class="attention small" style="grid-template-columns:repeat(${n},1fr)" aria-hidden="true">${h}</span>`;
}

const progressSteps = [
  ["context", "Reading the chat context"],
  ["search", "Searching the sources", "fine-tuned bge-m3 + BM25"],
  ["rerank", "Re-ranking the best passages"],
  ["check", "Checking that the passages answer the question"],
  ["retry", "Searching once more with English terms"],
  ["write", "Writing the answer"]
];

// bekleme ekranını oluşturma fonksiyonu
function progressHtml(question) {
  const steps = progressSteps.map(
    ([id, text, note]) =>
      `<li data-s="${id}"${id === "context" || id === "retry" ? " hidden" : ""}><span>${text}</span><small>${note || ""}</small></li>`
  ).join("");
  return `<div class="question">${escapeHtml(question)}</div>
    <section class="acard searching">
      <div class="acard-head"><span>SEARCHING</span><span class="clock">0.0 s</span></div>
      <div class="loading">${attentionGrid()}<span class="now">Searching the sources</span></div>
      <div class="progress-grid">
        <div><ol class="psteps">${steps}</ol>
          <div class="psources"><div class="shimmer"></div><div class="shimmer" style="width:86%"></div><div class="shimmer" style="width:72%"></div></div></div>
      </div>
    </section>`;
}

// sunucudan gelen adımı ekrana yansıtma fonksiyonu
function progressStep(block, e) {
  const list = block.querySelector(".psteps");
  if (!list) return;
  if (e.step === "sources") {
    const seen = new Set(),
      rows = [];
    (e.sources || []).forEach(k => {
      const key = k.doc + "|" + k.section;
      if (!seen.has(key)) {
        seen.add(key);
        rows.push(k);
      }
    });

    scanCity(false);
    showInCity((e.sources || []).map(k => k.doc_id).filter(Boolean), new Map());
    const box = block.querySelector(".psources");
    box.innerHTML =
      `<div class="title">${rows.length} passages found</div>` +
      rows
        .map(
          (k, i) =>
            `<div class="psource" style="animation-delay:${i * 110}ms"><b>${escapeHtml(prettyLabel(k.doc))}</b><span>${escapeHtml(shorten(k.section || "", 80))}</span><em>${escapeHtml(k.page || "")}</em></div>`
        )
        .join("") +
      `<div class="pskel" style="margin-top:8px"><div class="shimmer"></div><div class="shimmer" style="width:92%"></div><div class="shimmer" style="width:64%"></div></div>`;
    scrollDown();
    return;
  }
  const li = list.querySelector(`[data-s="${e.step}"]`);
  if (!li) return;
  list.querySelectorAll("li.active").forEach(x => {
    x.classList.remove("active");
    x.classList.add("done");
  });
  li.hidden = false;
  li.classList.add("active");
  if (e.step === "rerank" && e.candidates)
    li.querySelector("small").textContent = `${e.candidates} candidates`;
  block.querySelector(".searching .now").textContent = li.querySelector("span").textContent;
}
