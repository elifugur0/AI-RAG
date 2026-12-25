// cevaptaki kalın yazı ve listeleri html'e çevirme fonksiyonu
function markdown(text) {
  text = String(text || "").replace(/\\\(|\\\)|\\\[|\\\]/g, "");
  const lines = escapeHtml(text).split(/\n/);
  let html = "",
    list = null;
  const close = () => {
    if (list) {
      html += `</${list}>`;
      list = null;
    }
  };
  for (let s of lines) {
    s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/\*(.+?)\*/g, "<em>$1</em>");
    let m;

    if ((m = s.match(/^\s*[-•]\s+(.*)/))) {
      if (list !== "ul") {
        close();
        html += "<ul>";
        list = "ul";
      }
      html += `<li>${m[1]}</li>`;
    } else if ((m = s.match(/^\s*(\d+)[.)]\s+(.*)/))) {
      if (list !== "ol") {
        close();
        html += `<ol start="${m[1]}">`;
        list = "ol";
      }
      html += `<li>${m[2]}</li>`;
    } else if (s.trim() === "") {
      continue;
    } else {
      close();
      html += `<p>${s}</p>`;
    }
  }
  close();
  return html;
}

// pdf açma linki oluşturma fonksiyonu
function pdfLink(k) {
  const file = k.file || (sourceList.find(b => b.doc_id === k.doc_id) || {}).file;
  if (!file) return "";
  const page = k.page_start ? `#page=${k.page_start}` : "";
  return `<a class="pdf" href="/static/pdfs/${encodeURIComponent(file)}${page}" target="_blank" rel="noopener" data-file="${escapeHtml(file)}" data-page="${k.page_start || ""}" data-title="${escapeHtml(docName(k))}" data-sub="${escapeHtml(k.section || "")}">Open PDF${k.page_start ? `, p. ${k.page_start}` : ""}</a>`;
}

// arama puanlarını rozet olarak gösterme fonksiyonu
function scoreBadges(k) {
  let html = "";
  if (typeof k.dense_score === "number") {
    html += `<span class="score dense" title="Dense (embedding) similarity">Dense ${k.dense_score.toFixed(2)}</span>`;
  }
  if (typeof k.rerank_score === "number") {
    html += `<span class="score rerank" title="Reranker score">Rerank ${k.rerank_score.toFixed(2)}</span>`;
  }
  if (!html) {
    return "";
  }
  return `<span class="scores">${html}</span>`;
}

// kaynak kutusu oluşturma fonksiyonu
function sourceHtml(k, i) {
  const kind = k.source_type ? `<span class="kind">${escapeHtml(k.source_type)}</span>` : "";
  if (!k.texts) k.texts = [String(k.text || "")];
  return `<div class="source" data-i="${i}">
    <div class="top">${k.cited ? `<span class="no">${i + 1}</span>` : ""}<span class="where">${escapeHtml(pageLabel(k) || "source")}</span><span class="doc">${escapeHtml(docName(k))}</span>${kind}${scoreBadges(k)}${pdfLink(k)}</div>
    ${k.section ? `<div class="heading">${escapeHtml(shorten(k.section, 160))}</div>` : ""}
  </div>`;
}

// numaranın ait olduğu cümleyi bulma fonksiyonu
function refSentence(b) {
  const box = b.closest("p, li") || b.parentElement;
  const refs = [...box.querySelectorAll("button.ref")];
  const copy = box.cloneNode(true);
  copy.querySelectorAll("button.ref").forEach((r, i) => r.replaceWith(`⟦${i}⟧`));
  const before = copy.textContent
    .split(`⟦${refs.indexOf(b)}⟧`)[0];
  const text = before
    .replace(/⟦\d+⟧/g, "")
    .trim()
    .replace(/[.!?;:]+$/, "");
  const parts = text
    .split(/(?<=[.!?])\s+/)
    .map(x => x.trim())
    .filter(Boolean);

  // önceki cümlenin kendi numarası yoksa bu numara ikisini de kapsar
  const last = parts[parts.length - 1] || "";
  const head = before.slice(0, before.lastIndexOf(last.slice(0, 20)));

  return {
    shared: parts.length > 1 && !/⟧[.!?;:]?\s*$/.test(head),
    sentence: parts[parts.length - 1] || "",
    previous: parts.length > 1 ? parts[parts.length - 2] : ""
  };
}

// cümleyi boyatıp pdf'te gösterme fonksiyonu
async function showInPdf(b, sources, takeFocus = true) {
  const k = sources[Number(b.dataset.n) - 1];
  if (!k) return;
  const file = k.file || (sourceList.find(x => x.doc_id === k.doc_id) || {}).file;
  if (!file) return;
  b.classList.add("waiting");
  try {
    const res = await fetch("/api/highlight", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...refSentence(b),
        file,
        text: k.text,
        page_start: k.page_start,
        page_end: k.page_end
      })
    });
    const v = await res.json();
    if (v.highlight)
      openPdf(
        file,
        v.page,
        docName(k),
        lastHeading(k),
        `/highlighted/${v.highlight}.pdf`,
        takeFocus,
        v.real_page,
        "",
        v.top
      );
    else
      openPdf(
        file,
        k.page_start,
        docName(k),
        lastHeading(k),
        "",
        takeFocus,
        null,
        "This section was searched and used as a source; there is no single sentence to highlight."
      );
  } catch {
    openPdf(file, k.page_start, docName(k), lastHeading(k), "", takeFocus);
  } finally {
    b.classList.remove("waiting");
  }
}

// cevap kartı oluşturma fonksiyonu
function cardHtml(label, body) {
  return `<section class="acard"><div class="acard-head"><span>ANSWER</span>${label}</div><div class="acard-body">${body}</div></section>`;
}

// cevaptaki numaraları butona çevirme fonksiyonu
function refButtons(answer, sourceCount) {
  return markdown(answer).replace(/\[(\d+)\]/g, (match, n) =>
    Number(n) >= 1 && Number(n) <= sourceCount
      ? `<button type="button" class="ref" data-n="${n}" title="Show where this comes from in the PDF">${n}</button>`
      : match
  );
}

// cevaplanan soru görünümü fonksiyonu
function answeredHtml(v) {
  const sources = (v.sources || []).map(k => ({ ...k }));
  const citeCount = v.citation_count ?? sources.length;
  let body = `<div class="answer">${refButtons(v.answer, sources.length)}</div>`;
  if (v.cache)
    body += `<div class="cache-note">Reused the answer to a similar earlier question: “${escapeHtml(v.cache.old_question || "")}”</div>`;
  const citations = sources
    .slice(0, citeCount)
    .map(
      (k, i) =>
        `<button type="button" data-n="${i + 1}" title="Open this source in the PDF"><b>${i + 1}</b>${escapeHtml(citationLabel(k))}</button>`
    )
    .join("");
  body += `<div class="citations">${citations}</div>`;
  const summary = `${sources.length} source sections consulted${citeCount < sources.length ? `, ${citeCount} cited` : ""}`;
  return (
    cardHtml(`<span class="ok">ANSWERABLE ✓</span>`, body) +
    `<details class="sources"><summary>${summary}</summary>${sources.map(sourceHtml).join("")}</details>`
  );
}

// kaynakta olmayan soru görünümü fonksiyonu
function refusedHtml(v) {
  const searched = [...new Set(v.retrieved_labels || [])].slice(0, 5);
  const list = searched.length
    ? `<div class="searched">Searched: ${escapeHtml(searched.map(prettyLabel).join(", "))}</div>`
    : "";
  return cardHtml(
    `<span class="no-answer">NOT IN THE SOURCES</span>`,
    `<div class="refused"><b>The sources don't give a clear answer to this.</b>${escapeHtml(v.reason || "")}<small>Try asking more specifically, or name the model or method you mean.</small>${list}</div>`
  );
}

// arama adımları listesi fonksiyonu
function stepsHtml(question, v) {
  const steps = [`<p><b>Understood as:</b> ${escapeHtml(v.full_question || question)}</p>`];
  if (v.search_query) steps.push(`<p>${escapeHtml(v.search_query)}</p>`);
  steps.push(`<p><b>Search:</b> fine-tuned bge-m3 (meaning) + BM25 (keywords), merged and re-ranked</p>`);
  if (v.answerable)
    steps.push(
      `<p><b>Result:</b> ${v.chunks_checked ?? (v.sources || []).length} passages read, ${v.citation_count ?? "?"} sources cited</p>`
    );
  else steps.push(`<p><b>Result:</b> the passages found did not answer the question</p>`);
  if (v.cache) steps.push(`<p><b>Cache:</b> answered from a saved earlier answer</p>`);
  return `<details class="steps"><summary>Search steps</summary><div>${steps.join("")}</div></details>`;
}

// kullanılan dokümanları bulma fonksiyonu
function citedDocs(v) {
  const cited = new Map();
  if (!v.answerable) return cited;
  const found = v.sources || [];
  found.slice(0, v.citation_count ?? found.length).forEach((k, i) => {
    if (!k.doc_id) return;
    if (!cited.has(k.doc_id)) cited.set(k.doc_id, []);
    cited.get(k.doc_id).push(i + 1);
  });
  return cited;
}

// cevabın kaynaklarını şehirde yakma fonksiyonu
function lightCity(block, v, instant) {
  const found = (v.sources || []).map(k => k.doc_id).filter(Boolean);
  showInCity(found, citedDocs(v), n => {
    const b = block.querySelector(`.citations button[data-n="${n}"]`);
    if (b) b.click();
  }, instant);
}

// cevaptaki butonları bağlama fonksiyonu
function connectButtons(block, sources) {
  block
    .querySelectorAll(".answer button.ref")
    .forEach(b => b.addEventListener("click", () => showInPdf(b, sources)));
  block.querySelectorAll(".citations button").forEach(b =>
    b.addEventListener("click", () => {
      const ref = block.querySelector(`.answer button.ref[data-n="${b.dataset.n}"]`);
      const k = sources[Number(b.dataset.n) - 1];
      if (ref) showInPdf(ref, sources);
      else if (k) openPdf(k.file, k.page_start, docName(k), lastHeading(k));
    })
  );
}

// cevabı ekrana basma fonksiyonu
function renderAnswer(block, question, v, time, autoOpen = true) {
  block.innerHTML =
    `<div class="question">${escapeHtml(question)}</div>` +
    (v.answerable ? answeredHtml(v) : refusedHtml(v)) +
    stepsHtml(question, v) +
    `<div class="time">${time} s</div>`;
  lightCity(block, v, !autoOpen);
  connectButtons(block, v.sources || []);
  const firstRef = block.querySelector(".answer button.ref");
  if (autoOpen && firstRef && innerWidth >= 1100 && !document.querySelector(".modal.show"))
    showInPdf(firstRef, v.sources || [], false);
}
