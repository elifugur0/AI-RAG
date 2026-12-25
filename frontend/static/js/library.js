const typeNames = { "kitap": "Textbook", "ders notu": "Lecture notes", "makale": "Paper" };

let sourceList = [];

// kütüphanede pdf kartı oluşturma fonksiyonu
function bookCard(b) {
  const sub = [b.type === "makale" ? b.year : b.chapter, typeNames[b.type] || b.type]
    .filter(Boolean)
    .join(", ");
  return `<div class="col"><a class="book" href="/static/pdfs/${encodeURIComponent(b.file)}" target="_blank" rel="noopener" data-file="${escapeHtml(b.file)}" data-title="${escapeHtml(b.title)}" data-sub="${escapeHtml(sub)}">
    <span class="cover"><img src="/cover/${encodeURIComponent(b.doc_id)}.png" alt="" loading="lazy"></span>
    <b>${escapeHtml(b.title)}</b><small>${escapeHtml(sub)}</small></a></div>`;
}

// yedek kaynak listesini alma fonksiyonu
function fetchBackupList() {
  return fetch("/static/sources.json").then(x => x.json());
}

// kaynak listesini sunucudan alma fonksiyonu
async function fetchSources() {
  try {
    const response = await fetch("/api/sources");
    return response.ok ? await response.json() : await fetchBackupList();
  } catch {
    return await fetchBackupList();
  }
}

// seçilen yerlere yazı koyma fonksiyonu
function setText(selector, value) {
  document.querySelectorAll(selector).forEach(s => (s.textContent = value));
}

// kaynak sayılarını ekrana yazma fonksiyonu
function showCounts(list) {
  const passages = list.reduce((n, d) => n + (d.passages || 0), 0);
  setText(".source-count", list.length);
  setText(".paper-count", list.filter(d => d.type === "makale").length);
  if (passages) setText(".passage-count", passages.toLocaleString("en").replace(/,/g, " "));
}

// kaynakları yükleyip kütüphane ve şehri doldurma fonksiyonu
async function loadSources() {
  try {
    sourceList = await fetchSources();
  } catch {
    return;
  }
  showCounts(sourceList);
  document.getElementById("shelf").innerHTML = sourceList.map(bookCard).join("");
  loadCity(sourceList);
}
