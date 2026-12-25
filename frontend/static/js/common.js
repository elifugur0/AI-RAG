// yazıyı html'e güvenli şekilde koyma fonksiyonu
function escapeHtml(s) {
  return String(s ?? "").replace(
    /[&<>"']/g,
    c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]
  );
}

// uzun yazıyı kısaltma fonksiyonu
function shorten(s, n = 90) {
  s = String(s || "")
    .replace(/\s+/g, " ")
    .trim();
  if (s.length <= n) return s;
  const cut = s.slice(0, n);
  return cut.slice(0, Math.max(cut.lastIndexOf(" "), n - 20)).replace(/[\s.,;:—-]+$/, "") + "…";
}

// kaynağın adını verme fonksiyonu
function docName(k) {
  return k.source_name || k.doc_id || "Source";
}

// sayfa etiketi yazma fonksiyonu
function pageLabel(k) {
  if (!k.page_start) return "";
  return !k.page_end || k.page_end === k.page_start
    ? `p. ${k.page_start}`
    : `pp. ${k.page_start}-${k.page_end}`;
}

// bölümün son başlığını alma fonksiyonu
function lastHeading(k) {
  const p = String(k.section || "").split(" > ");
  return p[p.length - 1] || "";
}

// atıf etiketi oluşturma fonksiyonu
function citationLabel(k) {
  return [docName(k), pageLabel(k)].filter(Boolean).join(", ");
}

// kaynak etiketini okunur yapma fonksiyonu
function prettyLabel(s) {
  const p = String(s).split(" | ");
  if (p.length < 2) return s;
  const heading = p[1].split(" > ").pop();
  const page = p.find(x => /^s\. /.test(x));
  return `${p[0]}, ${heading}${page && page !== p[1] ? ` (${page})` : ""}`;
}
