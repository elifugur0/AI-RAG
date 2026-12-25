const page = document.getElementById("page");

const flow = document.getElementById("flow");

const form = document.getElementById("form");

const input = document.getElementById("question");

const send = document.getElementById("send");

// sayfayı en alta kaydırma fonksiyonu
function scrollDown() {
  flow.scrollTop = flow.scrollHeight;
}

const bottomBar = document.getElementById("bottomBar");

// ana sayfadan sohbet görünümüne geçme fonksiyonu
function removeWelcome() {
  const k = document.getElementById("welcome");
  if (!k) return;
  bottomBar.insertBefore(form, bottomBar.firstChild);
  const city = document.getElementById("atlasMain");
  if (city) document.getElementById("cityBg").prepend(city);
  k.remove();
  document.body.classList.add("chat");
}

const chatKey = "ragChat";

// sohbeti saklama fonksiyonu
function saveChat(question, v, time) {
  try {
    const list = JSON.parse(sessionStorage.getItem(chatKey) || "[]");
    list.push({ question, v, time });
    sessionStorage.setItem(chatKey, JSON.stringify(list.slice(-20)));
  } catch {}
}

// saklanan sohbeti geri getirme fonksiyonu
function restoreChat() {
  let list = [];
  try {
    list = JSON.parse(sessionStorage.getItem(chatKey) || "[]");
  } catch {}
  if (!list.length) return;
  removeWelcome();
  for (const { question, v, time } of list) {
    const block = document.createElement("article");
    page.appendChild(block);
    renderAnswer(block, question, v, time, false);
    history.push({ question: v.full_question || question, answer: v.answerable ? v.answer || "" : "" });
  }
  scrollDown();
}

let pending = false;

let stopper = null;

const history = [];

// soruyu sunucuya gönderip cevabı okuma fonksiyonu
async function askOnce(question, block, signal) {
  const body = JSON.stringify({ question, history: history.slice(-2) });
  const headers = { "Content-Type": "application/json" };
  const response = await fetch("/api/askStream", { method: "POST", headers, body, signal });
  if (response.status === 404 || !response.body) {
    const old = await fetch("/api/ask", { method: "POST", headers, body, signal });
    const v = await old.json();
    if (!old.ok) throw new Error(v.error || "Server error");
    return v;
  }
  if (!response.ok) {
    const v = await response.json().catch(() => ({}));
    throw new Error(v.error || "Server error");
  }
  const reader = response.body.getReader(),
    decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let i;
    while ((i = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, i).trim();
      buffer = buffer.slice(i + 1);
      if (!line) continue;
      const e = JSON.parse(line);
      if (e.step === "done") return e.result;
      if (e.step === "error") throw new Error(e.error);
      progressStep(block, e);
    }
  }
  throw new Error("The answer was cut off");
}

// soru sorma fonksiyonu
async function ask(question) {
  question = question.trim();
  if (!question || pending) return;
  removeWelcome();
  const block = document.createElement("article");
  block.innerHTML = progressHtml(question);
  page.appendChild(block);
  showInCity([], new Map(), null, true);
  scanCity(true);
  scrollDown();
  input.value = "";
  autosize();
  pending = true;
  stopper = new AbortController();
  showStopButton(true);
  const t0 = performance.now();
  const clock = setInterval(() => {
    const c = block.querySelector(".clock");
    if (c) c.textContent = ((performance.now() - t0) / 1000).toFixed(1) + " s";
  }, 100);
  try {
    const v = await askOnce(question, block, stopper.signal);
    const time = ((performance.now() - t0) / 1000).toFixed(1);
    renderAnswer(block, question, v, time);
    history.push({ question: v.full_question || question, answer: v.answerable ? v.answer || "" : "" });
    saveChat(question, v, time);
  } catch (e) {
    if (e.name === "AbortError") {
      block.innerHTML = `<div class="question">${escapeHtml(question)}</div><div class="error">Stopped. You can edit the question and ask again.</div>`;
      input.value = question;
      autosize();
      return;
    }
    const message =
      e instanceof TypeError
        ? "Can't reach the server. Check that app.py is running in the terminal, then try again."
        : `${e.message}. Try again.`;
    block.innerHTML = `<div class="question">${escapeHtml(question)}</div><div class="error">${escapeHtml(message)}</div>`;
  } finally {
    clearInterval(clock);
    scanCity(false);
    pending = false;
    stopper = null;
    showStopButton(false);
    input.focus();
    scrollDown();
  }
}

const sendIcon = send.innerHTML;

const stopIcon = `<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>`;

// gönder butonunu durdur butonu yapma fonksiyonu
function showStopButton(on) {
  if (on) {
    send.innerHTML = stopIcon;
    send.setAttribute("aria-label", "Stop");
    send.title = "Stop";
    send.classList.add("stop");
  } else {
    send.innerHTML = sendIcon;
    send.setAttribute("aria-label", "Ask");
    send.title = "";
    send.classList.remove("stop");
  }
}

// soru kutusunu yazıya göre uzatma fonksiyonu
function autosize() {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 160) + "px";
}

// soru formunun olaylarını bağlama fonksiyonu
function connectForm() {
  form.addEventListener("submit", e => {
    e.preventDefault();
    if (!pending) ask(input.value);
  });
  send.addEventListener("click", e => {
    if (pending && stopper) {
      e.preventDefault();
      stopper.abort();
    }
  });
  input.addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      form.requestSubmit();
    }
  });
  input.addEventListener("input", autosize);
}
