// sayfayı başlatma fonksiyonu
function startPage() {
  document.getElementById("questionSlot").appendChild(form);
  addEventListener("beforeunload", e => {
    if (pending) {
      e.preventDefault();
      e.returnValue = "";
    }
  });
  document.querySelectorAll('header a[href="/"]').forEach(a => a.addEventListener("click", goHome));
  connectForm();
  loadSources();
  addExamples();
  restoreChat();
  input.focus();
}

startPage();
