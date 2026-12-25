// logoya basınca pencereleri kapatma fonksiyonu
function goHome(e) {
  if (e.metaKey || e.ctrlKey || e.shiftKey) return;
  e.preventDefault();
  document.querySelectorAll(".modal.show").forEach(m => bootstrap.Modal.getInstance(m).hide());
  input.focus();
}
