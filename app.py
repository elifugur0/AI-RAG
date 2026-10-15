import sys
from pathlib import Path

from flask import Flask, render_template, request


# --------------------------------------------------
# PROJE YOLLARI
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

RETRIEVAL_PATH = (
    PROJECT_ROOT
    / "src"
    / "retrieval"
)

if str(RETRIEVAL_PATH) not in sys.path:
    sys.path.append(
        str(RETRIEVAL_PATH)
    )


from retrieval_pipeline import ask_question


app = Flask(__name__)


@app.route(
    "/",
    methods=["GET", "POST"]
)
def index():

    question = ""
    result = None


    # Kullanıcı "Sor" butonuna bastığında
    if request.method == "POST":

        question = request.form.get(
            "question",
            ""
        ).strip()


        # Mevcut RAG sistemimizi çağırıyoruz.
        result = ask_question(
            question=question,
            chunking_method="semantic"
        )


    # HTML sayfasına verileri gönderiyoruz.
    return render_template(
        "index.html",
        question=question,
        result=result
    )




if __name__ == "__main__":

    # Mac'te 5000 portunu AirPlay kullandığı için 5001
    app.run(
        debug=True,
        use_reloader=False,
        port=5001
    )