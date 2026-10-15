import fitz
import json
from pathlib import Path


PDF_FOLDER = Path("data/pdfs")
PROCESSED_FOLDER = Path("data/processed")


def pdf_to_json(pdf_path):
    pdf_path = Path(pdf_path)

    document = fitz.open(pdf_path)

    pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text")

        page_data = {
            "page_number": page_number,
            "text": text.strip()
        }

        pages.append(page_data)

    document.close()


    law_number = pdf_path.stem

    result = {
        "file_name": pdf_path.name,
        "law_number": law_number,
        "total_pages": len(pages),
        "pages": pages
    }

    return result


def save_json(data, output_path):
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4
        )


def process_all_pdfs():


    pdf_files = sorted(
        PDF_FOLDER.glob("*.pdf")
    )

    if not pdf_files:
        print("PDF bulunamadı.")
        return

    print(
        f"Toplam {len(pdf_files)} PDF bulundu."
    )

    print("-" * 50)

    successful = 0
    failed = 0

    for pdf_path in pdf_files:

        law_number = pdf_path.stem

        output_path = (
            PROCESSED_FOLDER
            / f"{law_number}.json"
        )

        print(
            f"İşleniyor: {pdf_path.name}"
        )

        try:

            data = pdf_to_json(
                pdf_path
            )

            save_json(
                data,
                output_path
            )

            successful += 1

            print(
                f"  Kanun No: {law_number}"
            )

            print(
                f"  Sayfa sayısı: {data['total_pages']}"
            )

            print(
                f"  Kaydedildi: {output_path}"
            )

        except Exception as error:

            failed += 1

            print(
                f"  HATA: {error}"
            )

        print("-" * 50)

    print()
    print("PDF işleme tamamlandı.")
    print(
        f"Başarılı: {successful}"
    )
    print(
        f"Başarısız: {failed}"
    )


if __name__ == "__main__":
    process_all_pdfs()