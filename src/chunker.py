import json
import re
from pathlib import Path


PROCESSED_FOLDER = Path("data/processed")
CHUNKS_FOLDER = Path("data/chunks/legal")


def load_json(json_path):
    json_path = Path(json_path)

    with open(json_path, "r", encoding="utf-8") as file:
        return json.load(file)



def build_lines_with_pages(data):
    lines = []

    for page in data["pages"]:
        page_number = page["page_number"]
        page_text = page["text"]

        for line in page_text.splitlines():
            line = line.strip()

            if line:
                lines.append({
                    "text": line,
                    "page": page_number
                })

    return lines


def extract_law_name(data):
    """
    İlk sayfanın başından 'Kanun Numarası' satırına kadar
    olan bölümü kanunun resmi adı olarak alır.

    Çok satırlı kanun adlarını tek satırda birleştirir.

    Örnek:

    YATILI BÖLGE VE ÖZEL EĞİTİME MUHTAÇ ÇOCUKLARA MAHSUS
    OKULLARDA DÖNER SERMAYE KURULMASINA
    DAİR KANUN

    ->

    YATILI BÖLGE VE ÖZEL EĞİTİME MUHTAÇ ÇOCUKLARA MAHSUS
    OKULLARDA DÖNER SERMAYE KURULMASINA DAİR KANUN
    """

    if not data.get("pages"):
        return None

    first_page_text = data["pages"][0].get(
        "text",
        ""
    )

    lines = [
        line.strip()
        for line in first_page_text.splitlines()
        if line.strip()
    ]

    title_lines = []

    for line in lines:

        
        if line.upper().startswith(
            "KANUN NUMARASI"
        ):
            break

        title_lines.append(line)

    if title_lines:

        law_name = " ".join(
            title_lines
        )

        
        law_name = re.sub(
            r"\s+",
            " ",
            law_name
        ).strip()

        
        law_name = re.sub(
          r"\b(KANUNU|KANUN)(\d+)$",
          r"\1",
          law_name,
          flags=re.IGNORECASE
        ).strip()

        return law_name

    
    law_number = data.get(
        "law_number"
    )

    if law_number:
        return f"{law_number} Sayılı Kanun"

    return data.get(
        "file_name"
    )


def is_article_line(text):
    """
    Desteklenen örnekler:

    MADDE 1-
    MADDE 25 -
    Madde 1 –
    Madde 12 –
    GEÇİCİ MADDE 1-
    Geçici Madde 2 –
    EK MADDE 1-
    Ek Madde 3 –
    """

    pattern = (
        r"^(GEÇİCİ\s+|EK\s+)?"
        r"MADDE\s+"
        r"\d+"
        r"\s*"
        r"[-–—]"
    )

    return re.match(
        pattern,
        text,
        re.IGNORECASE
    ) is not None



def get_article_info(text):
    pattern = (
        r"^(GEÇİCİ\s+|EK\s+)?"
        r"MADDE\s+"
        r"(\d+)"
        r"\s*"
        r"[-–—]"
    )

    match = re.match(
        pattern,
        text,
        re.IGNORECASE
    )

    if not match:
        return None, None

    prefix = match.group(1)

    if prefix:
        prefix = prefix.strip().upper()

        if prefix == "GEÇİCİ":
            article_type = "gecici_madde"

        elif prefix == "EK":
            article_type = "ek_madde"

        else:
            article_type = "madde"

    else:
        article_type = "madde"

    article_number = int(
        match.group(2)
    )

    return article_type, article_number



SECTION_PATTERN = re.compile(
    r"^(BİRİNCİ|İKİNCİ|ÜÇÜNCÜ|DÖRDÜNCÜ|BEŞİNCİ|"
    r"ALTINCI|YEDİNCİ|SEKİZİNCİ|DOKUZUNCU|ONUNCU|"
    r"ON\s+BİRİNCİ|ON\s+İKİNCİ|ON\s+ÜÇÜNCÜ|"
    r"ON\s+DÖRDÜNCÜ|ON\s+BEŞİNCİ)"
    r"\s+BÖLÜM$",
    re.IGNORECASE
)


def clean_article_title(text):
    if not text:
        return None

    text = text.strip()

    
    if SECTION_PATTERN.match(text):
        return None

    
    if is_article_line(text):
        return None

    
    upper_text = text.upper()

    ignored_starts = (
        "KANUN NUMARASI",
        "KABUL TARİHİ",
        "YAYIMLANDIĞI",
        "YAYIMLANDIĞI RESMÎ GAZETE",
        "YAYIMLANDIĞI RESMİ GAZETE",
        "YAYIMLANDIĞI DÜSTUR"
    )

    if upper_text.startswith(ignored_starts):
        return None

    text = text.rstrip(":").strip()

    return text if text else None



def create_legal_chunks(data):

    lines = build_lines_with_pages(data)

    law_number = str(
        data.get("law_number", "")
    ).strip()

    law_name = extract_law_name(data)


    article_indexes = []

    for index, item in enumerate(lines):

        if is_article_line(item["text"]):
            article_indexes.append(index)

    chunks = []

    current_section = None
    current_section_title = None



    for position, article_index in enumerate(article_indexes):

        article_line = lines[article_index]

        article_type, article_number = get_article_info(
            article_line["text"]
        )

    

        if position > 0:
            previous_article_index = article_indexes[
                position - 1
            ]
        else:
            previous_article_index = -1

        section_index = None

        for i in range(
            previous_article_index + 1,
            article_index
        ):
            if SECTION_PATTERN.match(
                lines[i]["text"]
            ):
                section_index = i

        if section_index is not None:

            current_section = lines[
                section_index
            ]["text"]

            section_title_lines = []

        
            for i in range(
                section_index + 1,
                max(
                    section_index + 1,
                    article_index - 1
                )
            ):
                section_title_lines.append(
                    lines[i]["text"]
                )

            if section_title_lines:
                current_section_title = " ".join(
                    section_title_lines
                )
            else:
                current_section_title = None

       

        article_title = None

        if article_index > 0:

            candidate_title = lines[
                article_index - 1
            ]["text"]

            article_title = clean_article_title(
                candidate_title
            )

    

        if position + 1 < len(article_indexes):

            next_article_index = article_indexes[
                position + 1
            ]

        else:
            next_article_index = len(lines)

       

        content_end = next_article_index

       
        for i in range(
            article_index + 1,
            next_article_index
        ):

            if SECTION_PATTERN.match(
                lines[i]["text"]
            ):
                content_end = i
                break

       
        if (
            content_end == next_article_index
            and position + 1 < len(article_indexes)
        ):

            possible_next_title_index = (
                next_article_index - 1
            )

            if (
                possible_next_title_index
                > article_index
            ):

                possible_next_title = lines[
                    possible_next_title_index
                ]["text"]

                cleaned_next_title = clean_article_title(
                    possible_next_title
                )

            
                if (
                    cleaned_next_title
                    and len(cleaned_next_title) <= 200
                ):
                    content_end = (
                        possible_next_title_index
                    )

    

        content_items = lines[
            article_index:content_end
        ]

        if not content_items:
            continue

        text = "\n".join(
            item["text"]
            for item in content_items
        ).strip()

    

        pages = [
            item["page"]
            for item in content_items
        ]

        start_page = min(pages)
        end_page = max(pages)


        chunk = {
            "law_number": law_number,
            "law_name": law_name,
            "section": current_section,
            "section_title": current_section_title,
            "article_type": article_type,
            "article_number": article_number,
            "article_title": article_title,
            "start_page": start_page,
            "end_page": end_page,
            "text": text
        }

        chunks.append(chunk)

    return chunks


def save_chunks(chunks, output_path):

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
            chunks,
            file,
            ensure_ascii=False,
            indent=4
        )



def process_single_law(json_path):

    json_path = Path(json_path)

    data = load_json(
        json_path
    )

    law_number = str(
        data.get(
            "law_number",
            json_path.stem
        )
    )

    chunks = create_legal_chunks(
        data
    )

    output_path = (
        CHUNKS_FOLDER
        / f"{law_number}_chunks.json"
    )

    save_chunks(
        chunks,
        output_path
    )

    return {
        "law_number": law_number,
        "law_name": extract_law_name(data),
        "chunk_count": len(chunks),
        "output_path": output_path
    }



def process_all_laws():

    json_files = sorted(
        PROCESSED_FOLDER.glob("*.json")
    )

    if not json_files:
        print(
            "data/processed klasöründe JSON bulunamadı."
        )
        return

    print(
        f"Toplam {len(json_files)} işlenmiş kanun bulundu."
    )

    print("=" * 70)

    successful = 0
    failed = 0
    total_chunks = 0

    for json_path in json_files:

        print(
            f"\nİşleniyor: {json_path.name}"
        )

        try:

            result = process_single_law(
                json_path
            )

            successful += 1

            total_chunks += result[
                "chunk_count"
            ]

            print(
                f"Kanun No: {result['law_number']}"
            )

            print(
                f"Kanun Adı: {result['law_name']}"
            )

            print(
                f"Legal chunk: {result['chunk_count']}"
            )

            print(
                f"Kaydedildi: {result['output_path']}"
            )

        except Exception as error:

            failed += 1

            print(
                f"HATA: {error}"
            )

        print("-" * 70)

    print()
    print("=" * 70)
    print("LEGAL CHUNKING TAMAMLANDI")
    print("=" * 70)

    print(
        f"Başarılı kanun: {successful}"
    )

    print(
        f"Başarısız kanun: {failed}"
    )

    print(
        f"Toplam legal chunk: {total_chunks}"
    )



if __name__ == "__main__":
    process_all_laws()