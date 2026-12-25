# kaynak listesi: her pdf'in adı, türü, yazarı, yılı
import json
import re

from pathlib import Path

rootDir = Path(__file__).resolve().parents[2]

d2l = ("Dive into Deep Learning", "kitap", "Zhang, Lipton, Li, Smola", None)

jurafsky = ("Speech and Language Processing (Jurafsky & Martin)", "kitap", "Jurafsky, Martin", None)

irBook = ("Introduction to Information Retrieval (Manning, Raghavan & Schütze)", "kitap", "Manning, Raghavan, Schütze", 2008)

sources = {
    "stanford_cs229_ders_notlari": ("Stanford CS229 Ders Notları", "ders notu", "Ma, Ng", None),
    "makale_2009_bm25": ("The Probabilistic Relevance Framework: BM25 and Beyond", "makale", "Robertson, Zaragoza", 2009),
    "makale_2009_rrf": ("Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods", "makale", "Cormack, Clarke, Büttcher", 2009),
    "makale_2021_milvus": ("Milvus: A Purpose-Built Vector Data Management System", "makale", "Zilliz (Wang vd.)", 2021),
    # resmi dokümantasyonlar (github'daki kaynak dosyalardan pdf'e çevrildi)
    "dokuman_semchunk": ("semchunk Documentation", "dokümantasyon", "semchunk", None),
    "dokuman_langchain_metin_bolme": ("LangChain Documentation: Text Splitters and Chunking", "dokümantasyon", "LangChain", None),
    "dokuman_langchain_rag": ("LangChain Documentation: Retrieval, Embeddings, Vector Stores and RAG", "dokümantasyon", "LangChain", None),
    "dokuman_flask": ("Flask Documentation", "dokümantasyon", "Pallets", None),
    "dokuman_qdrant_temel_kavramlar": ("Qdrant: Embeddings, Vector Databases, Vector Search and RAG", "dokümantasyon", "Qdrant", None),
    "dokuman_qdrant": ("Qdrant Documentation: Collections, Indexing, Search, Hybrid Search and Reranking", "dokümantasyon", "Qdrant", None),
    "dokuman_milvus": ("Milvus Documentation: Embeddings, Indexes, Full-Text and Hybrid Search", "dokümantasyon", "Milvus", None),
    "dokuman_pymupdf": ("PyMuPDF Documentation: Text Extraction and Annotations", "dokümantasyon", "Artifex", None),
    "dokuman_genai_baslangic_kullanim": ("Generative AI for Beginners: Introduction, Choosing LLMs, Responsible Use and Prompt Engineering", "dokümantasyon", "Microsoft", None),
    "dokuman_genai_baslangic_uygulama": ("Generative AI for Beginners: Function Calling, Security, Lifecycle, Open Models, Agents and Fine-Tuning", "dokümantasyon", "Microsoft", None),
    "dokuman_prompt_engineering_guide": ("Prompt Engineering Guide", "dokümantasyon", "DAIR.AI", None),
    "dokuman_anthropic_prompt_egitimi": ("Prompt Engineering Interactive Tutorial", "dokümantasyon", "Anthropic", None),
    "dokuman_openai_llm_ile_calisma": ("OpenAI Cookbook: Working with LLMs and Improving Reliability", "dokümantasyon", "OpenAI", None),
    "makale_2017_transformer_google": ("Attention Is All You Need", "makale", "Google", 2017),
    "makale_2018_bert_google": ("BERT", "makale", "Google", 2018),
    "makale_2018_gpt1_openai": ("Improving Language Understanding by Generative Pre-Training (GPT-1)", "makale", "OpenAI", 2018),
    "makale_2019_gpt2_openai": ("Language Models are Unsupervised Multitask Learners (GPT-2)", "makale", "OpenAI", 2019),
    "makale_2020_gpt3_openai": ("Language Models are Few-Shot Learners (GPT-3)", "makale", "OpenAI", 2020),
    "makale_2020_olcekleme_yasalari_openai": ("Scaling Laws for Neural Language Models", "makale", "OpenAI", 2020),
    "makale_2020_rag_meta": ("Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", "makale", "Meta (Facebook AI)", 2020),
    "makale_2021_hizalama_asistan_anthropic": ("A General Language Assistant as a Laboratory for Alignment", "makale", "Anthropic", 2021),
    "makale_2021_lora_microsoft": ("LoRA: Low-Rank Adaptation of Large Language Models", "makale", "Microsoft", 2021),
    "makale_2022_chinchilla_deepmind": ("Training Compute-Optimal Large Language Models (Chinchilla)", "makale", "DeepMind", 2022),
    "makale_2022_constitutional_ai_anthropic": ("Constitutional AI: Harmlessness from AI Feedback", "makale", "Anthropic", 2022),
    "makale_2022_instructgpt_openai": ("Training Language Models to Follow Instructions with Human Feedback (InstructGPT)", "makale", "OpenAI", 2022),
    "makale_2022_rlhf_yardimci_zararsiz_anthropic": ("Training a Helpful and Harmless Assistant with RLHF", "makale", "Anthropic", 2022),
    "makale_2023_adim_adim_dogrulama_openai": ("Let's Verify Step by Step", "makale", "OpenAI", 2023),
    "makale_2023_gpt4_openai": ("GPT-4 Technical Report", "makale", "OpenAI", 2023),
}

# papers.json'daki makaleleri de listeye ekle
paperList = rootDir / "data" / "papers.json"


if paperList.exists():
    for paper in json.loads(paperList.read_text(encoding="utf-8")):
        if paper["file"] not in sources:
            sources[paper["file"]] = (paper["title"], "makale", paper.get("author"), paper.get("year"))


def sourceInfo(stem):
    if stem in sources:
        docName, kind, author, year = sources[stem]
    elif stem.startswith("d2l_"):
        docName, kind, author, year = d2l
    elif stem.startswith("jurafsky_"):
        docName, kind, author, year = jurafsky
    elif stem.startswith("irbook_"):
        docName, kind, author, year = irBook
    else:
        m = re.match(r"makale_(\d{4})_(.+)", stem)
        if m:
            kind = "makale"
            year = int(m.group(1))
            docName = m.group(2).replace("_", " ")
        else:
            kind = "belge"
            year = None
            docName = stem.replace("_", " ")
        author = None

    return {"doc_id": stem, "source_name": docName, "source_type": kind, "author": author, "year": year,
            "language": "en", "file": stem + ".pdf"}
