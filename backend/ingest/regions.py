import re

regions = ["Fundamentals", "How LLMs work", "Prompting & RAG", "Training in practice",
           "Limits & alignment", "Applications"]
defaultRegion = 1

# sitedeki haritanın 6 bölgesi, pdf adına göre seçiliyor
rules = [
    (4, r"halusinasyon|onyargi|etik|red_teaming|constitutional|dalkavukluk|sleeper|filigran|tespit|detectgpt|"
        r"ezberleme|egitim_verisi_cikarma|truthfulqa|enerji|ai_safety|adversarial|llama_guard|ahlaki|"
        r"modeller_ne_bildigini|model_yazimi|hizalama_asistan|selfcheckgpt|rlhf_yardimci|rlaif|"
        r"insan_tercihinden|ozetleme_insan|dpo|instructgpt|temel_modeller|helm|big_bench|mmlu|llm_hakem|"
        r"yorumlanabilir|_lime$|_shap$|federated|model_cards"),
    (2, r"prompt|chain_of_thought|least_to_most|self_consistency|sifir_atis|tree_of_thoughts|react|toolformer|"
        r"ajan|reflexion|self_refine|rag|realm|retro|atlas_meta|dpr|colbert|hyde|fusion_in_decoder|sentence_bert|"
        r"simcse|e5_|bge_m3|webgpt|lost_in_the_middle|in_context_ralm|self_rag|adim_adim|gsm8k|"
        r"otomatik_prompt|llm_pratikte|jurafsky_11|d2l_7|d2l_6|"
        r"chunking|blended_rag|beir|reranking|jina_reranker|mteb|angle_embedding|llm_ile_embedding|"
        r"vektor_db|hnsw|pdf_okuma|ragas|semantik_onbellek|dense_retrieval|faiss|bilgi_erisimi|"
        r"bm25|rrf|milvus|^irbook_|^dokuman_"),
    (3, r"megatron|zero_|gpipe|fsdp|pytorch_distributed|karma_hassasiyet|fp8|flashattention|gradient_checkpointing|"
        r"aktivasyon|lora|qlora|adapter|prefix_tuning|prompt_tuning|verimli_fine|gptq|awq|llm_int8|smoothquant|"
        r"vllm|spekulatif|verimli_transformer|buyuk_batch|gshard|switch_transformer|mixture_of_experts|"
        r"bilgi_damitma|distilbert|veri_tekilestirme|refinedweb|the_pile|veri_kisitli|chinchilla|"
        r"olcekleme_yasalari|jurafsky_08|deepseek_v3|mixtral|hesaplama_performansi|dagitik_egitim|hiperparametre"),
    (5, r"clip|dalle|gan|stylegan|vae|ddpm|diffusion|imagen|vit_|flamingo|llava|gpt4v|whisper|wav2vec|codex|"
        r"alphacode|starcoder|code_llama|swe_bench|med_palm|galactica|egitimde_llm|is_gucu|uretken_ajanlar|"
        r"resnet|dqn|phi1|deepseekmath|bilgisayarli_goru|wavenet|audiolm|oneri_sistemleri|robotik|copilot|yazilim_muhendisliginde"),
    (0, r"^d2l_1|^d2l_2|^d2l_4|jurafsky_06|stanford_cs229|dropout|adam|batch_normalization|layer_normalization|"
        r"rmsnorm|gelu|word2vec|ppo|jurafsky_05|jurafsky_02|d2l_8_cnn|lstm|pekistirmeli|bilgi_teorisi|nlp_on_egitim|"
        r"cnn_giris|konvolusyon|rnn_|gradient_descent|regularization|otomatik_turev|simclr|mae_meta|transfer_learning"),
]
trainingFirst = re.compile(r"prompt_tuning|prefix_tuning")


# prompt tuning ve prefix tuning, 'prompt' kelimesi yüzünden yanlış bölgeye gitmesin
def regionOf(docId):
    if trainingFirst.search(docId):
        return 3
    for region, pattern in rules:
        if re.search(pattern, docId):
            return region
    return defaultRegion
