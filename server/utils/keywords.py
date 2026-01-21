import re
import shutup
shutup.please()

try:
    import jieba
    import jieba.analyse
except Exception:  # pragma: no cover - optional dependency at runtime
    jieba = None


def extract_smart_keywords(query):
    """
    Extrait des mots-clés utiles depuis une requête utilisateur (ZH ou FR/EN).
    
    Args:
        query: texte de la requête utilisateur
        
    Returns:
        list: liste de mots-clés
    """
    if not query:
        return []

    def _has_cjk(text: str) -> bool:
        return bool(re.search(r"[\u4e00-\u9fff]", text))

    # --- ZH path (jieba) ---
    if _has_cjk(query) and jieba is not None:
        try:
            stop_words_zh = {
                "什么",
                "之间",
                "发生",
                "关系",
                "的",
                "和",
                "有",
                "是",
                "在",
                "了",
                "吗",
                "为什么",
                "如何",
                "怎么",
                "怎样",
                "请问",
                "告诉",
                "我",
                "你",
                "他",
                "她",
                "它",
                "们",
                "这个",
                "那个",
                "这些",
                "那些",
                "一个",
                "一些",
                "一下",
                "地",
                "得",
                "着",
            }

            tfidf_keywords = jieba.analyse.extract_tags(query, topK=3)
            textrank_keywords = jieba.analyse.textrank(query, topK=3)

            seg_list = jieba.cut(query, cut_all=False)
            seg_words = [
                word for word in seg_list if len(word) >= 2 and word not in stop_words_zh
            ]

            all_keywords = list(set(tfidf_keywords + textrank_keywords + seg_words))
            all_keywords.sort(key=len, reverse=True)
            result = all_keywords[:5] if len(all_keywords) > 5 else all_keywords

            if not result:
                entity_names = re.findall(r"[\u4e00-\u9fff]{2,}", query)
                result = [name for name in entity_names if name not in stop_words_zh]

            return result
        except Exception as e:
            print(f"Extraction mots-clés (ZH) échouée: {e}")
            return [query]

    # --- FR/EN path (simple regex) ---
    try:
        # Words with accents + apostrophes (FR), numbers and underscores/hyphens.
        tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9][A-Za-zÀ-ÖØ-öø-ÿ0-9'’_-]*", query)
        tokens_norm = [t.strip("'-_").lower() for t in tokens if t.strip("'-_")]

        stop_fr = {
            "le",
            "la",
            "les",
            "un",
            "une",
            "des",
            "du",
            "de",
            "d",
            "et",
            "ou",
            "a",
            "au",
            "aux",
            "en",
            "dans",
            "sur",
            "pour",
            "par",
            "avec",
            "sans",
            "ce",
            "cet",
            "cette",
            "ces",
            "qui",
            "que",
            "quoi",
            "dont",
            "où",
            "est",
            "sont",
            "être",
            "été",
            "faire",
            "comment",
            "pourquoi",
            "quel",
            "quelle",
            "quels",
            "quelles",
            "quand",
            "combien",
            "plus",
            "moins",
            "tous",
            "toutes",
            "tout",
            "toute",
            "vos",
            "votre",
            "vous",
            "nous",
            "notre",
            "nos",
            "je",
            "tu",
            "il",
            "elle",
            "ils",
            "elles",
            "on",
            "mon",
            "ma",
            "mes",
        }
        stop_en = {
            "the",
            "a",
            "an",
            "and",
            "or",
            "of",
            "to",
            "in",
            "on",
            "for",
            "with",
            "without",
            "what",
            "which",
            "who",
            "whom",
            "when",
            "where",
            "why",
            "how",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "i",
            "you",
            "we",
            "they",
            "he",
            "she",
            "it",
        }

        # frequency
        freq: dict[str, int] = {}
        for t in tokens_norm:
            if len(t) < 2:
                continue
            if t in stop_fr or t in stop_en:
                continue
            freq[t] = freq.get(t, 0) + 1

        if not freq:
            return [query]

        ranked = sorted(freq.items(), key=lambda kv: (kv[1], len(kv[0])), reverse=True)
        return [w for w, _ in ranked[:8]]
    except Exception as e:
        print(f"Extraction mots-clés échouée: {e}")
        return [query]