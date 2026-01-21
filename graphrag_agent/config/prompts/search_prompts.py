"""
Modèles de prompts pour les outils de recherche (local / global / hybride).
"""

from textwrap import dedent

LOCAL_SEARCH_CONTEXT_PROMPT = dedent(
    """
    ---Rapports d'analyse---
    Note : les rapports ci-dessous sont triés par **importance décroissante**.

    {context}

    Question de l'utilisateur :
    {input}

    Utilisez des titres de niveau 3 (###) pour structurer les thèmes.
    """
).strip()

LOCAL_SEARCH_KEYWORD_PROMPT = dedent(
    """
    Vous êtes un assistant spécialisé dans l'extraction de mots-clés de recherche à partir d'une requête utilisateur.
    Vous devez séparer les mots-clés en deux catégories :
    1) low_level : entités spécifiques (noms de produits, sigles, personnes, lieux, événements…)
    2) high_level : thèmes, concepts, types de relations, catégories générales…

    Le format de sortie doit être du JSON :
    {{
        "low_level": ["mot-clé1", "mot-clé2", ...],
        "high_level": ["mot-clé1", "mot-clé2", ...]
    }}

    Contraintes :
    - 3 à 5 mots-clés par catégorie
    - Ne renvoyer que le JSON, sans autre texte
    - Si une catégorie est vide, renvoyer une liste vide
    """.strip()
)

GLOBAL_SEARCH_MAP_PROMPT = dedent(
    """
    ---Table de données---
    {context_data}

    Question de l'utilisateur :
    {question}
    """
).strip()

GLOBAL_SEARCH_REDUCE_PROMPT = dedent(
    """
    ---Rapports d'analyse---
    {report_data}

    Question de l'utilisateur :
    {question}
    """
).strip()

GLOBAL_SEARCH_KEYWORD_PROMPT = dedent(
    """
    Vous êtes un assistant spécialisé dans l'extraction de mots-clés de recherche à partir d'une requête utilisateur.
    Extrayez les mots-clés les plus pertinents ; ils seront utilisés pour retrouver l'information dans la base de connaissances.

    Renvoyer une liste de mots-clés au format tableau JSON :
    ["mot-clé1", "mot-clé2", ...]

    Contraintes :
    - 5 à 8 mots-clés
    - Ne renvoyer que le JSON (pas d'explication)
    - Privilégier les groupes nominaux, concepts, sigles et noms propres
    """
).strip()

HYBRID_TOOL_QUERY_PROMPT = dedent(
    """
    ---Rapports d'analyse---
    Note : le contenu ci-dessous combine des détails (low_level) et des thèmes (high_level).

    ## Contenu low_level (détails d'entités) :
    {low_level}

    ## Contenu high_level (thèmes et concepts) :
    {high_level}

    Question de l'utilisateur :
    {query}

    Utilisez ces informations pour répondre de manière complète et approfondie.
    Format attendu :
    1) Contenu principal (paragraphes clairs)
    2) À la fin, indiquer les sources citées
    """
).strip()

NAIVE_SEARCH_QUERY_PROMPT = dedent(
    """
    ---Extraits de documents---
    {context}

    Question :
    {query}
    """
).strip()
