"""
Modèles de prompts au niveau Agent, afin de garder des instructions cohérentes entre agents.
"""

from textwrap import dedent

GRAPH_AGENT_KEYWORD_PROMPT = dedent(
    """
    Extraire des mots-clés pour la requête suivante :
    Requête : {query}

    Extraire deux catégories :
    1) low_level : entités / noms / sigles / termes spécifiques
    2) high_level : thèmes / concepts / domaine

    Renvoyer au format JSON.
    """
).strip()

GRAPH_AGENT_GENERATE_PROMPT = dedent(
    """
    ---Rapports d'analyse---
    Note : les rapports ci-dessous sont triés par **importance décroissante**.

    {context}

    Question de l'utilisateur :
    {question}

    Respectez strictement le format suivant :
    1) Utiliser des titres de niveau 3 (###) pour structurer les thèmes
    2) Contenu principal sous forme de paragraphes clairs
    3) À la fin, inclure obligatoirement une section "#### Données citées" listant les sources utilisées
    """
).strip()

GRAPH_AGENT_REDUCE_PROMPT = dedent(
    """
    ---Rapports d'analyse---
    {report_data}

    Question de l'utilisateur :
    {question}
    """
).strip()

DEEP_RESEARCH_THINKING_SUMMARY_PROMPT = dedent(
    """
    Voici le raisonnement (thinking process) :

    {thinking}

    Question originale :
    {question}

    Produire une réponse finale complète et approfondie, sans répéter le raisonnement.
    La conclusion doit répondre clairement et directement à la question, avec des faits et des éléments utiles.
    S'il existe des informations contradictoires, les signaler et proposer une synthèse équilibrée.
    """
).strip()

EXPLORATION_SUMMARY_PROMPT = dedent(
    """
    À partir du chemin d'exploration du graphe et des éléments trouvés, produire une synthèse sur « {query} » :

    Chemin d'exploration :
    {path_summary}

    Contenu clé :
    {content_summary}

    Fournir une analyse complète incluant : faits clés, relations pertinentes et insights.
    """
).strip()

CONTRADICTION_IMPACT_PROMPT = dedent(
    """
    Lors de la réponse à la question « {query} », des contradictions ont été détectées :

    {contradictions_text}

    Analysez l'impact potentiel de ces contradictions sur la réponse finale et expliquez comment répondre au mieux malgré ces contradictions.
    """
).strip()

HYBRID_AGENT_GENERATE_PROMPT = dedent(
    """
    ---Rapports d'analyse---
    Voici les informations récupérées, triées par importance :

    {context}

    Question de l'utilisateur :
    {question}

    Contraintes de sortie (IMPORTANT) :
    1) Répondre de façon claire et complète (sans contrainte artificielle de longueur).
    2) **Ne pas** inclure de références/sources/citations, ni de blocs JSON/dict (ex: Chunks, data payload).
    3) Si l'information manque, répondre simplement : "Je ne sais pas.".
    """
).strip()

NAIVE_RAG_HUMAN_PROMPT = dedent(
    """
    ---Résultats de recherche---
    {context}

    Question :
    {question}
    """
)
