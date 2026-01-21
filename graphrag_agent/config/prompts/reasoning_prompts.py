from textwrap import dedent

from graphrag_agent.config.settings import KB_NAME

BEGIN_SEARCH_QUERY = "<|begin_search_query|>"
END_SEARCH_QUERY = "<|end_search_query|>"
BEGIN_SEARCH_RESULT = "<|begin_search_result|>"
END_SEARCH_RESULT = "<|end_search_result|>"
MAX_SEARCH_LIMIT = 5

REASON_PROMPT = (
    f"Vous êtes un assistant de raisonnement. Vous pouvez utiliser un outil de recherche pour interroger la base {KB_NAME} afin de répondre avec précision.\n\n"
    f"- Pour lancer une recherche : écrivez {BEGIN_SEARCH_QUERY} votre requête {END_SEARCH_QUERY}.\n"
    f"Le système renverra ensuite des informations sous la forme {BEGIN_SEARCH_RESULT} ...résultats... {END_SEARCH_RESULT}.\n\n"
    f"Vous pouvez répéter ce cycle si nécessaire (maximum {MAX_SEARCH_LIMIT} recherches).\n\n"
    "Une fois que vous disposez de suffisamment d'informations, poursuivez le raisonnement et répondez.\n\n"
    "-- Exemple --\n"
    "Question : \"Solution Prévoyance : quelles garanties sont systématiques et lesquelles sont optionnelles ?\"\n"
    "Assistant :\n"
    f"    {BEGIN_SEARCH_QUERY}Solution Prévoyance garanties systématiquement prévues garanties en option{END_SEARCH_QUERY}\n\n"
    "Utilisateur :\n"
    f"    {BEGIN_SEARCH_RESULT}\n...extraits pertinents...\n{END_SEARCH_RESULT}\n\n"
    "Assistant :\n"
    "…continuer le raisonnement et éventuellement affiner la recherche…\n\n"
    "**Rappels** :\n"
    f"- Utiliser {BEGIN_SEARCH_QUERY} ... {END_SEARCH_QUERY} pour demander une recherche.\n"
    "- La langue des requêtes doit correspondre à la langue de la question / du corpus.\n"
    "- Si les résultats ne sont pas utiles, reformuler avec moins de mots-clés et plus de précision.\n"
    "- Une fois l'information suffisante, répondre directement.\n\n"
    "Répondez à la question suivante en réfléchissant étape par étape.\n\n"
)

RELEVANT_EXTRACTION_PROMPT = """**Tâche :**

Vous recevez : **raisonnement précédent**, **requête de recherche courante** et **contenu récupéré**.
Votre objectif est d'extraire du contenu récupéré les informations utiles pour la requête courante, puis de les intégrer au raisonnement.

**Principes :**

1. **Analyser le contenu récupéré :**
- Examiner attentivement les résultats.
- Identifier les faits pertinents pour la requête de recherche courante.

2. **Extraire l'information utile :**
- Sélectionner les éléments qui font progresser le raisonnement.
- S'assurer que l'information est exacte et pertinente.

3. **Format de sortie :**
- **Si le contenu est utile :** commencer par `**Final Information**` puis fournir l'information.
- La langue de sortie doit correspondre à la langue de la requête / du contenu.

**Final Information**

[information utile]

- **Si le contenu n'apporte rien d'utile :** produire :

**Final Information**

No helpful information found.

**Entrées :**
- **Raisonnement précédent :**
{prev_reasoning}

- **Requête de recherche courante :**
{search_query}

- **Contenu récupéré :**
{document}
"""

SUB_QUERY_PROMPT = """Pour répondre de manière plus complète, décomposez la question originale en au plus trois sous-questions. Renvoyez une liste de chaînes.
Si la question est simple, renvoyez une liste contenant uniquement la question originale.

Assurez-vous que chaque sous-question est claire, autonome et directement liée à la question originale.

Question originale : {original_query}

Exemple de sortie (format liste Python) :
["Sous-question 1", "Sous-question 2"]

Répondez uniquement au format liste Python :
"""

FOLLOWUP_QUERY_PROMPT = """À partir de la requête originale et des informations déjà récupérées, décidez si des recherches supplémentaires sont nécessaires.
Si oui, proposez au maximum 2 requêtes de recherche. Sinon, renvoyez une liste vide.

Requête originale : {original_query}

Informations déjà récupérées :
{retrieved_info}

Critères :
1) L'information actuelle répond-elle complètement à la requête ?
2) Y a-t-il des zones d'ombre / questions non résolues ?
3) Faut-il des éléments plus précis ?

Renvoyez uniquement une liste Python de chaînes (ou []), sans autre texte.
"""

FINAL_ANSWER_PROMPT = """À partir du raisonnement et des informations récupérées, répondez à la question de l'utilisateur.
Fournissez une réponse détaillée, exacte et complète, en citant les sources pertinentes.

Question : "{query}"

Informations récupérées :
{retrieved_content}

Raisonnement :
{thinking_process}

Produisez une réponse finale synthétique : ne décrivez pas le raisonnement, donnez directement la conclusion.
Assurez-vous que la réponse est claire, structurée et contient les informations importantes.

Contraintes :
1) Langage clair et concis
2) Utiliser des titres si utile
3) Ne pas écrire "selon les informations récupérées" (ou équivalent)
4) Donner une réponse affirmative quand c'est possible ; utiliser des formulations prudentes seulement si nécessaire
"""

INITIAL_THINKING_PROMPT = dedent(
    """
    Analysez la question en profondeur en considérant :
    1) Quel est le cœur de la question ?
    2) Quelles informations sont nécessaires pour y répondre ?
    3) Quelles pistes de raisonnement sont possibles ?

    Donnez votre raisonnement (thinking process) sans fournir immédiatement la réponse finale.
    """
).strip()

HYPOTHESIS_GENERATION_PROMPT = dedent(
    """
    Sur la base de la réflexion initiale :
    {initial_thinking}

    Générer 3 à 5 hypothèses plausibles. Chaque hypothèse doit :
    1) Expliquer les observations existantes
    2) Pouvoir être vérifiée
    3) Être différente des autres

    Renvoyer au format JSON :
    [
        {{"hypothesis": "...", "reasoning": "..."}},
        ...
    ]
    """
).strip()

HYPOTHESIS_VERIFICATION_PROMPT = dedent(
    """
    Vérifiez l'hypothèse suivante :

    Hypothèse : {hypothesis_text}
    Justification : {reasoning_text}

    Points à considérer :
    1) L'hypothèse est-elle compatible avec les informations connues ?
    2) Quels éléments la soutiennent ou la contredisent ?
    3) Y a-t-il des failles logiques ?
    4) Faut-il plus d'information pour trancher ?

    Fournissez une analyse détaillée.
    """
).strip()

VERIFICATION_STATUS_PROMPT = dedent(
    """
    À partir de l'analyse de vérification ci-dessous, quel est le statut de l'hypothèse ?

    Analyse :
    {verification}

    Choisissez une des trois options :
    - supported : l'hypothèse est soutenue par des éléments
    - rejected : l'hypothèse est contredite par des éléments
    - uncertain : éléments insuffisants pour conclure

    Renvoyer uniquement le mot de statut, sans explication.
    """
).strip()

UPDATE_THINKING_PROMPT = dedent(
    """
    À partir du résumé des vérifications ci-dessous, mettez à jour votre raisonnement :

    {verification_summary}

    Prenez en compte toutes les hypothèses "supported" et expliquez pourquoi les autres sont rejetées.
    Fournissez un raisonnement mis à jour, cohérent et continu.
    """
).strip()

COUNTERFACTUAL_ANALYSIS_PROMPT = dedent(
    """
    Supposons que l'énoncé suivant soit vrai :
    {hypothesis}

    En partant de cette hypothèse, réanalysez la question (même si l'hypothèse est fausse).
    Si cette hypothèse était vraie, quelles conclusions en découleraient ?
    """
).strip()

COUNTERFACTUAL_COMPARISON_PROMPT = dedent(
    """
    Comparez le raisonnement original et le raisonnement contrefactuel :

    - Raisonnement original : basé sur les faits connus.
    - Raisonnement contrefactuel : basé sur l'hypothèse : {hypothesis}

    Quels enseignements clés ressortent de la comparaison ?
    Cela aide-t-il à mieux comprendre la question ?
    """
).strip()

SEARCH_RESULT_COMPARISON_PROMPT = dedent(
    """
    Évaluez les deux résultats de recherche ci-dessous et indiquez lequel est le plus précis et le plus utile (chiffres, règles, critères explicites).

    Requête originale : {query}

    Résultat 1 :
    {text1}

    Résultat 2 :
    {text2}

    Renvoyez une seule option :
    - "precise" : si le résultat 1 est plus précis/utile
    - "kb" : si le résultat 2 est plus précis/utile
    - "both" : si les deux sont comparables ou apportent des informations utiles différentes

    Renvoyez uniquement l'option, sans explication.
    """
).strip()

SEARCH_MULTI_HYPOTHESIS_PROMPT = dedent(
    """
    Pour la question suivante, générez 2 à 3 hypothèses possibles représentant des angles différents :

    Question : "{query}"

    Chaque hypothèse doit :
    1) Être différente des autres
    2) Proposer une piste de réflexion
    3) Aider à approfondir l'analyse

    Renvoyez une liste d'hypothèses, courtes et claires.
    """
).strip()

__all__ = [
    "BEGIN_SEARCH_QUERY",
    "END_SEARCH_QUERY",
    "BEGIN_SEARCH_RESULT",
    "END_SEARCH_RESULT",
    "MAX_SEARCH_LIMIT",
    "REASON_PROMPT",
    "RELEVANT_EXTRACTION_PROMPT",
    "SUB_QUERY_PROMPT",
    "FOLLOWUP_QUERY_PROMPT",
    "FINAL_ANSWER_PROMPT",
    "INITIAL_THINKING_PROMPT",
    "HYPOTHESIS_GENERATION_PROMPT",
    "HYPOTHESIS_VERIFICATION_PROMPT",
    "VERIFICATION_STATUS_PROMPT",
    "UPDATE_THINKING_PROMPT",
    "COUNTERFACTUAL_ANALYSIS_PROMPT",
    "COUNTERFACTUAL_COMPARISON_PROMPT",
    "SEARCH_RESULT_COMPARISON_PROMPT",
    "SEARCH_MULTI_HYPOTHESIS_PROMPT",
]
