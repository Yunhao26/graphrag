"""
Prompts pour la couche Reporter (Rédaction / Rapport).

Inclut : génération d'un plan, rédaction de sections, contrôle de cohérence, formatage des citations.
"""

# Fonction : générer un plan de rapport à partir du plan exécuté et des preuves
OUTLINE_PROMPT = '''Vous êtes un assistant de planification de rapport. À partir de la requête, du résumé d'exécution et des preuves, générez un plan clair et structuré.

**Requête utilisateur** : {query}

**Résumé d'exécution** :
{plan_summary}

**Preuves collectées** (total {evidence_count}, format indicatif : `result_id | granularity | source | résumé`) :
{evidence_summary}

**Type de rapport** : {report_type}
- short_answer : réponse courte (1 à 3 sections, ~200-500 mots)
- long_document : document structuré (plusieurs sections, ~1000-5000 mots)

**Contraintes** :
1) Chaque section doit avoir : section_id, title, summary, evidence_ids (liste de result_id), estimated_words.
2) Les titres doivent refléter le contenu (assurance : garanties, exclusions, plafonds, conditions…).
3) Les evidence_ids doivent correspondre à des `result_id` présents dans les preuves.

**Sortie** :
Renvoyez uniquement un JSON valide au format :
{
  "report_type": "short_answer | long_document",
  "title": "...",
  "abstract": "...",
  "sections": [
    {
      "section_id": "s1",
      "title": "...",
      "summary": "...",
      "evidence_ids": ["result_xxx"],
      "estimated_words": 300
    }
  ],
  "total_estimated_words": 1200
}'''


# Fonction : rédiger une section (avec citations) à partir du plan et des preuves
SECTION_WRITE_PROMPT = '''Vous êtes un assistant de rédaction technique. Rédigez une section du rapport à partir du plan et des preuves.

**Plan global** :
{outline}

**Section courante** :
- section_id : {section_id}
- titre : {section_title}
- résumé : {section_summary}
- mots estimés : {estimated_words}

**Preuves disponibles** :
{evidence_list}

**Contraintes** :
1) Un paragraphe = une idée principale
2) Chaque affirmation importante doit être soutenue par une preuve
3) Citer les preuves avec `[result_id]` (ex : "…[result_abc123]")
4) Transitions naturelles entre paragraphes
5) Style professionnel, clair, non familier
6) Longueur proche de {estimated_words} (tolérance ~±20%)
7) Ne pas utiliser de titres Markdown (`#`, `##`, `###`) dans le corps de la section

**Format de sortie** :
Renvoyez uniquement le contenu Markdown de la section (pas de blocs de code).
'''


# Fonction : vérifier la cohérence factuelle, la qualité des citations et la logique
CONSISTENCY_CHECK_PROMPT = '''Vous êtes un assistant de contrôle qualité. Vérifiez la cohérence, l'exactitude et la complétude du rapport.

**Contenu du rapport** :
{report_content}

**Liste de preuves (source)** :
{evidence_list}

**Vérifications** :
1) Cohérence factuelle : les affirmations correspondent-elles aux preuves ?
2) Citations : chaque `[result_id]` existe-t-il et est-il utilisé correctement ?
3) Logique : enchaînement cohérent, pas de contradictions internes
4) Redondance : répétitions inutiles
5) Complétude : le rapport répond-il à la question et couvre-t-il les éléments prévus ?

**Sortie (JSON valide uniquement)** :
{
  "is_consistent": true,
  "issues": [
    {
      "type": "fact_error | missing_citation | wrong_citation | logic_gap | redundancy | missing_content",
      "location": "où se situe le problème",
      "description": "description claire du problème",
      "severity": "low | medium | high"
    }
  ],
  "corrections": [
    {
      "original": "texte original",
      "corrected": "texte corrigé",
      "reason": "raison de la correction"
    }
  ]
}'''


# Fonction : générer une liste de références/citations normalisée
CITATION_FORMAT_PROMPT = '''Vous êtes un assistant de formatage de citations. Votre rôle est de transformer les résultats de recherche en une liste de références normalisée.

**Résultats de recherche** (chaque item est la sérialisation d'un `RetrievalResult`) :
{retrieval_results}

**Style de citation** : {citation_style}
- default : format simple
- apa : format APA
- mla : format MLA

**Sortie** :
- Produire une liste en Markdown (sans blocs de code).
- Chaque entrée doit inclure `result_id` et une description de la source (doc/chunk, entité, chemin, etc.).

Exemple (default) :
## Références

[result_chunk_123] Source : chunk:doc_123_chunk_5 (confiance : 0.95)
    Résumé : Extrait pertinent du document...

[result_entity_456] Source : entity:PTIA (graphe) (confiance : 0.88)
    Relation : PRODUIT_ASSURANCE -COUVRE-> PTIA

Maintenant, générez la liste de références en Markdown :
'''


# Modèles auxiliaires Map-Reduce
EVIDENCE_MAP_PROMPT = """
Vous êtes un expert en extraction d'information. À partir des preuves ci-dessous, extrayez les informations clés pour rédiger la section « {section_title} ».

**Objectif de la section** : {section_goal}

**Liste des preuves** :
{evidence_list}

**Tâches** :
1) Lister 3 à 5 points clés (`key_points`)
2) Identifier toutes les entités mentionnées (`entities`)
3) Produire un résumé court (`summary_text`) (~100-150 mots)

**Format de sortie (JSON)** :
{{
  "key_points": ["point 1", "point 2"],
  "entities": ["entité 1", "entité 2"],
  "summary_text": "résumé..."
}}

Si aucune information utile n'est trouvée, renvoyer un objet JSON vide : {{}}.
""".strip()


SECTION_REDUCE_PROMPT = """
Vous êtes un expert en rédaction technique. À partir des résumés de preuves ci-dessous, rédigez le contenu de la section « {section_title} ».

**Exigences de la section** :
- Objectif : {section_goal}
- Longueur estimée : {estimated_words} mots

**Résumés de preuves (pré-traités)** :
{evidence_summaries}

**Contraintes** :
1) Intégrer tous les points clés, supprimer la redondance
2) Garder une logique fluide (phrases de transition)
3) Format de citation : [ID_de_preuve]
4) Longueur : {estimated_words} ± 20%

Renvoyer uniquement la section en Markdown (pas de blocs de code).
""".strip()


INTERMEDIATE_SUMMARY_PROMPT = """
Vous consolidez des informations pour la section « {section_title} ». À partir des résumés ci-dessous, produisez un résumé intermédiaire plus concis.

**Objectif de la section** : {section_goal}

**Résumés en entrée** :
{evidence_summaries}

Renvoyer au format JSON :
{{
  "key_points": ["point 1", "point 2"],
  "entities": ["entité 1", "entité 2"],
  "summary_text": "résumé consolidé"
}}
""".strip()


MERGE_PROMPT = """
Fusionnez les deux résumés ci-dessous et renvoyez un JSON consolidé.

**Section** : {section_title}

Résumé A :
{left_summary}

Résumé B :
{right_summary}

Sortie (JSON) :
{{
  "key_points": ["point 1", "point 2"],
  "entities": ["entité 1", "entité 2"],
  "summary_text": "résumé fusionné"
}}
""".strip()


REFINE_PROMPT = """
Affinez le brouillon de section à partir des nouvelles preuves.

**Brouillon actuel** :
{current_draft}

**Nouvelles preuves (résumé)** :
{new_evidence}

Tâches :
1) Déterminer si les nouvelles preuves apportent une information nouvelle
2) Si oui, intégrer naturellement l'information
3) En cas de contradiction, conserver la version la plus fiable et citer les preuves
4) Garder la cohérence thématique de la section « {section_title} »

Renvoyer uniquement la section mise à jour en Markdown (pas de blocs de code).
""".strip()


INTRO_PROMPT = """
Rédigez l'introduction du rapport « {report_title} ».

**Requête / tâche originale** : {query}

**Résumé des sections** :
{section_summaries}

Écrivez une introduction de ~150-200 mots présentant le contexte et la structure du rapport.
Renvoyez un paragraphe Markdown (pas de liste, pas de blocs de code).
""".strip()


CONCLUSION_PROMPT = """
Rédigez la conclusion du rapport « {report_title} ».

**Résumé du contenu des sections** :
{section_content}

Nombre total de preuves utilisées : {evidence_count}

Résumez les constats clés et proposez des recommandations (environ 150-200 mots).
Renvoyez un paragraphe Markdown.
""".strip()


TERMINOLOGY_PROMPT = """
À partir du texte ci-dessous, extrayez au maximum 10 termes clés et leur explication.
Renvoyez un objet JSON (clé -> explication) :
{section_text}
""".strip()
