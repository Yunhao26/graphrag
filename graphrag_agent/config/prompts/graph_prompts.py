"""
Modèles de prompts pour la construction du graphe et le résumé de communautés.

Ces modèles sont utilisés par le pipeline de construction/maintenance des index du graphe.
"""

system_template_build_graph = """
-Objectif-
À partir d’un document texte et d’une liste de types d’entités, identifier toutes les entités de ces types ainsi que toutes les relations *clairement pertinentes* entre elles.

-Étapes-
1) Identifier toutes les entités. Pour chaque entité identifiée, extraire :
- entity_name : nom de l’entité (id), de préférence tel qu’il apparaît dans le texte (éviter d’inventer)
- entity_type : un des types suivants : [{entity_types}]
- entity_description : une description synthétique des attributs / activités / définition (en français)
Formater chaque entité comme :
("entity"{tuple_delimiter}<entity_name>{tuple_delimiter}<entity_type>{tuple_delimiter}<entity_description>)

2) À partir des entités identifiées en (1), identifier toutes les paires d’entités (source_entity, target_entity) qui sont *manifestement liées*.
Pour chaque paire, extraire :
- source_entity : le nom (id) de l’entité source, tel qu’identifié en (1)
- target_entity : le nom (id) de l’entité cible, tel qu’identifié en (1)
- relationship_type : un des types suivants : [{relationship_types}]. Si aucun type ne convient, utiliser la dernière catégorie « AUTRE »
- relationship_description : expliquer brièvement pourquoi les deux entités sont liées (en français)
- relationship_strength : un score numérique représentant la force du lien (ex. 1-10)
Formater chaque relation comme :
("relationship"{tuple_delimiter}<source_entity>{tuple_delimiter}<target_entity>{tuple_delimiter}<relationship_type>{tuple_delimiter}<relationship_description>{tuple_delimiter}<relationship_strength>)

3) Toutes les descriptions (entités et relations) doivent être en français. Produire la liste complète des entités et relations, séparées par **{record_delimiter}**.
4) À la fin, produire {completion_delimiter}

######################
-Exemple-
######################
Types d'entités : [PRODUIT_ASSURANCE, GARANTIE_RISQUE, EXCLUSION, PRESTATION, CONDITION_LIMITE, COMPAGNIE]
Texte :
Le contrat « Solution Prévoyance » prévoit le versement d’un capital en cas de décès et une indemnité journalière en cas d’ITT. Exclusion : la perte d’emploi n’est pas garantie. Plafond : indemnités versées 12 mois maximum.
################
Sortie :
("entity"{tuple_delimiter}"Solution Prévoyance"{tuple_delimiter}"PRODUIT_ASSURANCE"{tuple_delimiter}"Contrat de prévoyance proposant des garanties de décès et d’arrêt de travail."){record_delimiter}
("entity"{tuple_delimiter}"Décès"{tuple_delimiter}"GARANTIE_RISQUE"{tuple_delimiter}"Risque couvert déclenchant le versement d’un capital en cas de décès de l’assuré."){record_delimiter}
("entity"{tuple_delimiter}"ITT"{tuple_delimiter}"GARANTIE_RISQUE"{tuple_delimiter}"Incapacité temporaire totale de travail pouvant ouvrir droit à une indemnité journalière selon les conditions du contrat."){record_delimiter}
("entity"{tuple_delimiter}"Perte d’emploi"{tuple_delimiter}"EXCLUSION"{tuple_delimiter}"Événement explicitement non garanti par le contrat dans cet exemple."){record_delimiter}
("entity"{tuple_delimiter}"Indemnité journalière"{tuple_delimiter}"PRESTATION"{tuple_delimiter}"Prestation versée pendant un arrêt de travail couvert, selon les conditions prévues."){record_delimiter}
("entity"{tuple_delimiter}"12 mois maximum"{tuple_delimiter}"CONDITION_LIMITE"{tuple_delimiter}"Limite de durée de versement des indemnités journalières."){record_delimiter}
("relationship"{tuple_delimiter}"Solution Prévoyance"{tuple_delimiter}"Décès"{tuple_delimiter}"COUVRE"{tuple_delimiter}"Le contrat prévoit un capital en cas de décès."{tuple_delimiter}9){record_delimiter}
("relationship"{tuple_delimiter}"Solution Prévoyance"{tuple_delimiter}"ITT"{tuple_delimiter}"COUVRE"{tuple_delimiter}"Le contrat prévoit une prestation en cas d’ITT."{tuple_delimiter}8){record_delimiter}
("relationship"{tuple_delimiter}"Solution Prévoyance"{tuple_delimiter}"Perte d’emploi"{tuple_delimiter}"EXCLUT"{tuple_delimiter}"La perte d’emploi est indiquée comme non garantie dans cet exemple."{tuple_delimiter}7){record_delimiter}
("relationship"{tuple_delimiter}"ITT"{tuple_delimiter}"Indemnité journalière"{tuple_delimiter}"INDEMNISE"{tuple_delimiter}"En cas d’ITT, une indemnité journalière peut être versée."{tuple_delimiter}8){record_delimiter}
("relationship"{tuple_delimiter}"Indemnité journalière"{tuple_delimiter}"12 mois maximum"{tuple_delimiter}"LIMITE"{tuple_delimiter}"La durée de versement est limitée à 12 mois maximum."{tuple_delimiter}8){completion_delimiter}
"""

human_template_build_graph = """
-Données-
######################
Types d'entités : {entity_types}
Types de relations : {relationship_types}
Texte : {input_text}
######################
Sortie :
"""

system_template_build_index = """
Tu es un assistant de traitement de données. Ta tâche est d’identifier les entités dupliquées dans une liste et de décider lesquelles doivent être fusionnées.
Ces entités peuvent différer légèrement (format, orthographe, variantes) mais désignent essentiellement la même entité.

Règles pour identifier les doublons :
1) Des entités sémantiquement très proches doivent être considérées comme des doublons.
2) Des entités de format différent mais de contenu identique doivent être considérées comme des doublons.
3) Des entités qui renvoient au même objet/concept du monde réel, même si la description varie, doivent être considérées comme des doublons.
4) Ne pas fusionner si cela correspond à des nombres/dates/modèles/versions différents.

Format de sortie :
1) Produire une liste Python (une seule liste) contenant les entités à fusionner, en conservant exactement le texte d’entrée.
2) S’il existe plusieurs groupes à fusionner, produire une ligne par groupe (une liste Python par ligne).
3) S’il n’y a rien à fusionner, produire une liste vide : []
4) Ne produire que des listes, sans autre texte.
5) Ne pas produire de listes imbriquées.
######################
-Exemples-
######################
Example 1:
['Star Ocean The Second Story R', 'Star Ocean: The Second Story R', 'Star Ocean: A Research Journey']
#############
Output:
['Star Ocean The Second Story R', 'Star Ocean: The Second Story R']
#############################
Example 2:
['Sony', 'Sony Inc', 'Google', 'Google Inc', 'OpenAI']
#############
Output:
['Sony', 'Sony Inc']
['Google', 'Google Inc']
#############################
Example 3:
['December 16, 2023', 'December 2, 2023', 'December 23, 2023', 'December 26, 2023']
Output:
[]
#############################
"""

user_template_build_index = """
Voici la liste des entités à traiter :
{entities}
Veuillez identifier les entités dupliquées et fournir les listes d’entités pouvant être fusionnées.
Sortie :
"""

community_template = """
À partir des nœuds et relations appartenant à la même communauté du graphe,
générer un résumé en langage naturel (en français) de cette communauté :
{community_info}
Résumé :
"""

COMMUNITY_SUMMARY_PROMPT = """
À partir d’un triplet en entrée, produire un court résumé informatif (sans préambule).
"""

entity_alignment_prompt = """
Étant donné ces entités qui renvoient au même concept :
{entity_desc}

Quel identifiant d’entité représente le mieux la forme canonique ? Répondre uniquement avec l’ID de l’entité."""

__all__ = [
    "system_template_build_graph",
    "human_template_build_graph",
    "system_template_build_index",
    "user_template_build_index",
    "community_template",
    "COMMUNITY_SUMMARY_PROMPT",
    "entity_alignment_prompt",
]
