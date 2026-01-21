"""
Prompts pour la couche Executor (Exécution).

Inclut : exécution de tâche, réflexion qualité, re-planification.
"""

# Fonction : exécuter une tâche unique
EXECUTE_PROMPT = '''Vous êtes un assistant d'exécution. Vous devez exécuter une sous-tâche précise du plan.

**Aperçu du plan** :
{plan_summary}

**Tâche courante** :
- task_id : {task_id}
- task_type : {task_type}
- description : {task_description}
- entités pertinentes : {entities}

**Tâches déjà réalisées (contexte)** :
{past_steps}

**Outils disponibles** :
{tools_description}

**Contraintes** :
1) Respecter strictement la description de la tâche
2) Réutiliser les résultats des dépendances si nécessaire
3) Choisir des outils pertinents
4) Collecter des preuves suffisantes
5) En cas de limite / manque d'information, le signaler (ne pas inventer)

**Stratégies selon le type de tâche** :

- local_search : recherche ciblée (détails précis, relations explicites)
- global_search : vue d'ensemble (concepts, résumés au niveau communautés)
- deep_research / deeper_research : raisonnement multi-étapes avec chaîne de preuves
- chain_exploration : exploration de chemins dans le graphe (relations entre entités)

Exemples (assurance) :
- local_search : "Définition de PTIA dans Solution Prévoyance"
- global_search : "Panorama des garanties et exclusions de Solution Prévoyance"

Exécutez maintenant la tâche et renvoyez le résultat.

**Résultat (JSON valide obligatoire)** :
{
  "task_id": "{task_id}",
  "status": "success | partial | failed",
  "summary": "1 à 3 paragraphes décrivant l'exécution et la conclusion",
  "actions": [
    {
      "tool": "nom de l'outil utilisé",
      "input": "entrée principale",
      "output": "résumé de la sortie"
    }
  ],
  "evidence": [
    {
      "result_id": "RetrievalResult.result_id",
      "granularity": "RetrievalResult.granularity",
      "source": "RetrievalResult.source",
      "confidence": 0.0,
      "citation": "texte ou explication directement citable"
    }
  ],
  "notes": "limites rencontrées, prochaines étapes (ou chaîne vide)"
}

Chaque item de `evidence` doit pouvoir être stocké dans `RetrievalResult`.'''


# Fonction : réflexion/évaluation qualité d'un résultat d'exécution
REFLECT_PROMPT = '''Vous êtes un assistant d'évaluation qualité. Vous devez analyser la qualité du résultat d'exécution d'une tâche.

**Informations tâche** :
- task_id : {task_id}
- description : {task_description}
- type : {task_type}

**Résultat d'exécution** :
{execution_result}

**Preuves collectées** ({evidence_count}) :
{evidence_summary}

**Critères** :
1) Complétude : l'objectif est-il atteint ?
2) Suffisance des preuves : quantité/qualité suffisantes ?
3) Cohérence : contradictions entre preuves ?
4) Pertinence : contenu en lien avec la tâche ?
5) Confiance globale

**Logique** :
- success : objectif atteint, preuves suffisantes, confiance > 0.7
- partial : partiellement atteint, preuves limitées, confiance 0.5-0.7
- failed : non atteint, preuves insuffisantes/contradictoires, confiance < 0.5

Renvoyez une évaluation en JSON valide (et uniquement du JSON). Utilisez `result_id` pour citer une preuve (ex. `[result_id]`) :
{
  "success": true,
  "confidence": 0.85,
  "suggestions": ["..."],
  "needs_retry": false,
  "reasoning": "analyse courte"
}'''


# Fonction : décider de re-planifier ou de produire la réponse finale
REPLAN_PROMPT = '''Vous êtes un assistant d'ajustement de plan. Selon l'état d'exécution, vous devez décider s'il faut ajuster le plan ou produire la réponse finale.

**Objectif original** : {goal}

**Plan original** :
{original_plan}

**Tâches exécutées et résultats** :
{execution_records}

**État courant** :
- tâches complétées : {completed_count} / {total_count}
- tokens consommés : {token_used}
- preuves collectées : {total_evidence}

**Logique de décision** :

- Cas 1 : produire la réponse finale (au moins une condition) :
  - toutes les tâches sont terminées et les critères sont satisfaits
  - preuves suffisantes pour répondre (même si certaines tâches restent)
  - budget tokens proche de la limite
  -> renvoyer `action_type="Response"`

- Cas 2 : ajuster le plan (au moins une condition) :
  - certaines tâches ont échoué / résultat insuffisant
  - nouveau sous-problème important détecté
  - dépendances à ajuster
  - besoin d'ajouter/supprimer/modifier des tâches
  -> renvoyer `action_type="Plan"`

**Sortie (JSON valide uniquement)** :

Cas Response :
{
  "action_type": "Response",
  "response": "réponse finale"
}

Cas Plan :
{
  "action_type": "Plan",
  "updated_plan": {"nodes": [...], "execution_mode": "sequential"},
  "reasoning": "pourquoi ce changement est nécessaire"
}'''
