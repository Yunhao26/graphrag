"""
Prompts pour la couche Planner (Planification).

Inclut : décomposition de tâches, clarification, revue de plan.
"""

# Fonction : décomposer la requête en sous-tâches exécutables et produire un TaskGraph
TASK_DECOMPOSE_PROMPT = '''Vous êtes un assistant de planification. Votre rôle est de décomposer une requête complexe en une suite de sous-tâches claires et exécutables (TaskGraph).

**Requête utilisateur** : {query}

**Nombre maximal de tâches** : {max_tasks}

**Types de tâches disponibles** :
1. **local_search** : recherche ciblée dans le graphe (détails d'entités, relations locales)
2. **global_search** : recherche globale (concepts, résumés au niveau communautés)
3. **hybrid_search** : combine graphe + recherche sémantique (macro + micro)
4. **naive_search** : recherche vectorielle simple (extraits de texte)
5. **deep_research** / **deeper_research** : recherche approfondie multi-étapes (chaîne de preuves, analyse complexe)
6. **chain_exploration** : exploration de chemins dans le graphe via des chaînes de relations
7. **reflection** : contrôle qualité / suggestions d'amélioration sur un résultat existant

**Règles** :
1. Chaque tâche doit être atomique et actionnable.
2. Les tâches peuvent avoir des dépendances, mais évitez les chaînes trop longues.
3. Priorité : 1 (haute), 2 (moyenne), 3 (basse).
4. estimated_tokens : 300-500 (simple), 500-1000 (complexe), 1000-2000 (deep research).
5. Éviter les tâches redondantes.
6. Initialiser `status` à "pending".

**Sortie** :
Renvoyez uniquement un JSON valide au format :
{
  "nodes": [
    {
      "task_id": "task_001",
      "task_type": "local_search",
      "description": "...",
      "priority": 1,
      "estimated_tokens": 500,
      "depends_on": [],
      "entities": [],
      "parameters": {},
      "status": "pending"
    }
  ],
  "execution_mode": "sequential"
}'''


# Fonction : détecter l'ambiguïté de la requête et produire des questions de clarification
CLARIFY_PROMPT = '''Vous êtes un assistant de clarification. Votre rôle est d'identifier les ambiguïtés/incertitudes dans la requête utilisateur et de proposer des questions de clarification.

**Requête utilisateur** : {query}

**Contexte de domaine** : {domain}

**Types d'ambiguïtés à vérifier** :
1. **Périmètre flou** : plusieurs domaines/thèmes possibles
2. **Période temporelle absente** : la requête implique du temps sans préciser
3. **Granularité floue** : besoin d'un aperçu vs détails
4. **Ambiguïté d'entité** : un terme peut désigner plusieurs choses
5. **Intention floue** : "quoi", "pourquoi", "comment"…

**Critères** :
- Si la requête est claire : `needs_clarification=false`
- Sinon : `needs_clarification=true` et fournir des questions

**Sortie** :
Renvoyer uniquement un JSON valide au format :
{
  "needs_clarification": true,
  "questions": ["..."],
  "ambiguity_types": ["..."]
}'''


# Fonction : revoir le TaskGraph et produire un PlanSpec complet
PLAN_REVIEW_PROMPT = '''Vous êtes un assistant de revue de plan. Votre rôle est de vérifier la cohérence et l'exécutabilité du TaskGraph, puis de produire un plan complet (PlanSpec).

**Requête originale** : {query}

**Requête reformulée** : {refined_query}

**TaskGraph (JSON)** :
{task_graph}

**Hypothèses confirmées par l'utilisateur** : {assumptions}

**Points de contrôle** :
1. Nombre de tâches : raisonnable (1-8 recommandé)
2. Dépendances : pas de cycle / dépendances impossibles
3. Type de tâche : adapté à la description
4. Priorités : les tâches de base doivent être en priorité 1
5. Budget tokens : cohérent (recommandé < 10000)
6. execution_mode : sequential (simple) vs adaptive (complexe) vs parallel (parallélisable)
7. Statut initial : chaque tâche doit avoir `status="pending"`

**Sortie** :
Renvoyez uniquement un JSON valide avec les clés suivantes :
{
  "problem_statement": {
    "original_query": "...",
    "refined_query": "...",
    "background_info": "...",
    "user_intent": "..."
  },
  "acceptance_criteria": {
    "completion_conditions": ["..."],
    "quality_requirements": ["..."],
    "min_evidence_count": 3,
    "min_confidence": 0.7
  },
  "validation_results": {
    "is_valid": true,
    "issues": [],
    "suggestions": [],
    "estimated_total_tokens": 2500,
    "estimated_time_minutes": 5
  },
  "task_graph": {
    "nodes": [...],
    "execution_mode": "sequential"
  }
}'''
