import re
import json
import time
from typing import List, Dict, Any
import logging
import traceback
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from graphrag_agent.search.tool.reasoning.nlp import extract_between
from graphrag_agent.config.prompts import (
    BEGIN_SEARCH_QUERY,
    BEGIN_SEARCH_RESULT,
    END_SEARCH_RESULT,
    REASON_PROMPT,
    END_SEARCH_QUERY,
    INITIAL_THINKING_PROMPT,
    HYPOTHESIS_GENERATION_PROMPT,
    HYPOTHESIS_VERIFICATION_PROMPT,
    VERIFICATION_STATUS_PROMPT,
    UPDATE_THINKING_PROMPT,
    COUNTERFACTUAL_ANALYSIS_PROMPT,
    COUNTERFACTUAL_COMPARISON_PROMPT,
)

# region agent log
def _dbg(hypothesisId: str, location: str, message: str, data: Dict[str, Any]) -> None:
    try:
        with open(r"c:\Users\ZHOU\graph-rag-agent\.cursor\debug.log", "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "sessionId": "debug-session",
                        "runId": "pre-fix",
                        "hypothesisId": hypothesisId,
                        "location": location,
                        "message": message,
                        "data": data,
                        "timestamp": int(time.time() * 1000),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    except Exception:
        pass


def _has_zh(s: Any) -> bool:
    try:
        return bool(re.search(r"[\u4e00-\u9fff]", str(s)))
    except Exception:
        return False
# endregion


class ThinkingEngine:
    """
    Moteur de réflexion : gère un processus de raisonnement itératif (multi-étapes)
    et maintient l'historique/les branches de raisonnement.
    """
    
    def __init__(self, llm):
        """
        Initialiser le moteur de réflexion.
        
        Args:
            llm: instance LLM utilisée pour générer le contenu de réflexion
        """
        self.llm = llm
        self.all_reasoning_steps = []
        self.msg_history = []
        self.executed_search_queries = []
        self.hypotheses = []  # hypothèses
        self.verification_chain = []  # étapes de vérification
        self.reasoning_tree = {}  # arbre de raisonnement
        self.current_branch = "main"  # branche courante
    
    def initialize_with_query(self, query: str):
        """Initialiser l'historique avec la requête."""
        _dbg(
            "DR-H1",
            "thinking.py:initialize_with_query",
            "init msg_history seed",
            {"query_len": len(query or ""), "seed_has_zh": _has_zh(f'Question:\"{query}\"')},
        )
        self.all_reasoning_steps = []
        self.msg_history = [{"role": "user", "content": f'Question:"{query}"\n'}]
        self.executed_search_queries = []
        self.hypotheses = []
        self.verification_chain = []
        self.reasoning_tree = {"main": []}  # branche principale
        self.current_branch = "main"
    
    def generate_initial_thinking(self):
        """Générer une première étape de réflexion."""
        prompt = INITIAL_THINKING_PROMPT
        _dbg(
            "DR-H2",
            "thinking.py:generate_initial_thinking",
            "about to invoke llm for initial thinking",
            {
                "prompt_has_zh": _has_zh(prompt),
                "user_has_zh": _has_zh(self.msg_history[0]["content"]) if self.msg_history else None,
            },
        )
        response = self.llm.invoke([
            {"role": "system", "content": prompt},
            {"role": "user", "content": self.msg_history[0]["content"]}
        ])
        
        content = response.content if hasattr(response, 'content') else str(response)
        _dbg(
            "DR-H3",
            "thinking.py:generate_initial_thinking",
            "llm returned initial thinking",
            {"out_has_zh": _has_zh(content), "out_len": len(content or "")},
        )
        self.add_reasoning_step(content)
        
        return content
    
    def generate_hypotheses(self, initial_thinking):
        """
        Générer plusieurs hypothèses plausibles.
        
        Args:
            initial_thinking: contenu de réflexion initial
            
        Returns:
            List[Dict]: liste d'hypothèses
        """
        prompt = HYPOTHESIS_GENERATION_PROMPT.format(initial_thinking=initial_thinking)
        
        response = self.llm.invoke(prompt)
        content = response.content if hasattr(response, 'content') else str(response)
        
        # Parsing des hypothèses
        try:            
            # Extraire la partie JSON
            json_match = re.search(r'\[.*\]', content, re.DOTALL)
            if json_match:
                hypotheses = json.loads(json_match.group(0))
                self.hypotheses = hypotheses
                
                # Ajouter les hypothèses à l'historique de raisonnement
                hypothesis_step = "Hypothèses générées :\n"
                for i, hyp in enumerate(hypotheses):
                    hypothesis_step += f"Hypothèse {i+1} : {hyp['hypothesis']}\n"
                    hypothesis_step += f"Raison : {hyp['reasoning']}\n\n"
                
                self.add_reasoning_step(hypothesis_step)
                return hypotheses
            else:
                # Fallback : extraction via regex
                return self._extract_hypotheses_fallback(content)
        except Exception as e:
            print(f"Échec de parsing des hypothèses : {e}")
            return self._extract_hypotheses_fallback(content)
    
    def _extract_hypotheses_fallback(self, content):
        """
        Fallback : lorsque le parsing JSON échoue, extraire des hypothèses via regex.
        
        Args:
            content: texte contenant des hypothèses
            
        Returns:
            List[Dict]: liste d'hypothèses
        """        
        hypotheses = []
        
        # Chercher un format du type "Hypothèse 1: ... Raison: ..."
        hypothesis_pattern = re.compile(r"Hypoth[eè]se\s*\d+[:：]?\s*(.*?)(?=Hypoth[eè]se\s*\d+[:：]?|$)", re.DOTALL)
        matches = hypothesis_pattern.findall(content)
        
        for i, match in enumerate(matches):
            # Séparer hypothèse et raison si possible
            parts = re.split(r"Raison[:：]", match, 1)
            
            if len(parts) == 2:
                hypothesis, reasoning = parts
            else:
                hypothesis = parts[0]
                reasoning = ""
                
            hypotheses.append({
                "hypothesis": hypothesis.strip(),
                "reasoning": reasoning.strip()
            })
        
        # Si aucune hypothèse n'est détectée, créer une hypothèse par défaut
        if not hypotheses:
            hypotheses = [{
                "hypothesis": "La question nécessite probablement davantage de contexte.",
                "reasoning": "L'analyse initiale ne permet pas de dégager une direction claire."
            }]
            
        # Mettre à jour l'état du moteur
        self.hypotheses = hypotheses
        
        # Ajouter au journal de raisonnement
        hypothesis_step = "Hypothèses générées :\n"
        for i, hyp in enumerate(hypotheses):
            hypothesis_step += f"Hypothèse {i+1} : {hyp['hypothesis']}\n"
            hypothesis_step += f"Raison : {hyp['reasoning']}\n\n"
        
        self.add_reasoning_step(hypothesis_step)
        
        return hypotheses
    
    def verify_hypothesis(self, hypothesis):
        """
        Vérifier une hypothèse.
        
        Args:
            hypothesis: hypothèse à vérifier
            
        Returns:
            Dict: résultat de vérification
        """
        prompt = HYPOTHESIS_VERIFICATION_PROMPT.format(
            hypothesis_text=hypothesis["hypothesis"],
            reasoning_text=hypothesis["reasoning"],
        )
        
        response = self.llm.invoke(prompt)
        verification = response.content if hasattr(response, 'content') else str(response)
        
        # Construire le résultat de vérification
        verification_result = {
            "hypothesis": hypothesis['hypothesis'],
            "verification": verification,
            "status": self._assess_verification_status(verification)
        }
        
        # Ajouter à la chaîne de vérification
        self.verification_chain.append(verification_result)
        
        # Ajouter au journal de raisonnement
        self.add_reasoning_step(f"Vérification de l'hypothèse : {hypothesis['hypothesis']}\n\n{verification}")
        
        return verification_result
    
    def _assess_verification_status(self, verification):
        """
        Évaluer le statut de vérification.
        
        Args:
            verification: texte de vérification
            
        Returns:
            str: statut (supported/rejected/uncertain)
        """
        # Analyser le texte pour déterminer le statut
        prompt = VERIFICATION_STATUS_PROMPT.format(verification=verification)
        
        try:
            response = self.llm.invoke(prompt)
            status = response.content if hasattr(response, 'content') else str(response)
            
            # Nettoyer et normaliser le statut
            status = status.strip().lower()
            
            if "support" in status:
                return "supported"
            elif "reject" in status:
                return "rejected"
            else:
                return "uncertain"
        except:
            # Par défaut : incertain
            return "uncertain"
    
    def think_deeper(self, query, context=None):
        """
        Démarrer le mode de réflexion approfondie.
        
        Args:
            query: question utilisateur
            context: contexte optionnel
            
        Returns:
            str: résultat de réflexion approfondie
        """
        # Initialiser l'historique
        self.initialize_with_query(query)
        
        # Ajouter le contexte (si fourni)
        if context:
            self.add_reasoning_step(f"Considérez le contexte suivant :\n{context}")
        
        # Générer une réflexion initiale
        initial_thinking = self.generate_initial_thinking()
        
        # Générer des hypothèses
        hypotheses = self.generate_hypotheses(initial_thinking)
        
        # Vérifier chaque hypothèse
        verifications = []
        for hypothesis in hypotheses:
            verification = self.verify_hypothesis(hypothesis)
            verifications.append(verification)
            
        # Mettre à jour le raisonnement en fonction des vérifications
        updated_thinking = self.update_thinking_based_on_verification(verifications)
        
        # Intégrer l'ensemble du processus de réflexion
        final_thinking = self.integrate_thinking_process(
            initial_thinking,
            hypotheses,
            verifications,
            updated_thinking
        )
        
        return final_thinking

    def update_thinking_based_on_verification(self, verifications):
        """
        Mettre à jour le raisonnement à partir des résultats de vérification.
        
        Args:
            verifications: liste des résultats de vérification
            
        Returns:
            str: raisonnement mis à jour
        """
        # Synthèse des vérifications
        verification_summary = "Synthèse des vérifications :\n"
        
        supported = []
        rejected = []
        uncertain = []
        
        for v in verifications:
            if v["status"] == "supported":
                supported.append(v["hypothesis"])
            elif v["status"] == "rejected":
                rejected.append(v["hypothesis"])
            else:
                uncertain.append(v["hypothesis"])
                
        verification_summary += f"- Hypothèses supportées : {len(supported)}\n"
        if supported:
            verification_summary += "  " + "\n  ".join(supported) + "\n"
            
        verification_summary += f"- Hypothèses rejetées : {len(rejected)}\n"
        if rejected:
            verification_summary += "  " + "\n  ".join(rejected) + "\n"
            
        verification_summary += f"- Hypothèses incertaines : {len(uncertain)}\n"
        if uncertain:
            verification_summary += "  " + "\n  ".join(uncertain) + "\n"
        
        # Ajouter la synthèse au journal
        self.add_reasoning_step(verification_summary)
        
        # Générer une version mise à jour via LLM
        prompt = UPDATE_THINKING_PROMPT.format(
            verification_summary=verification_summary
        )
        
        response = self.llm.invoke(prompt)
        updated_thinking = response.content if hasattr(response, 'content') else str(response)
        
        # Ajouter au journal
        self.add_reasoning_step(f"Raisonnement mis à jour :\n\n{updated_thinking}")
        
        return updated_thinking
    
    def integrate_thinking_process(self, initial_thinking, hypotheses, verifications, updated_thinking):
        """
        Intégrer toutes les étapes de réflexion.
        
        Args:
            initial_thinking: réflexion initiale
            hypotheses: liste d'hypothèses
            verifications: résultats de vérification
            updated_thinking: raisonnement mis à jour
            
        Returns:
            str: processus de réflexion intégré
        """
        # Construire un document de réflexion complet
        integrated_thinking = "# Processus de réflexion\n\n"
        integrated_thinking += "## Analyse initiale\n\n"
        integrated_thinking += initial_thinking + "\n\n"
        
        integrated_thinking += "## Génération d'hypothèses\n\n"
        for i, hyp in enumerate(hypotheses):
            integrated_thinking += f"### Hypothèse {i+1} : {hyp['hypothesis']}\n"
            integrated_thinking += f"{hyp['reasoning']}\n\n"
        
        integrated_thinking += "## Vérification des hypothèses\n\n"
        for i, ver in enumerate(verifications):
            status_map = {
                "supported": "✅ supportée",
                "rejected": "❌ rejetée",
                "uncertain": "❓ incertaine",
            }
            status = status_map.get(ver["status"], "inconnu")
            
            integrated_thinking += f"### Vérification {i+1} : {ver['hypothesis']} [{status}]\n"
            integrated_thinking += f"{ver['verification']}\n\n"
        
        integrated_thinking += "## Conclusion\n\n"
        integrated_thinking += updated_thinking
        
        return integrated_thinking
    
    def add_reasoning_step(self, content: str):
        """
        Ajouter une étape de raisonnement.
        
        Args:
            content: contenu de l'étape
        """
        self.all_reasoning_steps.append(content)
        
        # Mettre à jour l'arbre de raisonnement
        if self.current_branch not in self.reasoning_tree:
            self.reasoning_tree[self.current_branch] = []
            
        self.reasoning_tree[self.current_branch].append({
            "content": content,
            "timestamp": time.time()
        })
    
    def branch_reasoning(self, branch_name: str, base_branch: str = "main"):
        """
        Créer une branche de raisonnement.
        
        Args:
            branch_name: nom de la branche
            base_branch: branche de base
        """
        # S'assurer que la branche de base existe
        if base_branch not in self.reasoning_tree:
            base_branch = "main"
            
        # Créer une nouvelle branche
        self.reasoning_tree[branch_name] = []
        
        # Copier le contenu de la branche de base
        for step in self.reasoning_tree[base_branch]:
            self.reasoning_tree[branch_name].append(step.copy())
            
        # Basculer vers la nouvelle branche
        self.current_branch = branch_name
        
        # Ajouter une trace
        self.add_reasoning_step(f"Branche créée : {branch_name} (base : {base_branch})")
    
    def switch_branch(self, branch_name: str):
        """
        Changer de branche de raisonnement.
        
        Args:
            branch_name: nom de la branche
        """
        # S'assurer que la branche existe
        if branch_name not in self.reasoning_tree:
            return False
            
        # Changer de branche
        self.current_branch = branch_name
        return True
    
    def merge_branches(self, source_branch: str, target_branch: str = "main"):
        """
        Fusionner des branches de raisonnement.
        
        Args:
            source_branch: branche source
            target_branch: branche cible
            
        Returns:
            bool: succès de la fusion
        """
        # S'assurer que les branches existent
        if source_branch not in self.reasoning_tree or target_branch not in self.reasoning_tree:
            return False
            
        # Récupérer les étapes propres à la branche source
        source_steps = self.reasoning_tree[source_branch]
        target_steps = self.reasoning_tree[target_branch]
        
        # Trouver les étapes uniques de la source
        source_unique_steps = []
        target_step_contents = [step["content"] for step in target_steps]
        
        for step in source_steps:
            if step["content"] not in target_step_contents:
                source_unique_steps.append(step)
        
        # Ajouter les étapes uniques à la cible
        for step in source_unique_steps:
            self.reasoning_tree[target_branch].append(step.copy())
            
        # Ajouter une trace de fusion
        merged_step = {
            "content": f"Fusion des branches : {source_branch} → {target_branch}",
            "timestamp": time.time()
        }
        self.reasoning_tree[target_branch].append(merged_step)
        
        # Basculer vers la branche cible
        self.current_branch = target_branch
        
        return True
    
    def counter_factual_analysis(self, hypothesis: str):
        """
        Effectuer une analyse contrefactuelle.
        
        Args:
            hypothesis: contenu de l'hypothèse
            
        Returns:
            str: résultat de la comparaison contrefactuelle
        """
        # Créer une branche contrefactuelle
        branch_name = f"counter_factual_{int(time.time())}"
        self.branch_reasoning(branch_name)
        
        # Ajouter l'hypothèse contrefactuelle
        self.add_reasoning_step(f"Hypothèse contrefactuelle : {hypothesis}")
        
        # Raisonner à partir de l'hypothèse
        prompt = COUNTERFACTUAL_ANALYSIS_PROMPT.format(hypothesis=hypothesis)
        
        response = self.llm.invoke(prompt)
        counter_analysis = response.content if hasattr(response, 'content') else str(response)
        
        # Ajouter le résultat
        self.add_reasoning_step(f"Résultat de l'analyse contrefactuelle :\n\n{counter_analysis}")
        
        # Comparer raisonnement original vs contrefactuel
        prompt = COUNTERFACTUAL_COMPARISON_PROMPT.format(hypothesis=hypothesis)
        
        response = self.llm.invoke(prompt)
        comparison = response.content if hasattr(response, 'content') else str(response)
        
        # Ajouter la comparaison
        self.add_reasoning_step(f"Comparaison (original vs contrefactuel) :\n\n{comparison}")
        
        # Revenir à la branche principale
        self.switch_branch("main")
        
        # Ajouter une synthèse
        self.add_reasoning_step(
            f"Synthèse contrefactuelle : si {hypothesis}, alors {self._extract_conclusion(counter_analysis)}"
        )
        
        return comparison
    
    def _extract_conclusion(self, analysis):
        """
        Extraire une conclusion du texte d'analyse.
        
        Args:
            analysis: texte d'analyse
            
        Returns:
            str: conclusion extraite
        """
        # Marqueurs typiques de conclusion
        conclusion_markers = ["Conclusion", "Synthèse", "Donc", "Ainsi", "En résumé"]
        
        for marker in conclusion_markers:
            marker_index = analysis.find(marker)
            if marker_index != -1:
                # Extraire la ligne marquée comme conclusion
                conclusion = analysis[marker_index:]
                # Limiter la longueur
                conclusion = conclusion.split("\n")[0]
                if len(conclusion) > 100:
                    conclusion = conclusion[:100] + "..."
                return conclusion
                
        # Sinon, retourner le dernier paragraphe
        paragraphs = analysis.split("\n\n")
        if paragraphs:
            last_paragraph = paragraphs[-1]
            if len(last_paragraph) > 100:
                last_paragraph = last_paragraph[:100] + "..."
            return last_paragraph
            
        # Si vide, retourner un texte par défaut
        return "Impossible d'extraire une conclusion explicite."
    
    def remove_query_tags(self, text: str) -> str:
        """
        Supprimer les balises de requête de recherche du texte.
        
        Args:
            text: texte contenant les balises
            
        Returns:
            str: texte sans balises
        """
        pattern = re.escape(BEGIN_SEARCH_QUERY) + r"(.*?)" + re.escape(END_SEARCH_QUERY)
        return re.sub(pattern, "", text, flags=re.DOTALL)
    
    def remove_result_tags(self, text: str) -> str:
        """
        Supprimer les balises de résultats de recherche du texte.
        
        Args:
            text: texte contenant les balises
            
        Returns:
            str: texte sans balises
        """
        pattern = re.escape(BEGIN_SEARCH_RESULT) + r"(.*?)" + re.escape(END_SEARCH_RESULT)
        return re.sub(pattern, "", text, flags=re.DOTALL)
    
    def extract_queries(self, text: str) -> List[str]:
        """
        Extraire les requêtes de recherche d'un texte.
        
        Args:
            text: texte contenant des requêtes
            
        Returns:
            List[str]: liste des requêtes extraites
        """
        return extract_between(text, BEGIN_SEARCH_QUERY, END_SEARCH_QUERY)
    
    def generate_next_query(self) -> Dict[str, Any]:
        """
        Générer la prochaine requête de recherche.
        
        Returns:
            Dict: dictionnaire contenant l'état et les requêtes
        """
        # Utiliser le LLM pour déterminer la prochaine requête
        formatted_messages = [SystemMessage(content=REASON_PROMPT)] + self.msg_history
        
        try:
            # Appeler le LLM pour générer la requête
            msg = self.llm.invoke(formatted_messages)
            query_think = msg.content if hasattr(msg, 'content') else str(msg)
            
            # Nettoyer la réponse
            query_think = re.sub(r"<think>.*</think>", "", query_think, flags=re.DOTALL)
            if not query_think:
                return {"status": "empty", "content": None, "queries": []}
                
            # Mettre à jour le journal de raisonnement
            clean_think = self.remove_query_tags(query_think)
            self.add_reasoning_step(query_think)
            
            # Extraire les requêtes de recherche depuis la réponse
            queries = self.extract_queries(query_think)
            
            # Si aucune requête n'est générée, décider si on doit terminer
            if not queries:
                # Vérifier si le texte indique que la réponse finale est prête
                if "**Réponse**" in query_think or "informations suffisantes" in query_think:
                    return {
                        "status": "answer_ready", 
                        "content": query_think,
                        "queries": []
                    }
                
                # Sinon, continuer sans requête
                return {
                    "status": "no_query", 
                    "content": query_think,
                    "queries": []
                }
            
            # Des requêtes existent, continuer
            return {
                "status": "has_query", 
                "content": query_think,
                "queries": queries
            }
            
        except Exception as e:
            error_msg = f"Erreur lors de la génération de requête : {str(e)}\n{traceback.format_exc()}"
            logging.error(error_msg)
            return {"status": "error", "error": error_msg, "queries": []}
    
    def add_ai_message(self, content: str):
        """
        Ajouter un message IA à l'historique.
        
        Args:
            content: contenu du message
        """
        self.msg_history.append(AIMessage(content=content))
    
    def add_human_message(self, content: str):
        """
        Ajouter un message utilisateur à l'historique.
        
        Args:
            content: contenu du message
        """
        self.msg_history.append(HumanMessage(content=content))
    
    def update_continue_message(self):
        """Mettre à jour le dernier message pour demander de poursuivre le raisonnement."""
        if len(self.msg_history) > 0:
            # Déterminer le type du dernier message
            last_message = self.msg_history[-1]
            
            if isinstance(last_message, dict) and "role" in last_message:
                # Message sous forme dict
                if last_message["role"] == "assistant":
                    self.add_human_message("Veuillez poursuivre le raisonnement à partir des nouvelles informations.\n")
                else:
                    # Mettre à jour le dernier message utilisateur
                    last_content = last_message.get("content", "")
                    self.msg_history[-1] = {"role": "user", "content": last_content + "\n\nVeuillez poursuivre le raisonnement à partir des nouvelles informations.\n"}
            else:
                # Message objet (AIMessage, HumanMessage, etc.)
                if hasattr(last_message, "role") and last_message.role == "assistant":
                    self.add_human_message("Veuillez poursuivre le raisonnement à partir des nouvelles informations.\n")
                elif hasattr(last_message, "content"):
                    # Mettre à jour le dernier message utilisateur
                    last_content = last_message.content
                    self.msg_history[-1] = {"role": "user", "content": last_content + "\n\nVeuillez poursuivre le raisonnement à partir des nouvelles informations.\n"}
        
    def prepare_truncated_reasoning(self) -> str:
        """
        Préparer un historique de raisonnement tronqué (conserver l'essentiel pour réduire les tokens).
        
        Returns:
            str: historique tronqué
        """
        all_reasoning_steps = self.all_reasoning_steps
        
        if not all_reasoning_steps:
            return ""
            
        # Si <= 5 étapes, garder tout
        if len(all_reasoning_steps) <= 5:
            steps_text = ""
            for i, step in enumerate(all_reasoning_steps):
                steps_text += f"Step {i + 1}: {step}\n\n"
            return steps_text.strip()
        
        # Sinon, garder la première, les 4 dernières et celles contenant requêtes/résultats
        important_steps = []
        
        # Toujours inclure la première
        important_steps.append((0, all_reasoning_steps[0]))
        
        # Inclure les 4 dernières
        for i in range(max(1, len(all_reasoning_steps) - 4), len(all_reasoning_steps)):
            important_steps.append((i, all_reasoning_steps[i]))
        
        # Inclure les étapes intermédiaires contenant requêtes/résultats
        for i in range(1, len(all_reasoning_steps) - 4):
            step = all_reasoning_steps[i]
            if BEGIN_SEARCH_QUERY in step or BEGIN_SEARCH_RESULT in step:
                important_steps.append((i, step))
        
        # Trier selon l'ordre original
        important_steps.sort(key=lambda x: x[0])
        
        # Formater le résultat
        truncated = ""
        prev_idx = -1
        
        for idx, step in important_steps:
            # Ajouter une ellipsis si saut
            if idx > prev_idx + 1:
                truncated += "...\n\n"
            
            truncated += f"Step {idx + 1}: {step}\n\n"
            prev_idx = idx
        
        return truncated.strip()
    
    def get_full_thinking(self) -> str:
        """
        Obtenir le processus de réflexion complet.
        
        Returns:
            str: réflexion formatée
        """
        thinking = "<think>\n"
        
        for step in self.all_reasoning_steps:
            clean_step = self.remove_query_tags(step)
            clean_step = self.remove_result_tags(clean_step)
            thinking += clean_step + "\n\n"
            
        thinking += "</think>"
        return thinking
    
    def has_executed_query(self, query: str) -> bool:
        """
        Vérifier si une requête identique a déjà été exécutée.
        
        Args:
            query: chaîne de requête
            
        Returns:
            bool: déjà exécutée ou non
        """
        return query in self.executed_search_queries
    
    def add_executed_query(self, query: str):
        """
        Ajouter une requête exécutée.
        
        Args:
            query: chaîne de requête exécutée
        """
        self.executed_search_queries.append(query)
