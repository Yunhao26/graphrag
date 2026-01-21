from typing import List, Dict, AsyncGenerator, Optional
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import asyncio
import re

from graphrag_agent.config.prompts import (
    LC_SYSTEM_PROMPT,
    DEEP_RESEARCH_THINKING_SUMMARY_PROMPT,
    EXPLORATION_SUMMARY_PROMPT,
    CONTRADICTION_IMPACT_PROMPT,
)
from graphrag_agent.config.settings import response_type
from graphrag_agent.search.tool.deeper_research_tool import DeeperResearchTool
from graphrag_agent.search.tool.deep_research_tool import DeepResearchTool 

from graphrag_agent.agents.base import BaseAgent


class DeepResearchAgent(BaseAgent):
    """
    Agent de recherche approfondie
    
    Cet agent étend l'architecture de base et utilise des itérations de réflexion,
    de recherche et de raisonnement pour traiter des questions complexes.

    Principales caractéristiques :
    1) Processus de raisonnement explicite
    2) Recherche itérative
    3) Intégration d'information de meilleure qualité
    4) Support du streaming
    5) Connaissance de communauté + enrichissement via graphe de connaissances
    6) Raisonnement multi-branches + détection de contradictions
    7) Exploration du graphe de connaissances
    8) Analyse de chaîne de raisonnement
    """
    
    def __init__(self, use_deeper_tool=True):
        """
        Initialiser l'agent de recherche approfondie (version améliorée).
        
        Args:
            use_deeper_tool: activer l'outil de recherche amélioré
        """
        # Initialiser l'outil de recherche
        self.use_deeper_tool = use_deeper_tool
        
        if use_deeper_tool:
            # Utiliser l'outil amélioré
            try:
                self.research_tool = DeeperResearchTool()
                print("Outil de recherche approfondie amélioré chargé")
                
                # Charger des outils supplémentaires
                self.exploration_tool = self.research_tool.get_exploration_tool()
                self.reasoning_analysis_tool = self.research_tool.get_reasoning_analysis_tool()
                self.stream_tool = self.research_tool.get_stream_tool()
            except Exception as e:
                print(f"Échec de chargement de l'outil amélioré : {e}. Utilisation de la version standard.")
                self.research_tool = DeepResearchTool()
                self.use_deeper_tool = False
                
                # Outil standard
                self.stream_tool = self.research_tool.get_thinking_stream_tool()
        else:
            # Utiliser l'outil standard
            self.research_tool = DeepResearchTool()
            self.stream_tool = self.research_tool.get_thinking_stream_tool()
        
        # Dossier de cache
        self.cache_dir = "./cache/enhanced_research_agent"
        
        # Mode d'affichage du raisonnement
        self.show_thinking = False
        
        # Contexte de session
        self.session_context = {}
        
        # Chargeur d'enrichissement "community"
        if use_deeper_tool and hasattr(self.research_tool, 'community_search'):
            self.community_enhancer = self.research_tool.community_search
        else:
            self.community_enhancer = None

        # Appeler le constructeur parent
        super().__init__(cache_dir=self.cache_dir)
    
    def _setup_chains(self):
        """Configurer les chaînes : inutile ici car nous utilisons directement les tools."""
        pass
    
    def _setup_tools(self) -> List:
        """Configurer les tools selon le mode."""
        tools = []
        
        # Tool de base selon l'affichage du raisonnement
        if self.show_thinking:
            # Mode "raisonnement visible"
            tools.append(self.research_tool.get_thinking_tool())
        else:
            # Mode standard
            tools.append(self.research_tool.get_tool())
        
        # Tools améliorés (uniquement si tool amélioré activé)
        if self.use_deeper_tool:
            # Exploration du graphe
            tools.append(self.exploration_tool)
            
            # Analyse de chaîne de raisonnement
            tools.append(self.reasoning_analysis_tool)
        
        # Tool de streaming toujours présent
        tools.append(self.stream_tool)
            
        return tools
    
    def _add_retrieval_edges(self, workflow):
        """Ajouter les arêtes du workflow de retrieval vers generate."""
        workflow.add_edge("retrieve", "generate")
    
    def _extract_keywords(self, query: str) -> Dict[str, List[str]]:
        """Extraire des mots-clés depuis la requête."""
        # Utiliser l'outil de recherche pour l'extraction de mots-clés
        return self.research_tool.extract_keywords(query)
    
    def _generate_node(self, state):
        """Noeud de génération : gérer différents formats de sortie."""
        messages = state["messages"]
        
        # Obtenir de façon robuste la question et le résultat de recherche
        try:
            # La question originale est typiquement à -3
            question = messages[-3].content if len(messages) >= 3 else "Question introuvable"
            # Le résultat de recherche est à la fin
            retrieval_result = messages[-1].content if messages[-1] else "Aucune information pertinente trouvée"
        except Exception as e:
            return {"messages": [AIMessage(content=f"Erreur lors de la génération de la réponse : {str(e)}")]}

        # Essayer d'abord le cache global
        global_result = self.global_cache_manager.get(question)
        if global_result:
            self._log_execution("generate", 
                            {"question": question, "source": "cache_global"}, 
                            "cache global hit")
            return {"messages": [AIMessage(content=global_result)]}

        # Récupérer l'ID de session
        thread_id = state.get("configurable", {}).get("thread_id", "default")
            
        # Puis vérifier le cache de session
        cached_result = self.cache_manager.get(question, thread_id=thread_id)
        if cached_result:
            self._log_execution("generate", 
                            {"question": question, "source": "cache_session"}, 
                            "cache session hit")
            # Synchroniser vers le cache global
            self.global_cache_manager.set(question, cached_result)
            return {"messages": [AIMessage(content=cached_result)]}

        # Cas de sortie complexe (generator/dict)
        if isinstance(retrieval_result, (AsyncGenerator, Dict)) and not isinstance(retrieval_result, str):
            # Si dict avec 'answer', extraire la réponse
            if isinstance(retrieval_result, dict) and 'answer' in retrieval_result:
                answer = retrieval_result['answer']
                # Adapter selon la structure
                if '<think>' in answer and '</think>' in answer:
                    # Contient le raisonnement : extraire la réponse finale
                    clean_answer = re.sub(r'<think>.*?</think>\s*', '', answer, flags=re.DOTALL)
                    # Mettre en cache la réponse nettoyée
                    if clean_answer and len(clean_answer) > 10:
                        self.cache_manager.set(question, clean_answer, thread_id=thread_id)
                        self.global_cache_manager.set(question, clean_answer)
                    return {"messages": [AIMessage(content=clean_answer)]}
                else:
                    # Sans balise particulière
                    if answer and len(answer) > 10:
                        self.cache_manager.set(question, answer, thread_id=thread_id)
                        self.global_cache_manager.set(question, answer)
                    return {"messages": [AIMessage(content=answer)]}
            # Autres structures : renvoyer tel quel
            return {"messages": [AIMessage(content=retrieval_result)]}

        # Si ce n'est pas une chaîne contenant <think>, renvoyer directement
        if not isinstance(retrieval_result, str) or not retrieval_result.startswith("<think>"):
            # Renvoyer le résultat de recherche directement
            if self.cache_manager.validate_answer(question, retrieval_result):
                # Mettre à jour le cache session
                self.cache_manager.set(question, retrieval_result, thread_id=thread_id)
                # Mettre à jour le cache global
                self.global_cache_manager.set(question, retrieval_result)
            return {"messages": [AIMessage(content=retrieval_result)]}
        
        # Traiter le raisonnement (lorsque l'outil "thinking" est utilisé)
        try:
            # Extraire le contenu de raisonnement
            thinking = retrieval_result
            
            # Construire le prompt de synthèse
            prompt = ChatPromptTemplate.from_messages([
                ("system", LC_SYSTEM_PROMPT),
                ("human", DEEP_RESEARCH_THINKING_SUMMARY_PROMPT),
            ])
            
            # Construire la chaîne
            chain = prompt | self.llm | StrOutputParser()
            
            # Générer la réponse
            response = chain.invoke({
                "thinking": thinking,
                "question": question,
                "response_type": response_type
            })
            
            # Cache : session + global
            if self.cache_manager.validate_answer(question, response):
                self.cache_manager.set(question, response, thread_id=thread_id)
                self.global_cache_manager.set(question, response)
            
            return {"messages": [AIMessage(content=response)]}
            
        except Exception as e:
            error_msg = f"Erreur lors du traitement du raisonnement : {str(e)}"
            return {"messages": [AIMessage(content=error_msg)]}
    
    def ask(self, query: str, thread_id: str = "default", recursion_limit: Optional[int] = None, 
            show_thinking: bool = False, exploration_mode: bool = False):
        """
        Poser une question à l'agent (avec option d'affichage du raisonnement).
        
        Args:
            query: question utilisateur
            thread_id: ID de session
            recursion_limit: limite de récursion
            show_thinking: afficher le raisonnement
            exploration_mode: utiliser le mode exploration du graphe
                
        Returns:
            str: réponse générée (ou structure contenant le raisonnement)
        """
        # Configurer le mode "show_thinking"
        old_thinking = self.show_thinking
        self.show_thinking = show_thinking
        
        try:
            # Mode exploration du graphe
            if exploration_mode and self.use_deeper_tool:
                return self.explore_knowledge(query, thread_id)
            
            # Mode normal
            result = super().ask(query, thread_id, recursion_limit)
            return result
        finally:
            # Restaurer l'état
            self.show_thinking = old_thinking
    
    def ask_with_thinking(self, query: str, thread_id: str = "default", community_aware: bool = True):
        """
        Poser une question et renvoyer une réponse avec le raisonnement.
        
        Args:
            query: question utilisateur
            thread_id: ID de session
            community_aware: activer l'enrichissement community-aware
            
        Returns:
            dict: structure contenant raisonnement et réponse
        """
        # Si community-aware est activé et supporté
        if community_aware and self.community_enhancer:
            # Extraire des mots-clés
            keywords = self.research_tool.extract_keywords(query)
            
            # Enrichir via community search
            enhanced_context = self.community_enhancer.enhance_search(query, keywords)
            
            # Appeler l'outil de raisonnement
            result = self.research_tool.thinking(query)
            
            # Ajouter le contexte community au résultat
            if "community_info" in enhanced_context:
                result["community_context"] = enhanced_context["community_info"]
            
            return result
        else:
            # Appel direct
            result = self.research_tool.thinking(query)
            
            # S'assurer que le résultat contient des logs d'exécution
            if "execution_logs" not in result:
                result["execution_logs"] = []
                
            return result
    
    async def ask_stream(self, query: str, thread_id: str = "default", 
                         recursion_limit: Optional[int] = None, show_thinking: bool = False) -> AsyncGenerator[str, None]:
        """
        Poser une question et renvoyer une réponse en streaming.
        
        Args:
            query: question utilisateur
            thread_id: ID de session
            recursion_limit: limite de récursion
            show_thinking: afficher le raisonnement
            
        Yields:
            Fragments de réponse (stream)
        """
        # Réutiliser la logique de cache rapide du parent
        fast_result = self.check_fast_cache(query, thread_id)
        if fast_result:
            # Cache hit : renvoyer par phrases
            chunks = re.split(r'([.!?。！？]\s*)', fast_result)
            buffer = ""
            
            for i in range(0, len(chunks)):
                buffer += chunks[i]
                
                # Émettre dès qu'une phrase est complète ou que le buffer est suffisamment grand
                if (i % 2 == 1) or len(buffer) >= self.deep_stream_flush_threshold:
                    yield buffer
                    buffer = ""
                    await asyncio.sleep(0.01)
            
            # Émettre le reste
            if buffer:
                yield buffer
            return
        
        # Sans cache : choisir la stratégie de streaming selon show_thinking et le type d'outil
        if show_thinking:
            # Utiliser l'interface streaming du raisonnement
            if self.use_deeper_tool:
                async for chunk in self.research_tool.thinking_stream(query):
                    if isinstance(chunk, dict) and "answer" in chunk:
                        # Réponse finale
                        final_answer = chunk["answer"]
                        
                        # Si balises <think>, extraire la partie finale
                        if "<think>" in final_answer and "</think>" in final_answer:
                            clean_answer = re.sub(r'<think>.*?</think>\s*', '', final_answer, flags=re.DOTALL)
                            
                            # Cache la réponse nettoyée
                            if clean_answer and len(clean_answer) > 10:
                                self.cache_manager.set(f"deep:{query}", clean_answer, thread_id=thread_id)
                            
                            yield clean_answer
                        else:
                            # Sans balises
                            if final_answer and len(final_answer) > 10:
                                self.cache_manager.set(f"deep:{query}", final_answer, thread_id=thread_id)
                            
                            yield final_answer
                    else:
                        # Raisonnement : renvoyer tel quel
                        yield chunk
            else:
                # Outil standard
                async for chunk in self.research_tool.thinking_stream(query):
                    if isinstance(chunk, dict) and "answer" in chunk:
                        # Réponse finale : extraire la partie nettoyée si besoin
                        final_answer = chunk["answer"]
                        if "<think>" in final_answer and "</think>" in final_answer:
                            clean_answer = re.sub(r'<think>.*?</think>\s*', '', final_answer, flags=re.DOTALL)
                            # Cache la réponse nettoyée
                            if clean_answer and len(clean_answer) > 10:
                                self.cache_manager.set(f"deep:{query}", clean_answer, thread_id=thread_id)
                            yield clean_answer
                        else:
                            # Sans balises
                            if final_answer and len(final_answer) > 10:
                                self.cache_manager.set(f"deep:{query}", final_answer, thread_id=thread_id)
                            yield final_answer
                    else:
                        # Raisonnement : renvoyer tel quel
                        yield chunk
        else:
            # Recherche simple : renvoyer la sortie de recherche
            if self.use_deeper_tool:
                # Outil amélioré : streaming de recherche
                async for chunk in self.research_tool.search_stream(query):
                    yield chunk
            else:
                # Outil standard : streaming de recherche
                async for chunk in self.research_tool.search_stream(query):
                    yield chunk
            
    def explore_knowledge(self, query: str, thread_id: str = "default"):
        """
        Explorer un sujet via le mode d'exploration du graphe de connaissances.
        
        Args:
            query: requête ou sujet à explorer
            thread_id: ID de session
            
        Returns:
            dict: résultat d'exploration
        """
        # Nécessite l'outil amélioré + tool d'exploration
        if not self.use_deeper_tool or not hasattr(self, 'exploration_tool'):
            return {"error": "L'exploration du graphe nécessite l'outil de recherche amélioré."}
        
        # Extraire des mots-clés comme entités de départ
        keywords = self.research_tool.extract_keywords(query)
        
        # Construire les paramètres
        entities = keywords.get("high_level", []) + keywords.get("low_level", [])
        entities = entities[:3]  # au plus 3 entités
        
        # Préparer la requête d'exploration
        explore_query = {
            "query": query,
            "entities": entities
        }
        
        # Exécuter l'exploration
        result = self.exploration_tool._run(explore_query)
        
        # Enrichir/mettre en forme le résultat
        if isinstance(result, dict) and "exploration_path" in result:
            # Mémoriser l'ID de session d'exploration
            if "session_id" in result:
                self.session_context[thread_id] = {
                    "exploration_session_id": result["session_id"]
                }
                
            # Générer une synthèse via LLM
            path_desc = []
            for step in result.get("exploration_path", []):
                step_num = step.get("step", 0)
                node_id = step.get("node_id", "")
                reasoning = step.get("reasoning", "")
                if step_num > 0:  # ignorer l'entité de départ
                    path_desc.append(f"Étape {step_num} : depuis '{node_id}' → {reasoning}")
            
            path_summary = "\n".join(path_desc)
            
            # Extraire du contenu clé
            key_content = []
            for item in result.get("content", [])[:5]:
                if "text" in item:
                    key_content.append(item["text"])
            
            content_summary = "\n\n".join(key_content)
            
            # Construire le prompt de synthèse
            summary_prompt = EXPLORATION_SUMMARY_PROMPT.format(
                query=query,
                path_summary=path_summary,
                content_summary=content_summary,
            )
            
            # Générer la synthèse
            try:
                response = self.llm.invoke(summary_prompt)
                exploration_summary = response.content if hasattr(response, 'content') else str(response)
            except Exception as e:
                exploration_summary = f"Erreur lors de la génération de la synthèse d'exploration : {str(e)}"
            
            # Résultat enrichi
            enhanced_result = {
                "exploration_path": result.get("exploration_path", []),
                "summary": exploration_summary,
                "key_entities": entities,
                "discovered_entities": [step.get("node_id") for step in result.get("exploration_path", []) if step.get("step", 0) > 0],
                "content_samples": key_content[:3],
                "path_visualization": path_desc,
            }
            
            return enhanced_result
        else:
            # Retourner le résultat brut
            return result
    
    def analyze_reasoning_chain(self, query_id: str = None, thread_id: str = "default"):
        """
        Analyser la chaîne de raisonnement et les preuves.
        
        Args:
            query_id: ID de requête (si None, utiliser le dernier de la session)
            thread_id: ID de session
            
        Returns:
            dict: résultat d'analyse de la chaîne de raisonnement
        """
        # Nécessite l'outil amélioré
        if not self.use_deeper_tool or not hasattr(self, 'reasoning_analysis_tool'):
            return {"error": "L'analyse de chaîne de raisonnement nécessite l'outil de recherche amélioré."}
        
        # Si query_id n'est pas fourni, tenter de le récupérer depuis le contexte
        if not query_id:
            if thread_id in self.session_context and "latest_query_id" in self.session_context[thread_id]:
                query_id = self.session_context[thread_id]["latest_query_id"]
            elif hasattr(self.research_tool, 'current_query_context') and self.research_tool.current_query_context.get("query_id"):
                query_id = self.research_tool.current_query_context.get("query_id")
            else:
                return {"error": "Aucun query_id valide trouvé. Exécutez d'abord une requête de recherche approfondie."}
        
        # Exécuter l'analyse
        return self.reasoning_analysis_tool._run(query_id)
    
    def detect_contradictions(self, query: str, thread_id: str = "default"):
        """
        Détecter et analyser des contradictions dans les informations.
        
        Args:
            query: question utilisateur
            thread_id: ID de session
            
        Returns:
            dict: résultat d'analyse de contradictions
        """
        # Nécessite l'outil amélioré
        if not self.use_deeper_tool:
            return {"error": "La détection de contradictions nécessite l'outil de recherche amélioré."}
            
        # Exécuter la recherche avec raisonnement
        result = self.ask_with_thinking(query, thread_id)
        
        # Extraire les contradictions
        contradictions = result.get("contradictions", [])
        
        # Si rien n'est remonté mais que l'outil supporte une détection dédiée, tenter
        if not contradictions and hasattr(self.research_tool, '_detect_and_resolve_contradictions'):
            query_id = None
            if hasattr(self.research_tool, 'current_query_context'):
                query_id = self.research_tool.current_query_context.get("query_id")
                
            if query_id:
                contradiction_result = self.research_tool._detect_and_resolve_contradictions(query_id)
                contradictions = contradiction_result.get("contradictions", [])
        
        # Structurer le résultat
        if contradictions:
            result = {
                "has_contradictions": True,
                "count": len(contradictions),
                "contradictions": contradictions,
                "analysis": "Des contradictions ont été détectées dans les sources ; interprétez la conclusion avec prudence."
            }
            
            # Utiliser le LLM pour analyser l'impact
            if len(contradictions) > 0:
                # Préparer le texte de contradictions
                contradiction_texts = []
                for i, contradiction in enumerate(contradictions):
                    if contradiction.get("type") == "numerical":
                        contradiction_texts.append(
                            f"{i+1}. Contradiction numérique : dans '{contradiction.get('context', '')}', "
                            f"valeurs {contradiction.get('value1')} vs {contradiction.get('value2')}"
                        )
                    else:
                        contradiction_texts.append(f"{i+1}. Contradiction sémantique : {contradiction.get('analysis', '')}")
                
                contradictions_text = "\n".join(contradiction_texts)
                
                impact_prompt = CONTRADICTION_IMPACT_PROMPT.format(
                    query=query,
                    contradictions_text=contradictions_text,
                )
                
                try:
                    response = self.llm.invoke(impact_prompt)
                    impact_analysis = response.content if hasattr(response, 'content') else str(response)
                    result["impact_analysis"] = impact_analysis
                except Exception as e:
                    result["impact_analysis"] = f"Erreur lors de l'analyse d'impact : {str(e)}"
            
            return result
        else:
            return {
                "has_contradictions": False,
                "count": 0,
                "contradictions": [],
                "analysis": "Aucune contradiction évidente détectée dans les sources."
            }
        
    def is_deeper_tool(self, use_deeper=True):
        """
        Activer/désactiver l'outil de recherche amélioré.
        
        Args:
            use_deeper: activer l'outil amélioré
            
        Returns:
            str: message d'état
        """
        # Basculer l'outil
        self.use_deeper_tool = use_deeper
        
        if use_deeper:
            # Basculer vers la version améliorée
            try:
                self.research_tool = DeeperResearchTool()
                
                # Charger des outils supplémentaires
                self.exploration_tool = self.research_tool.get_exploration_tool()
                self.reasoning_analysis_tool = self.research_tool.get_reasoning_analysis_tool()
                self.stream_tool = self.research_tool.get_stream_tool()
                
                # Reconfigurer les tools
                self._tools = self._setup_tools()
                return "Outil amélioré activé (exploration du graphe + analyse de chaîne de raisonnement)."
            except Exception as e:
                self.use_deeper_tool = False
                self.stream_tool = self.research_tool.get_thinking_stream_tool() if hasattr(self.research_tool, 'get_thinking_stream_tool') else None
                return f"Échec d'activation de l'outil amélioré : {e}"
        else:
            # Revenir à la version standard
            self.research_tool = DeepResearchTool()
            self.stream_tool = self.research_tool.get_thinking_stream_tool() if hasattr(self.research_tool, 'get_thinking_stream_tool') else None
            # Nettoyer les tools améliorés
            self.exploration_tool = None
            self.reasoning_analysis_tool = None
            # Reconfigurer les tools
            self._tools = self._setup_tools()
            return "Outil standard activé (certaines fonctionnalités avancées sont indisponibles)."
            
    def close(self):
        """Fermer les ressources."""
        # Appeler le parent
        super().close()
        
        # Fermer le tool de recherche si disponible
        if hasattr(self, 'research_tool') and hasattr(self.research_tool, 'close'):
            self.research_tool.close()
