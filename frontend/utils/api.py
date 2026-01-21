import time
import uuid
import requests
import queue
import json
import threading
import time
import streamlit as st
from typing import Dict, Callable
from frontend_config.settings import API_URL
from utils.performance import monitor_performance
from graphrag_agent.config.settings import community_algorithm

@monitor_performance(endpoint="send_message")
def send_message(message: str) -> Dict:
    """Envoyer un message au backend FastAPI (avec monitoring de performance)."""
    start_time = time.time()
    try:
        # Construire les paramètres de requête
        params = {
            "message": message,
            "session_id": st.session_state.session_id,
            "debug": st.session_state.debug_mode,
            "agent_type": st.session_state.agent_type
        }
        
        # deep_research_agent : paramètres spécifiques
        if st.session_state.agent_type == "deep_research_agent":
            params["use_deeper_tool"] = st.session_state.get("use_deeper_tool", True)
            params["show_thinking"] = st.session_state.get("show_thinking", False)
        
        # fusion_agent : paramètres spécifiques
        if st.session_state.agent_type == "fusion_agent":
            params["use_chain_exploration"] = st.session_state.get("use_chain_exploration", True)
        
        response = requests.post(
            f"{API_URL}/chat",
            json=params,
            # timeout=120  # augmenter le timeout si nécessaire
        )

        # 如果后端返回 4xx/5xx，尽量把 detail 展示出来（避免前端空白）
        if response.status_code != 200:
            try:
                payload = response.json()
                detail = payload.get("detail") or payload
            except Exception:
                detail = response.text
            st.error(f"后端请求失败 (HTTP {response.status_code}): {detail}")
            return {"answer": f"后端请求失败 (HTTP {response.status_code}): {detail}"}
        
        # Performance
        duration = time.time() - start_time
        print(f"Temps d'appel API (frontend): {duration:.4f}s")
        
        # Stocker les métriques en session
        if 'performance_metrics' not in st.session_state:
            st.session_state.performance_metrics = []
            
        st.session_state.performance_metrics.append({
            "operation": "send_message",
            "duration": duration,
            "timestamp": time.time(),
            "message_length": len(message)
        })
        
        return response.json()
    except requests.exceptions.RequestException as e:
        # Performance (erreur)
        duration = time.time() - start_time
        print(f"Erreur d'appel API (frontend): {str(e)} ({duration:.4f}s)")
        
        st.error(f"Erreur de connexion au serveur : {str(e)}")
        # 返回一个统一结构，避免上层拿不到 answer
        return {"answer": f"连接后端失败: {str(e)}"}

def send_message_stream(message: str, on_token: Callable[[str, bool], None]) -> str:
    """
    Envoyer un message au backend FastAPI et récupérer une réponse en streaming.
    
    Args:
        message: message à envoyer
        on_token: callback de traitement des tokens
        
    Returns:
        str: contenu de raisonnement collecté (si présent)
    """
    # En mode debug, fallback vers l'API non-streaming
    if st.session_state.debug_mode:
        print("Mode debug activé : utilisation de l'API non-streaming")
        response = send_message(message)
        if response and "answer" in response:
            on_token(response["answer"])
            # Retourner le raisonnement si présent
            return response.get("raw_thinking", "")
        return ""
        
    try:
        # Construire les paramètres
        params = {
            "message": message,
            "session_id": st.session_state.session_id,
            "debug": st.session_state.debug_mode,
            "agent_type": st.session_state.agent_type
        }
        
        # deep_research_agent : paramètres spécifiques
        if st.session_state.agent_type == "deep_research_agent":
            params["use_deeper_tool"] = st.session_state.get("use_deeper_tool", True)
            params["show_thinking"] = st.session_state.get("show_thinking", False)
        
        # fusion_agent : paramètres spécifiques
        if st.session_state.agent_type == "fusion_agent":
            params["use_chain_exploration"] = st.session_state.get("use_chain_exploration", True)
        
        # Connexion SSE
        import sseclient
        import requests
        import json
        
        # Requête streaming
        response = requests.post(
            f"{API_URL}/chat/stream",
            json=params,
            stream=True,
            headers={"Accept": "text/event-stream"}
        )

        # 非 200：直接返回错误（不要进入 SSE 解析，避免前端 fallback 后出现空白）
        if response.status_code != 200:
            try:
                payload = response.json()
                detail = payload.get("detail") or payload
            except Exception:
                detail = response.text
            on_token(f"\n\nErreur: HTTP {response.status_code} - {detail}")
            return ""
        
        # Client SSE
        client = sseclient.SSEClient(response)
        
        # Traiter les événements
        thinking_content = ""
        
        for event in client.events():
            try:
                # Parser le JSON avec gestion d'erreurs
                try:
                    data = json.loads(event.data)
                except json.JSONDecodeError as e:
                    print(f"Erreur de parsing JSON: {str(e)}, données: {event.data[:100]}")
                    continue
                
                # Traiter selon le type d'événement
                if data.get("status") == "token":
                    # Token de sortie
                    on_token(data.get("content", ""))
                elif data.get("status") == "thinking":
                    # Bloc de raisonnement
                    chunk = data.get("content", "")
                    thinking_content += chunk
                    on_token(chunk, is_thinking=True)
                elif data.get("status") == "execution_log" and st.session_state.debug_mode:
                    # Logs d'exécution (mode debug)
                    if "execution_log" not in st.session_state:
                        st.session_state.execution_log = []
                    st.session_state.execution_log.append(data.get("content", {}))
                elif data.get("status") == "done":
                    # Terminé
                    break
                elif data.get("status") == "error":
                    # Erreur
                    on_token(f"\n\nErreur: {data.get('message', 'Erreur inconnue')}")
                    break
                else:
                    # Autres statuts
                    pass
            except Exception as e:
                # Erreur inattendue
                print(f"Erreur lors du traitement SSE: {str(e)}")
                continue
        
        # Retourner le raisonnement collecté
        return thinking_content
    except Exception as e:
        # Erreur de connexion / streaming
        on_token(f"\n\nErreur de connexion: {str(e)}")
        print(f"Erreur de connexion API streaming: {str(e)}")
        return ""

@monitor_performance(endpoint="send_feedback")
def send_feedback(message_id: str, query: str, is_positive: bool, thread_id: str, agent_type: str = "graph_agent"):
    """Envoyer un feedback utilisateur au backend."""
    start_time = time.time()
    try:
        # S'assurer que agent_type est défini
        if not agent_type:
            agent_type = "graph_agent"
            
        response = requests.post(
            f"{API_URL}/feedback",
            json={
                "message_id": message_id,
                "query": query,
                "is_positive": is_positive,
                "thread_id": thread_id,
                "agent_type": agent_type  # s'assurer que ce champ est présent
            },
            timeout=10
        )
        
        # Performance
        duration = time.time() - start_time
        print(f"Temps d'appel API feedback (frontend): {duration:.4f}s")
        
        # Stocker les métriques en session
        if 'performance_metrics' not in st.session_state:
            st.session_state.performance_metrics = []
            
        st.session_state.performance_metrics.append({
            "operation": "send_feedback",
            "duration": duration,
            "timestamp": time.time(),
            "is_positive": is_positive
        })
        
        # Retourner la réponse
        try:
            return response.json()
        except:
            return {"status": "error", "action": "Échec de parsing de la réponse"}
    except requests.exceptions.RequestException as e:
        # Performance (erreur)
        duration = time.time() - start_time
        print(f"Erreur d'appel API feedback (frontend): {str(e)} ({duration:.4f}s)")
        
        st.error(f"Erreur lors de l'envoi du feedback : {str(e)}")
        return {"status": "error", "action": str(e)}

@monitor_performance(endpoint="get_knowledge_graph")
def get_knowledge_graph(limit: int = 100, query: str = None) -> Dict:
    """Récupérer les données du graphe de connaissances."""
    # Clé de cache
    cache_key = f"kg:limit={limit}:query={query}"
    
    # Cache
    if cache_key in st.session_state.cache.get('knowledge_graphs', {}):
        return st.session_state.cache['knowledge_graphs'][cache_key]
    
    try:
        params = {"limit": limit}
        if query:
            params["query"] = query
            
        response = requests.get(
            f"{API_URL}/knowledge_graph",
            params=params,
            timeout=30
        )
        result = response.json()
        
        # Mettre en cache
        if 'knowledge_graphs' not in st.session_state.cache:
            st.session_state.cache['knowledge_graphs'] = {}
        st.session_state.cache['knowledge_graphs'][cache_key] = result
        
        return result
    except requests.exceptions.RequestException as e:
        st.error(f"Erreur lors de la récupération du graphe : {str(e)}")
        return {"nodes": [], "links": []}

def get_knowledge_graph_from_message(message: str, query: str = None):
    """Extraire des données de graphe à partir d'une réponse (texte) de l'IA."""
    # Clé de cache (hash du message + query)
    import hashlib
    message_hash = hashlib.md5(message.encode()).hexdigest()
    cache_key = f"kg_msg:{message_hash}:query={query}"
    
    # Cache
    if cache_key in st.session_state.cache.get('knowledge_graphs', {}):
        return st.session_state.cache['knowledge_graphs'][cache_key]
    
    try:
        params = {"message": message}
        if query:
            params["query"] = query
            
        response = requests.get(
            f"{API_URL}/knowledge_graph_from_message",
            params=params,
            timeout=30
        )
        result = response.json()
        
        # Mettre en cache
        if 'knowledge_graphs' not in st.session_state.cache:
            st.session_state.cache['knowledge_graphs'] = {}
        st.session_state.cache['knowledge_graphs'][cache_key] = result
        
        return result
    except requests.exceptions.RequestException as e:
        st.error(f"Erreur lors de l'extraction du graphe depuis la réponse : {str(e)}")
        return {"nodes": [], "links": []}

@monitor_performance(endpoint="get_source_content")
def get_source_content(source_id: str) -> Dict:
    """Récupérer le contenu source."""
    # Cache
    cache_key = f"content:{source_id}"
    if cache_key in st.session_state.cache.get('api_responses', {}):
        return st.session_state.cache['api_responses'][cache_key]
    
    try:
        response = requests.post(
            f"{API_URL}/source",
            json={"source_id": source_id},
            timeout=30
        )
        result = response.json()
        
        # Mettre en cache
        if 'api_responses' not in st.session_state.cache:
            st.session_state.cache['api_responses'] = {}
        st.session_state.cache['api_responses'][cache_key] = result
        
        return result
    except requests.exceptions.RequestException as e:
        st.error(f"Erreur lors de la récupération du contenu source : {str(e)}")
        return None

def get_source_file_info(source_id: str) -> dict:
    """Récupérer les informations de fichier pour un source_id."""
    # Cache
    if source_id in st.session_state.cache.get('source_info', {}):
        return st.session_state.cache['source_info'][source_id]
    
    try:
        response = requests.post(
            f"{API_URL}/source_info",
            json={"source_id": source_id},
            timeout=10
        )
        result = response.json()
        
        # Mettre en cache
        if 'source_info' not in st.session_state.cache:
            st.session_state.cache['source_info'] = {}
        st.session_state.cache['source_info'][source_id] = result
        
        return result
    except requests.exceptions.RequestException as e:
        st.error(f"Erreur lors de la récupération des infos de source : {str(e)}")
        default_info = {"file_name": f"Source {source_id}"}
        
        # Mettre en cache le fallback
        if 'source_info' not in st.session_state.cache:
            st.session_state.cache['source_info'] = {}
        st.session_state.cache['source_info'][source_id] = default_info
        
        return default_info

def get_source_file_info_batch(source_ids: list) -> dict:
    """Récupérer les informations de fichier pour plusieurs source_ids.
    
    Args:
        source_ids: liste de source_ids
        
    Returns:
        Dict: mapping source_id -> infos fichier
    """
    try:
        response = requests.post(
            f"{API_URL}/source_info_batch",
            json={"source_ids": source_ids},
            timeout=10
        )
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Erreur lors de la récupération batch des infos de sources : {str(e)}")
        return {sid: {"file_name": f"Source {sid}"} for sid in source_ids}

@monitor_performance(endpoint="kg_reasoning")
def get_kg_reasoning(reasoning_type, entity_a, entity_b=None, max_depth=3, algorithm=community_algorithm):
    """Appel API : raisonnement sur le graphe de connaissances."""
    try:
        params = {
            "reasoning_type": reasoning_type,
            "entity_a": entity_a.strip() if entity_a else "",
            "max_depth": min(max(1, max_depth), 5),  # borné à [1,5]
            "algorithm": algorithm
        }
        
        if entity_b:
            params["entity_b"] = entity_b.strip()
        
        # print(f"Requête de raisonnement graphe: {params}")
        
        # Envoyer en JSON
        response = requests.post(
            f"{API_URL}/kg_reasoning",
            json=params,
            timeout=60  # la détection de communautés peut être plus longue
        )
        
        if response.status_code != 200:
            st.error(f"Échec de requête API : HTTP {response.status_code}")
            try:
                error_details = response.json()
                return {"error": f"Erreur API: {error_details.get('detail', 'Erreur inconnue')}", "nodes": [], "links": []}
            except:
                return {"error": f"Erreur API: HTTP {response.status_code}", "nodes": [], "links": []}
        
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Échec de la requête de raisonnement graphe : {str(e)}")
        return {"error": str(e), "nodes": [], "links": []}

def get_entity_types():
    """Récupérer la liste des types d'entités."""
    try:
        response = requests.get(
            f"{API_URL}/entity_types",
            timeout=10
        )
        result = response.json()
        return result.get("entity_types", [])
    except requests.exceptions.RequestException as e:
        st.error(f"Erreur lors de la récupération des types d'entités : {str(e)}")
        return []

def get_relation_types():
    """Récupérer la liste des types de relations."""
    try:
        response = requests.get(
            f"{API_URL}/relation_types",
            timeout=10
        )
        result = response.json()
        return result.get("relation_types", [])
    except requests.exceptions.RequestException as e:
        st.error(f"Erreur lors de la récupération des types de relations : {str(e)}")
        return []

def get_entities(filters=None):
    """Récupérer la liste des entités (avec filtres optionnels)."""
    try:
        if not filters:
            filters = {}
            
        response = requests.post(
            f"{API_URL}/entities/search",
            json=filters,
            timeout=20
        )
        result = response.json()
        return result.get("entities", [])
    except requests.exceptions.RequestException as e:
        st.error(f"Erreur lors de la récupération des entités : {str(e)}")
        return []

def get_relations(filters=None):
    """Récupérer la liste des relations (avec filtres optionnels)."""
    try:
        if not filters:
            filters = {}
            
        response = requests.post(
            f"{API_URL}/relations/search",
            json=filters,
            timeout=20
        )
        result = response.json()
        return result.get("relations", [])
    except requests.exceptions.RequestException as e:
        st.error(f"Erreur lors de la récupération des relations : {str(e)}")
        return []

def create_entity(entity_data):
    """Créer une nouvelle entité."""
    try:
        response = requests.post(
            f"{API_URL}/entity/create",
            json=entity_data,
            timeout=15
        )
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Échec de création de l'entité : {str(e)}")
        return {"success": False, "message": str(e)}

def update_entity(entity_data):
    """Mettre à jour une entité."""
    try:
        response = requests.post(
            f"{API_URL}/entity/update",
            json=entity_data,
            timeout=15
        )
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Échec de mise à jour de l'entité : {str(e)}")
        return {"success": False, "message": str(e)}

def delete_entity(entity_id):
    """Supprimer une entité."""
    try:
        response = requests.post(
            f"{API_URL}/entity/delete",
            json={"id": entity_id},
            timeout=15
        )
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Échec de suppression de l'entité : {str(e)}")
        return {"success": False, "message": str(e)}

def create_relation(relation_data):
    """Créer une nouvelle relation."""
    try:
        response = requests.post(
            f"{API_URL}/relation/create",
            json=relation_data,
            timeout=15
        )
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Échec de création de la relation : {str(e)}")
        return {"success": False, "message": str(e)}

def update_relation(relation_data):
    """Mettre à jour une relation."""
    try:
        response = requests.post(
            f"{API_URL}/relation/update",
            json=relation_data,
            timeout=15
        )
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Échec de mise à jour de la relation : {str(e)}")
        return {"success": False, "message": str(e)}

def delete_relation(relation_data):
    """Supprimer une relation."""
    try:
        response = requests.post(
            f"{API_URL}/relation/delete",
            json=relation_data,
            timeout=15
        )
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Échec de suppression de la relation : {str(e)}")
        return {"success": False, "message": str(e)}

def clear_chat():
    """Effacer l'historique de conversation."""
    try:
        # Réinitialiser l'état frontend
        st.session_state.processing_lock = False
        st.session_state.messages = []
        st.session_state.execution_log = None
        st.session_state.kg_data = None
        st.session_state.source_content = None
        
        # Important : réinitialiser aussi current_kg_message
        if 'current_kg_message' in st.session_state:
            del st.session_state.current_kg_message
        
        # Réinitialiser l'état backend
        response = requests.post(
            f"{API_URL}/clear",
            json={"session_id": st.session_state.session_id}
        )
        
        if response.status_code != 200:
            st.error("Échec de la réinitialisation de l'historique côté backend")
            return
            
        # Nouveau session_id
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()
        
    except Exception as e:
        st.session_state.processing_lock = False
        st.error(f"Erreur lors de la réinitialisation de la conversation : {str(e)}")

def clear_cache(cache_type=None):
    """Effacer un type de cache spécifique ou tous les caches."""
    if cache_type and cache_type in st.session_state.cache:
        st.session_state.cache[cache_type] = {}
    elif not cache_type:
        st.session_state.cache = {
            'source_info': {},
            'knowledge_graphs': {},
            'vector_search_results': {},
            'api_responses': {},
        }



class ApiBatchProcessor:
    """Batcher des requêtes API afin de regrouper des requêtes similaires dans une courte fenêtre."""
    
    def __init__(self, batch_window=0.5, max_batch_size=10):
        """
        Initialiser le batcher.
        
        Args:
            batch_window: fenêtre de batch (secondes)
            max_batch_size: taille max du batch
        """
        self.batch_window = batch_window
        self.max_batch_size = max_batch_size
        self.queues = {}  # files d'attente par type
        self.locks = {}   # verrous par type
        self.threads = {} # threads de traitement
        self.running = True
    
    def add_request(self, request_type, request_data, callback):
        """
        Ajouter une requête dans la file d'attente.
        
        Args:
            request_type: type de requête (ex. 'source_info', 'kg_data')
            request_data: données de requête
            callback: callback pour renvoyer le résultat
        """
        # Initialiser si première utilisation
        if request_type not in self.queues:
            self.queues[request_type] = queue.Queue()
            self.locks[request_type] = threading.Lock()
            # Démarrer le thread de traitement
            self.threads[request_type] = threading.Thread(
                target=self._process_queue,
                args=(request_type,),
                daemon=True
            )
            self.threads[request_type].start()
        
        # Ajouter à la file
        self.queues[request_type].put((request_data, callback))
    
    def _process_queue(self, request_type):
        """
        Traiter la file pour un type de requête donné.
        
        Args:
            request_type: type de requête
        """
        while self.running:
            batch = []
            callbacks = []
            
            # Collecter des requêtes dans la fenêtre de batch
            try:
                # Premier élément (bloquant)
                first_request, first_callback = self.queues[request_type].get(block=True)
                batch.append(first_request)
                callbacks.append(first_callback)
                
                # Fin de fenêtre
                end_time = time.time() + self.batch_window
                
                # Collecter jusqu'à la fin de fenêtre ou max_batch_size
                while time.time() < end_time and len(batch) < self.max_batch_size:
                    try:
                        request, callback = self.queues[request_type].get(block=False)
                        batch.append(request)
                        callbacks.append(callback)
                    except queue.Empty:
                        break
                
                # Exécuter
                if len(batch) > 1:
                    # Batch
                    self._execute_batch(request_type, batch, callbacks)
                else:
                    # Single
                    self._execute_single(request_type, batch[0], callbacks[0])
                    
            except Exception as e:
                print(f"Erreur batch ({request_type}): {e}")
                time.sleep(0.1)  # éviter une boucle CPU
    
    def _execute_batch(self, request_type, batch, callbacks):
        """Exécuter une requête batch."""
        try:
            if request_type == 'source_info':
                # Infos source (batch)
                source_ids = batch
                results = self._batch_get_source_info(source_ids)
                
                # Callbacks
                for i, callback in enumerate(callbacks):
                    source_id = source_ids[i]
                    if source_id in results:
                        callback(results[source_id])
                    else:
                        # Fallback
                        callback({"file_name": f"Source {source_id}"})
                        
            elif request_type == 'content':
                # Contenu (batch)
                chunk_ids = batch
                results = self._batch_get_content(chunk_ids)
                
                # Callbacks
                for i, callback in enumerate(callbacks):
                    chunk_id = chunk_ids[i]
                    if chunk_id in results:
                        callback(results[chunk_id])
                    else:
                        callback(None)
                        
            # Ajouter d'autres types si besoin...
            
        except Exception as e:
            print(f"Erreur exécution batch ({request_type}): {e}")
            # Fallback : exécuter en single
            for i, request in enumerate(batch):
                try:
                    self._execute_single(request_type, request, callbacks[i])
                except Exception as single_err:
                    print(f"Erreur exécution single ({request_type}): {single_err}")
    
    def _execute_single(self, request_type, request, callback):
        """Exécuter une requête single."""
        try:
            if request_type == 'source_info':
                result = get_source_file_info(request)
                callback(result)
            elif request_type == 'content':
                result = get_source_content(request)
                callback(result)
            # Ajouter d'autres types si besoin...
        except Exception as e:
            print(f"Erreur exécution single ({request_type}): {e}")
            callback(None)
    
    def _batch_get_source_info(self, source_ids):
        """Récupérer les infos source en batch."""
        try:
            response = requests.post(
                f"{API_URL}/source_info_batch",
                json={"source_ids": source_ids},
                timeout=10
            )
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Erreur batch source_info: {e}")
            return {}
    
    def _batch_get_content(self, chunk_ids):
        """Récupérer le contenu en batch."""
        try:
            response = requests.post(
                f"{API_URL}/content_batch",
                json={"chunk_ids": chunk_ids},
                timeout=30
            )
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Erreur batch content: {e}")
            return {}
    
    def shutdown(self):
        """Arrêter le batcher."""
        self.running = False
        # Attendre les threads
        for thread in self.threads.values():
            if thread.is_alive():
                thread.join(timeout=1.0)

# Initialiser le batcher
def get_batch_processor():
    if 'api_batch_processor' not in st.session_state:
        st.session_state.api_batch_processor = ApiBatchProcessor()
    return st.session_state.api_batch_processor

# Exemples d'utilisation
def get_source_info_async(source_id, callback):
    """Récupérer les infos source en async via le batcher."""
    processor = get_batch_processor()
    processor.add_request('source_info', source_id, callback)

def get_content_async(chunk_id, callback):
    """Récupérer le contenu en async via le batcher."""
    processor = get_batch_processor()
    processor.add_request('content', chunk_id, callback)

# Arrêter le batcher à la fermeture de l'application
def shutdown_batch_processor():
    if 'api_batch_processor' in st.session_state:
        st.session_state.api_batch_processor.shutdown()