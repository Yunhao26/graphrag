import streamlit as st
import uuid
import re
import json
import traceback
from utils.api import send_message, send_feedback, get_source_content, get_knowledge_graph_from_message, get_source_file_info_batch, clear_chat, send_message_stream
from utils.helpers import extract_source_ids

def reset_processing_lock():
    """Réinitialiser l'état de verrouillage de traitement."""
    st.session_state.processing_lock = False

def display_chat_interface():
    """Afficher l'interface principale de chat."""
    st.title("Interface de conversation GraphRAG")
    
    # S'assurer que le verrou existe
    if "processing_lock" not in st.session_state:
        st.session_state.processing_lock = False
    
    # Barre de réglages
    with st.container():
        col1, col2, col3 = st.columns([3, 1, 1])
        
        with col1:
            # Réinitialiser le verrou lors d'un changement d'agent
            previous_agent = st.session_state.agent_type
            agent_type = st.selectbox(
                "Type d'agent",
                options=["graph_agent", "hybrid_agent", "naive_rag_agent", "deep_research_agent", "fusion_agent"],
                key="header_agent_type",
                help="Choisissez un agent pour tester différentes stratégies de recherche",
                index=0 if st.session_state.agent_type == "graph_agent" 
                        else (1 if st.session_state.agent_type == "hybrid_agent" 
                             else (2 if st.session_state.agent_type == "naive_rag_agent"
                                  else (3 if st.session_state.agent_type == "deep_research_agent"
                                       else 4))),
                on_change=reset_processing_lock
            )
            
            # Si l'agent change : réinitialiser le verrou
            if previous_agent != agent_type:
                st.session_state.processing_lock = False
                
            st.session_state.agent_type = agent_type
            
            # Options (uniquement pour deep_research_agent)
            if agent_type == "deep_research_agent":
                show_thinking = st.checkbox(
                          "Afficher le raisonnement", 
                          value=st.session_state.get("show_thinking", False),
                          key="header_show_thinking",
                          help="Afficher le processus de raisonnement de l'IA",
                          on_change=reset_processing_lock)
                st.session_state.show_thinking = show_thinking

                use_deeper = st.checkbox(
                                        "Utiliser l'outil de recherche avancé", 
                                        value=st.session_state.get("use_deeper_tool", True),
                                        key="header_use_deeper",
                                        help="Activer l'enrichissement par communautés et graphe",
                                        on_change=reset_processing_lock)
                st.session_state.use_deeper_tool = use_deeper
    
        with col2:
            # Streaming (uniquement si debug désactivé)
            if not st.session_state.debug_mode:
                use_stream = st.checkbox(
                                        "Réponse en streaming", 
                                        value=st.session_state.get("use_stream", True),
                                        key="header_use_stream",
                                        help="Afficher la génération en temps réel",
                                        on_change=reset_processing_lock)
                st.session_state.use_stream = use_stream
            else:
                # Désactiver le streaming en mode debug
                st.session_state.use_stream = False
                st.info("Le streaming est désactivé en mode debug.")
            
        with col3:
            # Effacer le chat
            st.button("🗑️ Effacer la conversation", key="header_clear_chat", on_click=clear_chat_with_lock_reset)
    
    # Séparateur
    st.markdown("---")
    
    # Si une requête est en cours
    if st.session_state.processing_lock:
        st.warning("Veuillez attendre la fin de l'opération en cours...")
        # Bouton de réinitialisation forcée
        if st.button("Forcer la réinitialisation", key="force_reset_lock"):
            st.session_state.processing_lock = False
            st.rerun()
    
    # Zone de chat
    chat_container = st.container()
    with chat_container:
        # Afficher l'historique
        for i, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"]):
                # Contenu à afficher
                content = msg["content"]
                
                # Gestion du raisonnement pour deep_research_agent
                if msg["role"] == "assistant":
                    # Faut-il afficher le raisonnement ?
                    show_thinking = (st.session_state.agent_type == "deep_research_agent" and 
                                    st.session_state.get("show_thinking", False))
                    
                    # Priorité à raw_thinking
                    if "raw_thinking" in msg and show_thinking:
                        # Extraire le raisonnement
                        thinking_process = msg["raw_thinking"]
                        answer_content = msg.get("processed_content", content)
                        
                        # Formater le raisonnement (blockquote)
                        thinking_lines = thinking_process.split('\n')
                        quoted_thinking = '\n'.join([f"> {line}" for line in thinking_lines])
                        
                        # Afficher le raisonnement
                        st.markdown(quoted_thinking)
                        
                        # Espacement
                        st.markdown("\n\n")
                        
                        # Afficher la réponse
                        st.markdown(answer_content)
                    # Gérer les balises <think>
                    elif "<think>" in content and "</think>" in content:
                        # Extraire le contenu <think>
                        thinking_match = re.search(r'<think>(.*?)</think>', content, re.DOTALL)
                        
                        if thinking_match:
                            thinking_process = thinking_match.group(1)
                            # Retirer le raisonnement, garder la réponse
                            answer_content = content.replace(f"<think>{thinking_process}</think>", "").strip()
                            
                            if show_thinking:
                                # Afficher le raisonnement si show_thinking=True
                                thinking_lines = thinking_process.split('\n')
                                quoted_thinking = '\n'.join([f"> {line}" for line in thinking_lines])
                                
                                # Afficher le raisonnement
                                st.markdown(quoted_thinking)
                                
                                # Espacement
                                st.markdown("\n\n")
                                
                                # Afficher la réponse
                                st.markdown(answer_content)
                            else:
                                # Afficher uniquement la réponse
                                st.markdown(answer_content)
                        else:
                            # Si extraction échoue : afficher le contenu sans balises
                            cleaned_content = re.sub(r'<think>|</think>', '', content)
                            st.markdown(cleaned_content)
                    else:
                        # Réponse standard
                        st.markdown(content)
                else:
                    # Message utilisateur : afficher directement
                    st.markdown(content)
                
                # Feedback + sources (pour les réponses assistant)
                if msg["role"] == "assistant":
                    # Générer un message_id si absent
                    if "message_id" not in msg:
                        msg["message_id"] = str(uuid.uuid4())
                        
                    # Retrouver la question utilisateur associée
                    user_query = ""
                    if i > 0 and st.session_state.messages[i-1]["role"] == "user":
                        user_query = st.session_state.messages[i-1]["content"]
                        
                    # Vérifier si un feedback a déjà été donné
                    feedback_key = f"{msg['message_id']}"
                    feedback_type_key = f"feedback_type_{feedback_key}"
                    
                    # Conteneur pour afficher le résultat du feedback
                    feedback_container = st.empty()
                    
                    if feedback_key not in st.session_state.feedback_given:
                        # Boutons de feedback
                        col1, col2, col3 = st.columns([0.1, 0.1, 0.8])
                        
                        with col1:
                            thumbs_up_key = f"thumbs_up_{msg['message_id']}_{i}"
                            if st.button("👍", key=thumbs_up_key):
                                # Vérifier si un feedback est déjà en cours
                                if "feedback_in_progress" not in st.session_state:
                                    st.session_state.feedback_in_progress = False
                                
                                if st.session_state.feedback_in_progress:
                                    with feedback_container:
                                        st.warning("Veuillez attendre la fin de l'opération en cours...")
                                else:
                                    st.session_state.feedback_in_progress = True
                                    try:
                                        with feedback_container:
                                            with st.spinner("Envoi du feedback..."):
                                                response = send_feedback(
                                                    msg["message_id"], 
                                                    user_query, 
                                                    True, 
                                                    st.session_state.session_id,
                                                    st.session_state.agent_type
                                                )
                                        
                                        st.session_state.feedback_given.add(feedback_key)
                                        st.session_state[feedback_type_key] = "positive"
                                        
                                        # Afficher un message selon la réponse
                                        with feedback_container:
                                            if response:
                                                action_code = (response.get("action_code") or "").upper()
                                                action_text = (response.get("action") or "").lower()

                                                if action_code == "HIGH_QUALITY" or "high_quality" in action_text:
                                                    st.success("Merci ! Cette réponse a été marquée comme de haute qualité.", icon="🙂")
                                                else:
                                                    st.success("Merci pour votre feedback !", icon="👍")
                                            else:
                                                st.info("Feedback reçu.", icon="ℹ️")
                                    except Exception as e:
                                        st.error(f"Erreur lors de l'envoi du feedback : {str(e)}")
                                    finally:                                           
                                        st.session_state.feedback_in_progress = False
                                    
                        with col2:
                            thumbs_down_key = f"thumbs_down_{msg['message_id']}_{i}"
                            if st.button("👎", key=thumbs_down_key):
                                # Vérifier si un feedback est déjà en cours
                                if "feedback_in_progress" not in st.session_state:
                                    st.session_state.feedback_in_progress = False
                                
                                if st.session_state.feedback_in_progress:
                                    with feedback_container:
                                        st.warning("Veuillez attendre la fin de l'opération en cours...")
                                else:
                                    st.session_state.feedback_in_progress = True
                                    try:
                                        with feedback_container:
                                            with st.spinner("Envoi du feedback..."):
                                                response = send_feedback(
                                                    msg["message_id"], 
                                                    user_query, 
                                                    False, 
                                                    st.session_state.session_id,
                                                    st.session_state.agent_type
                                                )
                                        
                                        st.session_state.feedback_given.add(feedback_key)
                                        st.session_state[feedback_type_key] = "negative"
                                        
                                        # Afficher un message selon la réponse
                                        with feedback_container:
                                            if response:
                                                action_code = (response.get("action_code") or "").upper()
                                                action_text = (response.get("action") or "").lower()

                                                if action_code == "IGNORE" or "ignore" in action_text:
                                                    st.error("Feedback reçu. Cette réponse ne sera plus utilisée.", icon="🔄")
                                                else:
                                                    st.error("Feedback reçu. Nous allons nous améliorer.", icon="👎")
                                            else:
                                                st.info("Feedback reçu.", icon="ℹ️")
                                    except Exception as e:
                                        st.error(f"Erreur lors de l'envoi du feedback : {str(e)}")
                                    finally:
                                        st.session_state.feedback_in_progress = False
                    else:
                        # Afficher le type de feedback déjà fourni
                        feedback_type = st.session_state.get(feedback_type_key, None)
                        with feedback_container:
                            if feedback_type == "positive":
                                st.success("Vous avez déjà validé cette réponse.", icon="👍")
                            elif feedback_type == "negative":
                                st.error("Vous avez déjà signalé cette réponse.", icon="👎")
                            else:
                                st.info("Feedback reçu.", icon="ℹ️")
                
                    # Si des sources sont citées (debug), afficher l'accès aux sources
                    if st.session_state.debug_mode and st.session_state.agent_type != "deep_research_agent":
                        source_ids = extract_source_ids(msg["content"])
                        if source_ids:
                            with st.expander("Voir les sources citées", expanded=False):
                                # Récupérer les infos de sources
                                source_infos = get_source_file_info_batch(source_ids)
                                
                                for s_idx, source_id in enumerate(source_ids):
                                    # Nom de fichier (fallback)
                                    display_name = source_infos.get(source_id, {}).get("file_name", f"Source {source_id}")
                                    source_btn_key = f"src_{source_id}_{i}_{s_idx}"
                                    
                                    if st.button(f"Charger {display_name}", key=source_btn_key):
                                        with st.spinner(f"Chargement de {display_name}..."):
                                            source_data = get_source_content(source_id)
                                            if source_data and "content" in source_data:
                                                st.session_state.source_content = source_data["content"]
                                                st.session_state.current_tab = "Contenu source"
                                                st.rerun()
                        
                        # Dernière réponse : bouton d'extraction du graphe (désactivé pour deep_research_agent)
                        if st.session_state.agent_type != "deep_research_agent":
                            extract_kg_key = f"extract_kg_{i}"
                            if st.button("Extraire le graphe", key=extract_kg_key):
                                with st.spinner("Extraction des données du graphe..."):
                                    # Requête utilisateur associée
                                    user_query = ""
                                    if i > 0 and st.session_state.messages[i-1]["role"] == "user":
                                        user_query = st.session_state.messages[i-1]["content"]
                                        
                                    # Extraire un sous-graphe lié à la requête
                                    kg_data = get_knowledge_graph_from_message(msg["content"], user_query)
                                    if kg_data and len(kg_data.get("nodes", [])) > 0:
                                        # Stocker kg_data sur le message courant
                                        st.session_state.messages[i]["kg_data"] = kg_data
                                        # Mettre à jour l'index du message courant pour le graphe
                                        st.session_state.current_kg_message = i
                                        st.session_state.current_tab = "Graphe de connaissances"  # basculer automatiquement
                                        st.rerun()
        
        # Nouveau message
        if prompt := st.chat_input("Posez votre question…", key="chat_input"):
            # Vérifier si une requête est déjà en cours
            if "processing_lock" not in st.session_state:
                st.session_state.processing_lock = False
                
            if st.session_state.processing_lock:
                st.warning("Veuillez attendre la fin de l'opération en cours...")
                return
                
            st.session_state.processing_lock = True
            
            with st.chat_message("user"):
                st.write(prompt)
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            with st.chat_message("assistant"):
                try:
                    # Placeholder pour la réponse
                    message_placeholder = st.empty()
                    full_response = ""
                    thinking_content = ""
                    
                    # Streaming activé ? (désactivé en mode debug)
                    use_stream = st.session_state.get("use_stream", True) and not st.session_state.debug_mode
                    
                    if use_stream:
                        # Gestionnaire de tokens
                        def handle_token(token, is_thinking=False):
                            nonlocal full_response, thinking_content
                            try:
                                # Le token est-il un JSON ?
                                if isinstance(token, str) and token.startswith("{") and token.endswith("}"):
                                    try:
                                        import json
                                        # Essayer de parser le JSON
                                        json_data = json.loads(token)
                                        if "content" in json_data:
                                            token = json_data["content"]
                                        elif "status" in json_data:
                                            # Ignorer les messages de statut
                                            return
                                    except json.JSONDecodeError as json_error:
                                        # JSON invalide : conserver tel quel
                                        print(f"Erreur de parsing JSON: {str(json_error)}")
                                        pass
                                
                                if is_thinking:
                                    # Accumuler le raisonnement
                                    thinking_content += token
                                    # Formater en blockquote
                                    thinking_lines = thinking_content.split('\n')
                                    quoted_thinking = '\n'.join([f"> {line}" for line in thinking_lines])
                                    # Afficher dans le placeholder
                                    message_placeholder.markdown(quoted_thinking)
                                else:
                                    # Accumuler la réponse
                                    full_response += token
                                    # Afficher (avec curseur)
                                    message_placeholder.markdown(full_response + "▌")
                            except Exception as e:
                                print(f"Erreur lors du traitement d'un token: {str(e)}")
                        
                        # Utiliser l'API streaming
                        with st.spinner("Réflexion..."):
                            try:
                                raw_thinking = send_message_stream(prompt, handle_token)
                                # Vérifier la présence d'une réponse
                                if not full_response or full_response.startswith("{") and full_response.endswith("}"):
                                    print("Format streaming inattendu, utilisation de l'API non-streaming")
                                    response = send_message(prompt)
                                    if response:
                                        full_response = (
                                            response.get("answer")
                                            or response.get("detail")
                                            or str(response)
                                        )
                                        message_placeholder.markdown(full_response)
                            except Exception as e:
                                print(f"Échec API streaming: {str(e)}")
                                response = send_message(prompt)
                                if response:
                                    full_response = (
                                        response.get("answer")
                                        or response.get("detail")
                                        or str(response)
                                    )
                                    message_placeholder.markdown(full_response)
                        
                        # Dernière mise à jour : retirer le curseur
                        message_placeholder.markdown(full_response)
                        
                        # Construire l'objet message
                        message_obj = {
                            "role": "assistant",
                            "content": full_response,
                            "message_id": str(uuid.uuid4())
                        }
                        
                        # Attacher raw_thinking si présent
                        if thinking_content:
                            message_obj["raw_thinking"] = thinking_content
                            message_obj["processed_content"] = full_response
                    else:
                        # Utiliser l'API non-streaming
                        with st.spinner("Réflexion..."):
                            response = send_message(prompt)
                        
                        if response:
                            answer = (
                                response.get("answer")
                                or response.get("detail")
                                or "Désolé, je ne peux pas traiter votre requête."
                            )
                            
                            # Afficher la réponse
                            message_placeholder.markdown(answer)
                            
                            # Construire l'objet message
                            message_obj = {
                                "role": "assistant", 
                                "content": answer,
                                "message_id": str(uuid.uuid4())
                            }
                            
                            # Attacher raw_thinking si présent
                            if "raw_thinking" in response:
                                message_obj["raw_thinking"] = response["raw_thinking"]
                                message_obj["processed_content"] = answer
                                
                            # Mettre à jour la trace d'exécution (debug)
                            if "execution_log" in response and st.session_state.debug_mode:
                                st.session_state.execution_log = response["execution_log"]
                        else:
                            # Réponse vide
                            error_message = "Désolé, le serveur n'a pas renvoyé de réponse valide."
                            message_placeholder.markdown(error_message)
                            message_obj = {
                                "role": "assistant", 
                                "content": error_message,
                                "message_id": str(uuid.uuid4())
                            }
                    
                    # Ajouter à l'état de session
                    st.session_state.messages.append(message_obj)
                        
                    # Extraire le graphe depuis la réponse (désactivé pour deep_research_agent)
                    if st.session_state.debug_mode and st.session_state.agent_type != "deep_research_agent":
                        with st.spinner("Extraction des données du graphe..."):
                            # Index du dernier message
                            current_msg_index = len(st.session_state.messages) - 1
                            
                            # Utiliser kg_data du backend en priorité (non streaming)
                            kg_data = response.get("kg_data") if not use_stream else None
                            
                            # Sinon, extraire depuis le texte
                            if not kg_data or len(kg_data.get("nodes", [])) == 0:
                                answer_content = message_obj["content"]
                                kg_data = get_knowledge_graph_from_message(answer_content, prompt)
                            
                            if kg_data and len(kg_data.get("nodes", [])) > 0:
                                # Attacher kg_data au message
                                st.session_state.messages[current_msg_index]["kg_data"] = kg_data
                                
                                # Mettre à jour l'index du message graphe
                                st.session_state.current_kg_message = current_msg_index
                                
                                # Basculer vers l'onglet graphe
                                st.session_state.current_tab = "Graphe de connaissances"
                                st.rerun()
                            else:
                                if st.session_state.agent_type != "deep_research_agent":
                                    st.warning("Impossible d'extraire les données du graphe")
                except Exception as e:
                    st.error(f"Erreur lors du traitement du message : {str(e)}")
                    traceback.print_exc()
                finally:
                    # Libérer le verrou
                    st.session_state.processing_lock = False
                    
            st.rerun()

def clear_chat_with_lock_reset():
    """Effacer la conversation et réinitialiser le verrou de traitement."""
    # Réinitialiser le verrou
    st.session_state.processing_lock = False
    # Appeler la fonction de nettoyage
    clear_chat()