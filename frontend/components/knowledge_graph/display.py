import streamlit as st
from utils.api import get_knowledge_graph, get_kg_reasoning
from .visualization import visualize_knowledge_graph
import re

def display_knowledge_graph_tab(tabs):
    """Afficher l'onglet du graphe de connaissances (chargement à la demande)."""
    with tabs[1]:
        st.markdown('<div class="kg-controls">', unsafe_allow_html=True)

        # Vérifier le type d'agent
        if st.session_state.agent_type == "naive_rag_agent":
            st.info("Naive RAG utilise une recherche vectorielle classique et ne propose pas de visualisation du graphe.")
            return
        elif st.session_state.agent_type == "deep_research_agent":
            st.info(
                "Deep Research Agent se concentre sur le raisonnement approfondi et ne propose pas de visualisation du graphe. "
                "Consultez l'onglet « Trace d'exécution » pour les détails."
            )
            return
        elif st.session_state.agent_type == "fusion_agent":
            st.info(
                "Fusion Agent combine plusieurs techniques liées au graphe. "
                "La visualisation aide à comprendre les relations et la structure des communautés."
            )
        
        # Séparer l'affichage du graphe et le raisonnement
        kg_tabs = st.tabs(["Affichage du graphe", "Q&R (raisonnement)"])
        
        with kg_tabs[0]:
            # Affichage du graphe
            kg_display_mode = st.radio(
                "Mode d'affichage :",
                ["Graphe lié à la réponse", "Graphe global"],
                key="kg_display_mode",
                horizontal=True
            )
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Utiliser l'état de session pour éviter des rechargements inutiles
            should_load_kg = False
            
            # Détecter un changement d'onglet / de mode d'affichage
            if "current_tab" in st.session_state and st.session_state.current_tab == "Graphe de connaissances":
                if "last_kg_mode" not in st.session_state or st.session_state.last_kg_mode != kg_display_mode:
                    should_load_kg = True
                    st.session_state.last_kg_mode = kg_display_mode
            
            # Afficher le graphe correspondant
            if kg_display_mode == "Graphe lié à la réponse":
                # Graphe lié à la réponse
                if "current_kg_message" in st.session_state and st.session_state.current_kg_message is not None:
                    msg_idx = st.session_state.current_kg_message
                    
                    # Vérifier la validité de l'index et la présence de kg_data
                    if (0 <= msg_idx < len(st.session_state.messages) and 
                        "kg_data" in st.session_state.messages[msg_idx] and 
                        st.session_state.messages[msg_idx]["kg_data"] is not None and
                        len(st.session_state.messages[msg_idx]["kg_data"].get("nodes", [])) > 0):
                        
                        # Aperçu de la réponse
                        msg_preview = st.session_state.messages[msg_idx]["content"][:20] + "..."
                        st.success(f"Afficher le graphe lié à la réponse « {msg_preview} »")
                        
                        # Visualiser le graphe
                        visualize_knowledge_graph(st.session_state.messages[msg_idx]["kg_data"])
                    else:
                        st.info("Aucune donnée de graphe associée à la réponse courante")
                        # Si aucune donnée, proposer le graphe global
                        st.warning("Tentative de chargement du graphe global...")
                        with st.spinner("Chargement du graphe global..."):
                            kg_data = get_knowledge_graph(limit=100)
                            if kg_data and len(kg_data.get("nodes", [])) > 0:
                                visualize_knowledge_graph(kg_data)
                else:
                    st.info("Envoyez une requête en mode debug pour obtenir un graphe lié à la réponse")
            else:
                # Graphe global
                with st.spinner("Chargement du graphe global..."):
                    kg_data = get_knowledge_graph(limit=100)
                    if kg_data and len(kg_data.get("nodes", [])) > 0:
                        visualize_knowledge_graph(kg_data)
                    else:
                        st.warning("Impossible de charger les données du graphe global")
            
        with kg_tabs[1]:
            # Interface de raisonnement
            st.markdown("## Q&R de raisonnement sur le graphe")
            st.markdown("Explorez les relations et chemins entre entités pour découvrir des liens plus profonds.")
            
            # Choix du type
            reasoning_type = st.selectbox(
                "Type de raisonnement",
                options=[
                    "shortest_path", 
                    "one_two_hop", 
                    "common_neighbors",
                    "all_paths",
                    "entity_cycles",
                    "entity_influence",
                    "entity_community"
                ],
                format_func=lambda x: {
                    "shortest_path": "Chemin le plus court",
                    "one_two_hop": "Relations à 1–2 sauts",
                    "common_neighbors": "Voisins communs",
                    "all_paths": "Tous les chemins",
                    "entity_cycles": "Détection de cycles",
                    "entity_influence": "Analyse d'influence",
                    "entity_community": "Détection de communautés",
                }.get(x, x),
                key="kg_reasoning_type"
            )
            
            # Aide contextuelle
            if reasoning_type == "shortest_path":
                st.info("Trouver le chemin le plus court entre deux entités.")
            elif reasoning_type == "one_two_hop":
                st.info("Trouver les relations directes ou via un intermédiaire (1–2 sauts).")
            elif reasoning_type == "common_neighbors":
                st.info("Trouver les entités liées aux deux entités (voisins communs).")
            elif reasoning_type == "all_paths":
                st.info("Explorer tous les chemins possibles entre deux entités (dans la limite de profondeur).")
            elif reasoning_type == "entity_cycles":
                st.info("Détecter des cycles autour d'une entité (boucles).")
            elif reasoning_type == "entity_influence":
                st.info("Analyser le rayon d'influence d'une entité (liens directs et indirects).")
            elif reasoning_type == "entity_community":
                st.info("Détecter les communautés (clusters) et situer l'entité dans le réseau.")
                # Choix d'algorithme
                algorithm = st.selectbox(
                    "Algorithme de communautés",
                    options=["leiden", "sllpa"],
                    format_func=lambda x: {
                        "leiden": "Leiden",
                        "sllpa": "SLLPA",
                    }.get(x, x),
                    key="community_algorithm"
                )
                
                # Description de l'algorithme
                if algorithm == "leiden":
                    st.markdown("""
                    **Leiden** est une méthode de détection de communautés (proche de Louvain) avec une meilleure garantie de communautés bien connectées.
                    Adaptée aux graphes plus grands ; meilleure qualité mais plus coûteuse en calcul.
                    """)
                else:
                    st.markdown("""
                    **SLLPA** (Speaker-Listener Label Propagation Algorithm) est une méthode de propagation d'étiquettes.
                    Rapide et adaptée aux graphes de petite/moyenne taille, peut détecter des communautés qui se recouvrent.
                    """)
            
            # Formulaires selon le type
            if reasoning_type in ["shortest_path", "one_two_hop", "common_neighbors", "all_paths"]:
                # Types nécessitant deux entités
                col1, col2 = st.columns(2)
                
                with col1:
                    entity_a = st.text_input(
                        "Entité A",
                        key="kg_entity_a",
                        help="Saisissez le nom de la première entité",
                    )
                
                with col2:
                    entity_b = st.text_input(
                        "Entité B",
                        key="kg_entity_b",
                        help="Saisissez le nom de la deuxième entité",
                    )
                
                # Options supplémentaires pour les chemins
                if reasoning_type in ["shortest_path", "all_paths"]:
                    max_depth = st.slider(
                        "Profondeur maximale / sauts",
                        1,
                        5,
                        3,
                        key="kg_max_depth",
                        help="Limiter la profondeur de recherche",
                    )
                else:
                    max_depth = 1  # valeur par défaut
                
                # Bouton d'exécution
                if st.button("Exécuter", key="kg_reasoning_button", help="Lancer le raisonnement sur le graphe"):
                    if not entity_a or not entity_b:
                        st.error("Veuillez saisir deux entités")
                    else:
                        with st.spinner("Exécution du raisonnement sur le graphe..."):
                            # Info de progression
                            process_info = st.empty()
                            process_info.info(f"Traitement : {reasoning_type} (cela peut prendre quelques secondes...)")
                            
                            try:
                                # Appel API
                                result = get_kg_reasoning(
                                    reasoning_type=reasoning_type,
                                    entity_a=entity_a,
                                    entity_b=entity_b,
                                    max_depth=max_depth
                                )
                                
                                # Nettoyer l'info
                                process_info.empty()
                                
                                # Erreurs
                                if "error" in result and result["error"]:
                                    st.error(f"Échec du raisonnement : {result['error']}")
                                    return
                                
                                if len(result.get("nodes", [])) == 0:
                                    st.warning("Aucun résultat pertinent trouvé")
                                    return
                                    
                                # Afficher les résultats
                                display_reasoning_result(reasoning_type, result, entity_a, entity_b)
                                
                                # Visualisation
                                visualize_knowledge_graph(result)
                            except Exception as e:
                                process_info.empty()
                                st.error(f"Erreur lors du traitement : {str(e)}")
                                import traceback
                                st.error(traceback.format_exc())
            else:
                # Types nécessitant une seule entité (entity_cycles, entity_influence, entity_community)
                entity_id = st.text_input("Entité", key="kg_entity_single", help="Saisissez le nom de l'entité")
                
                # Profondeur
                max_depth = st.slider(
                    "Profondeur maximale",
                    1,
                    4,
                    2,
                    key="kg_max_depth_single",
                    help="Limiter la profondeur de recherche",
                )
                
                # Algorithme (communautés)
                algorithm = st.session_state.get("community_algorithm", "leiden") if reasoning_type == "entity_community" else None
                
                # Bouton d'exécution
                if st.button("Exécuter", key="kg_reasoning_button_single", help="Lancer le raisonnement sur le graphe"):
                    if not entity_id:
                        st.error("Veuillez saisir une entité")
                    else:
                        with st.spinner("Exécution du raisonnement sur le graphe..."):
                            # Info de progression
                            process_info = st.empty()
                            process_info.info(f"Traitement : {reasoning_type} (cela peut prendre quelques secondes...)")
                            
                            try:
                                # Appel API
                                result = get_kg_reasoning(
                                    reasoning_type=reasoning_type,
                                    entity_a=entity_id,
                                    max_depth=max_depth,
                                    algorithm=algorithm
                                )
                                
                                # Nettoyer l'info
                                process_info.empty()
                                
                                # Erreurs
                                if "error" in result and result["error"]:
                                    st.error(f"Échec du raisonnement : {result['error']}")
                                    return
                                
                                if len(result.get("nodes", [])) == 0:
                                    st.warning("Aucun résultat pertinent trouvé")
                                    return
                                
                                # Afficher les résultats
                                display_reasoning_result(reasoning_type, result, entity_id)
                                
                                # Visualisation
                                visualize_knowledge_graph(result)
                            except Exception as e:
                                process_info.empty()
                                st.error(f"Erreur lors du traitement : {str(e)}")
                                import traceback
                                st.error(traceback.format_exc())
            
            # Guide d'utilisation
            with st.expander("📖 Guide d'utilisation", expanded=False):
                st.markdown("""
                ### Guide — raisonnement sur le graphe

                Cette fonctionnalité permet d'explorer les relations et la structure du graphe de connaissances.

                #### 1) Chemin le plus court
                - **Entrées** : Entité A et Entité B
                - **Paramètre** : profondeur maximale (sauts)
                - **Sortie** : chemin + longueur

                #### 2) Relations à 1–2 sauts
                - **Entrées** : Entité A et Entité B
                - **Sortie** : liste des chemins (1 ou 2 sauts) + visualisation

                #### 3) Voisins communs
                - **Entrées** : Entité A et Entité B
                - **Sortie** : liste des voisins communs + visualisation

                #### 4) Tous les chemins
                - **Entrées** : Entité A et Entité B
                - **Paramètre** : profondeur maximale
                - **Sortie** : chemins trouvés + visualisation

                #### 5) Détection de cycles
                - **Entrée** : Entité
                - **Paramètre** : profondeur maximale
                - **Sortie** : cycles + visualisation

                #### 6) Analyse d'influence
                - **Entrée** : Entité
                - **Paramètre** : profondeur maximale
                - **Sortie** : statistiques + visualisation

                #### 7) Détection de communautés
                - **Entrée** : Entité
                - **Paramètres** : profondeur maximale + algorithme (Leiden / SLLPA)
                - **Sortie** : statistiques de communautés + visualisation

                ### Conseils
                - Pour de grands graphes, commencez avec une faible profondeur puis augmentez si nécessaire.
                - Dans la visualisation : double-clic pour focaliser, clic droit pour le menu contextuel, clic sur le fond pour réinitialiser.
                """)
            
            # Légende
            with st.expander("🎨 Légende de visualisation", expanded=False):
                st.markdown("""
                ### Couleurs des nœuds (indicatif)

                - **Bleu** : entité source / entité de requête
                - **Rouge** : entité cible
                - **Vert** : nœud intermédiaire / voisin commun
                - **Violet / Cyan / Jaune** : membres de communautés différentes

                ### Interactions
                - **Double-clic** : focaliser sur un nœud et ses voisins directs
                - **Clic droit** : menu contextuel
                - **Clic sur le fond** : réinitialiser la vue
                - **Glisser-déposer** : ajuster la disposition
                - **Molette** : zoom
                """)

def display_reasoning_result(reasoning_type, result, entity_a=None, entity_b=None):
    """Afficher un résumé des résultats selon le type de raisonnement."""
    if reasoning_type == "shortest_path":
        if "path_info" in result:
            # Remplacer des IDs par des noms pour l'affichage
            path_info = result["path_info"]
            if entity_a and entity_b:
                path_info = path_info.replace(entity_a, f"'{entity_a}'")
                path_info = path_info.replace(entity_b, f"'{entity_b}'")
            st.success(f"{path_info} (longueur : {result['path_length']})")
    
    elif reasoning_type == "one_two_hop":
        if "paths_info" in result:
            st.success(f"{result['path_count']} chemin(s) trouvé(s)")
            if result["path_count"] > 0:
                with st.expander("Voir les chemins", expanded=True):
                    for i, path in enumerate(result["paths_info"]):
                        # Formater le chemin
                        formatted_path = format_path_with_names(path)
                        st.markdown(f"**Chemin {i+1}** : {formatted_path}")
    
    elif reasoning_type == "common_neighbors":
        if "common_neighbors" in result:
            st.success(f"{result['neighbor_count']} voisin(s) commun(s) trouvé(s)")
            if result["neighbor_count"] > 0:
                # Formater l'affichage des voisins communs
                neighbors = [format_entity_name(neighbor) for neighbor in result["common_neighbors"]]
                neighbors_str = ", ".join(neighbors)
                if len(neighbors_str) > 200:  # tronquer si trop long
                    neighbors_str = neighbors_str[:200] + "..."
                st.write(f"Voisins communs : {neighbors_str}")
                
                # Afficher la liste complète si elle est longue
                if len(result["common_neighbors"]) > 5:
                    with st.expander("Voir tous les voisins communs", expanded=False):
                        for i, neighbor in enumerate(result["common_neighbors"]):
                            st.markdown(f"- {format_entity_name(neighbor)}")
    
    elif reasoning_type == "all_paths":
        if "paths_info" in result:
            st.success(f"{result['path_count']} chemin(s) trouvé(s)")
            if result["path_count"] > 0:
                with st.expander("Voir les chemins", expanded=True):
                    for i, path in enumerate(result["paths_info"]):
                        # Formater le chemin
                        formatted_path = format_path_with_names(path)
                        st.markdown(f"**Chemin {i+1}** : {formatted_path}")
    
    elif reasoning_type == "entity_cycles":
        if "cycles_info" in result:
            st.success(f"{result['cycle_count']} cycle(s) trouvé(s)")
            if result["cycle_count"] > 0:
                with st.expander("Voir les cycles", expanded=True):
                    for i, cycle in enumerate(result["cycles_info"]):
                        # Formater la description du cycle
                        formatted_desc = format_path_with_names(cycle["description"])
                        st.markdown(f"**Cycle {i+1}** (longueur : {cycle['length']}) : {formatted_desc}")
    
    elif reasoning_type == "entity_influence":
        if "influence_stats" in result:
            stats = result["influence_stats"]
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Connexions directes", stats["direct_connections"])
            with col2:
                st.metric("Connexions totales", stats["total_connections"])
            with col3:
                st.metric("Types de relations", len(stats["connection_types"]))
            
            # Répartition par type de relation
            if stats["connection_types"]:
                st.subheader("Répartition par type de relation")
                for rel_type in stats["connection_types"]:
                    st.markdown(f"- **{rel_type['type']}** : {rel_type['count']}")
    
    elif reasoning_type == "entity_community":
        if "communities" in result:
            st.success(f"{result['community_count']} communauté(s) détectée(s)")
            
            # Communauté de l'entité (affichage)
            if "entity_community" in result:
                entity_name = entity_a if entity_a else "entité courante"
                st.info(f"Communauté de l'entité « {entity_name} » : {result['entity_community']}")
            
            # Détail des communautés
            if result["communities"]:
                with st.expander("Voir le détail des communautés", expanded=True):
                    for comm in result["communities"]:
                        contains = "✓" if comm["contains_center"] else "✗" 
                        st.markdown(f"**Communauté {comm['id']}** (contient l'entité centrale : {contains})")
                        st.markdown(f"- Taille : {comm['size']}")
                        st.markdown(f"- Densité : {comm['density']:.2f}")
                        
                        # Formater les exemples de membres
                        if "sample_members" in comm and comm["sample_members"]:
                            sample_members = [format_entity_name(member) for member in comm["sample_members"]]
                            sample_str = ", ".join(sample_members)
                            if len(sample_str) > 100:  # tronquer si trop long
                                sample_str = sample_str[:100] + "..."
                            st.markdown(f"- Exemples de membres : {sample_str}")
                        
                        st.markdown("---")
                        
        # Afficher un résumé de communauté si présent
        if "community_info" in result and isinstance(result["community_info"], dict):
            info = result["community_info"]
            if "summary" in info and info["summary"]:
                with st.expander("Résumé de la communauté", expanded=True):
                    st.markdown(f"""
                    **ID communauté** : {info.get('id', 'N/A')}
                    
                    **Nombre d'entités** : {info.get('entity_count', 0)}
                    
                    **Nombre de relations** : {info.get('relation_count', 0)}
                    
                    **Résumé** :
                    {info.get('summary', 'Aucun résumé')}
                    """)

def format_entity_name(entity_id):
    """Formater un identifiant d'entité pour un affichage plus lisible."""
    if not entity_id:
        return "Entité inconnue"
    
    # Si l'identifiant ressemble à un nombre, conserver tel quel
    if isinstance(entity_id, (int, float)) or (isinstance(entity_id, str) and entity_id.isdigit()):
        return str(entity_id)
    
    # Sinon, entourer le nom de guillemets
    return f"'{entity_id}'"

def format_path_with_names(path):
    """Formater les identifiants d'entité dans un chemin pour un affichage plus lisible."""
    if not path:
        return ""
    
    # Remplacer les IDs d'entités dans le chemin
    formatted = path
    
    # Détecter et remplacer les IDs d'entités
    entity_pattern = r'\b([a-zA-Z0-9_\u4e00-\u9fa5]+)\b'
    
    def replace_entity(match):
        entity = match.group(1)
        
        # Ignorer les noms de relations (souvent entre crochets)
        if "-[" in match.string[max(0, match.start()-2):match.start()]:
            return entity
        
        # Ignorer le type de relation
        if match.start() > 0 and match.string[match.start()-1:match.start()+len(entity)+1] == f"[{entity}]":
            return entity
        
        return format_entity_name(entity)
    
    # Appliquer le remplacement
    formatted = re.sub(entity_pattern, replace_entity, formatted)
    
    return formatted

def get_node_color(node_type, is_center=False):
    """Retourner une couleur selon le type de nœud (et s'il s'agit du nœud central)."""
    from frontend_config.settings import NODE_TYPE_COLORS, KG_COLOR_PALETTE
    
    # Nœud central
    if is_center:
        return NODE_TYPE_COLORS["Center"]
    
    # Couleurs pré-définies
    if node_type in NODE_TYPE_COLORS:
        return NODE_TYPE_COLORS[node_type]
    
    # Nœuds de communauté
    if isinstance(node_type, str) and "Community" in node_type:
        try:
            # Extraire l'ID de communauté
            comm_id_str = node_type.replace("Community", "")
            # Gérer la chaîne vide
            if not comm_id_str:
                comm_id = 0
            else:
                comm_id = int(comm_id_str)
                
            # Index de couleur via modulo
            color_index = (comm_id - 1) % len(KG_COLOR_PALETTE) if comm_id > 0 else 0
            return KG_COLOR_PALETTE[color_index]
        except (ValueError, TypeError):
            # Échec de conversion : couleur par défaut
            return "#757575"  # gris
    
    # Autres types : couleur par défaut
    return "#757575"  # gris