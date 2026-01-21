import streamlit as st
import json
import re
from utils.helpers import display_source_content
from utils.performance import display_performance_stats, clear_performance_data
from components.knowledge_graph import display_knowledge_graph_tab
from components.knowledge_graph.management import display_kg_management_tab
from components.styles import KG_MANAGEMENT_CSS

def display_source_content_tab(tabs):
    """Afficher l'onglet du contenu source."""
    with tabs[2]:
        if st.session_state.source_content:
            st.markdown('<div class="source-content-container">', unsafe_allow_html=True)
            display_source_content(st.session_state.source_content)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            # Message spécifique pour deep_research_agent
            if st.session_state.agent_type == "deep_research_agent":
                st.info(
                    "Deep Research Agent ne fournit pas l'affichage des sources. "
                    "Consultez l'onglet « Trace d'exécution » pour le raisonnement détaillé."
                )
            else:
                st.info("Cliquez sur le bouton « Voir la source » dans une réponse pour afficher le texte source.")

def display_execution_trace_tab(tabs):
    """Afficher l'onglet de trace d'exécution."""
    with tabs[0]:
        # Afficher la trace d'exécution pour DeepResearchAgent
        if st.session_state.agent_type == "deep_research_agent":
            # Titre
            st.markdown("""
            <div style="padding:10px 0px; margin:15px 0; border-bottom:1px solid #eee;">
                <h2 style="margin:0; color:#333333;">Exécution — recherche approfondie</h2>
            </div>
            """, unsafe_allow_html=True)

            # Indiquer l'outil courant
            tool_type = (
                "Avancé (DeeperResearch)"
                if st.session_state.get("use_deeper_tool", True)
                else "Standard (DeepResearch)"
            )
            st.markdown(f"""
            <div style="background-color:#f0f7ff; padding:8px 15px; border-radius:5px; margin-bottom:15px; border-left:4px solid #4285F4;">
                <span style="font-weight:500;">Outil courant :</span>{tool_type}
            </div>
            """, unsafe_allow_html=True)
            
            # Si l'outil avancé est activé, afficher les détails
            if st.session_state.get("use_deeper_tool", True):
                with st.expander("Détails des fonctionnalités avancées", expanded=False):
                    st.markdown("""
                    #### Enrichissement par communautés
                    Identification des communautés pertinentes et extraction automatique d'informations de contexte utiles.

                    #### Enrichissement du graphe
                    Construction à la volée d'un sous-graphe lié à la requête pour faciliter le raisonnement structurel.

                    #### Traçabilité des preuves
                    Enregistrement du chemin de raisonnement et des sources de preuve pour des conclusions explicables.
                    """)

            # Tenter d'abord de récupérer les logs d'exécution
            execution_logs = []
            
            # 1) session_state.execution_logs
            if hasattr(st.session_state, 'execution_logs') and st.session_state.execution_logs:
                execution_logs = st.session_state.execution_logs
            
            # 2) fallback : session_state.execution_log
            elif hasattr(st.session_state, 'execution_log') and st.session_state.execution_log:
                for entry in st.session_state.execution_log:
                    if entry.get("node") == "deep_research" and entry.get("output"):
                        output = entry.get("output")
                        if isinstance(output, str):
                            # Split par lignes
                            execution_logs = output.strip().split('\n')
            
            # 3) fallback : raw_thinking dans les messages
            if not execution_logs and len(st.session_state.messages) > 0:
                for msg in reversed(st.session_state.messages):  # depuis le plus récent
                    if msg.get("role") == "assistant" and "raw_thinking" in msg:
                        thinking_text = msg["raw_thinking"]
                        # Extraire des lignes
                        if "[Recherche approfondie]" in thinking_text or "[Recherche KB]" in thinking_text:
                            execution_logs = thinking_text.strip().split('\n')
                            break
            
            # 4) fallback : raw_thinking en session_state
            if not execution_logs and 'raw_thinking' in st.session_state:
                thinking_text = st.session_state.raw_thinking
                if thinking_text and ("[Recherche approfondie]" in thinking_text or "[Recherche KB]" in thinking_text):
                    execution_logs = thinking_text.strip().split('\n')
            
            # Si l'outil avancé est activé : afficher aussi communauté/graphe si disponible
            if st.session_state.get("use_deeper_tool", True) and "reasoning_chain" in st.session_state:
                reasoning_chain = st.session_state.reasoning_chain
                
                # Statistiques communauté + graphe
                if reasoning_chain:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("#### Analyse de communautés")
                        steps = reasoning_chain.get("steps", [])
                        community_step = next((s for s in steps if "knowledge_community_analysis" in s.get("search_query", "")), None)
                        
                        if community_step:
                            st.success("✓ Communautés pertinentes identifiées")
                            evidence = community_step.get("evidence", [])
                            
                            for ev in evidence:
                                if ev.get("source_type") == "community_knowledge":
                                    with st.expander(f"Connaissance communauté {ev.get('evidence_id', '')}"):
                                        st.write(ev.get("content", ""))
                        else:
                            st.info("Aucune analyse de communautés exécutée")
                    
                    with col2:
                        st.markdown("#### Graphe de connaissances")
                        # Données de graphe
                        if "knowledge_graph" in st.session_state:
                            kg = st.session_state.knowledge_graph
                            st.metric("Nombre d'entités", kg.get("entity_count", 0))
                            st.metric("Nombre de relations", kg.get("relation_count", 0))
                            
                            # Entités centrales
                            central_entities = kg.get("central_entities", [])
                            if central_entities:
                                st.write("**Entités centrales :**")
                                for entity in central_entities[:5]:
                                    entity_id = entity.get("id", "")
                                    entity_type = entity.get("type", "Inconnu")
                                    st.markdown(f"- **{entity_id}** ({entity_type})")
                        else:
                            st.info("Aucune donnée de graphe disponible")
            
            # Si aucun log n'est trouvé : afficher une aide
            if not execution_logs:
                st.info(
                    "En attente des logs d'exécution. Envoyez une nouvelle requête pour générer une trace. "
                    "Si vous avez déjà envoyé une requête, réessayez."
                )
            else:
                # Affichage formaté
                display_formatted_logs(execution_logs)
        else:
            # Trace d'exécution standard
            if st.session_state.execution_log:
                for entry in st.session_state.execution_log:
                    with st.expander(f"Nœud : {entry['node']}", expanded=False):
                        st.markdown("**Entrée :**")
                        st.code(json.dumps(entry["input"], ensure_ascii=False, indent=2), language="json")
                        st.markdown("**Sortie :**")
                        st.code(json.dumps(entry["output"], ensure_ascii=False, indent=2), language="json")
            else:
                st.info("La trace d'exécution apparaîtra ici après l'envoi d'une requête.")

def display_formatted_logs(log_lines):
    """Afficher les lignes de logs avec une mise en forme."""
    if not log_lines:
        st.warning("Aucun log d'exécution")
        return
        
    # Détecter des marqueurs de recherche approfondie / recherche KB
    has_deep_research_markers = any("[Recherche approfondie]" in line for line in log_lines)
    has_kb_search_markers = any("[Recherche KB]" in line for line in log_lines)
    
    if has_deep_research_markers or has_kb_search_markers:
        # Affichage renforcé des logs de recherche approfondie
        current_round = None
        in_search_results = False
        
        # Conteneur d'itérations pliable
        current_iteration = None
        current_iteration_content = []
        iterations = []
        current_round = None

        for line in log_lines:
            # Détecter le début d'une nouvelle itération
            if "[Recherche approfondie] Début itération" in line:
                # Sauvegarder l'itération précédente
                if current_iteration_content:
                    iterations.append({
                        "round": current_round,
                        "content": current_iteration_content
                    })
                
                # Extraire le numéro d'itération
                round_match = re.search(r"Début itération\s*(\d+)", line)
                if round_match:
                    current_round = int(round_match.group(1))
                    current_iteration_content = [line]
            # Ajouter les lignes au contenu courant
            elif current_round is not None:
                if current_iteration_content is not None:
                    current_iteration_content.append(line)
            
            # Requête exécutée
            elif "[Recherche approfondie] Requête:" in line:
                if current_iteration_content is not None:
                    current_iteration_content.append(line)
            
            # Début recherche KB
            elif "[Recherche KB] Début recherche:" in line:
                in_search_results = True
                if current_iteration_content is not None:
                    current_iteration_content.append(line)
            
            # Résultats KB
            elif "[Recherche KB]" in line:
                if current_iteration_content is not None:
                    current_iteration_content.append(line)
            
            # Information utile
            elif "[Recherche approfondie] Information utile:" in line:
                if current_iteration_content is not None:
                    current_iteration_content.append(line)
            
            # Fin itération
            elif "[Recherche approfondie] Fin itération (pas de nouvelle requête)" in line:
                if current_iteration_content is not None:
                    current_iteration_content.append(line)
            
            # Autres lignes
            elif current_iteration_content is not None:
                current_iteration_content.append(line)
        
        # Ajouter la dernière itération
        if current_iteration_content:
            iterations.append({
                "round": current_round,
                "content": current_iteration_content
            })
        
        # Si des itérations ont été identifiées
        if iterations:
            # Sélecteur d'itération
            st.markdown("#### Choisir une itération")
            
            # Filtrer les itérations sans numéro
            valid_iterations = [it for it in iterations if it["round"] is not None]
            if not valid_iterations:
                st.warning("Aucune itération valide trouvée")
                return
                
            # Créer les options
            iteration_options = {f"Itération {it['round']}": it for it in valid_iterations}
            
            # Par défaut : itération 1 si disponible
            default_key = next(
                (k for k in iteration_options.keys() if "1" in k),
                list(iteration_options.keys())[0],
            )
            
            selected_round_key = st.selectbox(
                "Itération", 
                list(iteration_options.keys()),
                index=list(iteration_options.keys()).index(default_key)
            )
            
            # Itération sélectionnée
            iteration = iteration_options[selected_round_key]
            
            # Afficher le contenu de l'itération
            st.markdown("""
            <div style="padding:10px 0; margin:10px 0; border-bottom:1px solid #eee;">
                <h4 style="margin:0;">Détails de l'itération</h4>
            </div>
            """, unsafe_allow_html=True)
            
            # Classer les lignes
            queries = []
            kb_searches = []
            kb_results = []
            useful_info = None
            other_lines = []
            
            for line in iteration.get("content", []):
                if "[Recherche approfondie] Requête:" in line:
                    query = re.sub(r"\[Recherche approfondie\] Requête:", "", line).strip()
                    queries.append(query)
                elif "[Recherche KB] Début recherche:" in line:
                    search = re.sub(r"\[Recherche KB\] Début recherche:", "", line).strip()
                    kb_searches.append(search)
                elif "[Recherche KB] Résultat:" in line:
                    result = line
                    kb_results.append(result)
                elif "[Recherche approfondie] Information utile:" in line:
                    useful_info = re.sub(r"\[Recherche approfondie\] Information utile:", "", line).strip()
                else:
                    other_lines.append(line)
            
            # Afficher les requêtes
            if queries:
                st.markdown("##### Requêtes exécutées")
                for query in queries:
                    st.markdown(f"""
                    <div style="background-color:#f5f5f5; padding:8px; border-left:4px solid #4CAF50; margin:8px 0; border-radius:3px;">
                        {query}
                    </div>
                    """, unsafe_allow_html=True)
            
            # Afficher l'information utile
            if useful_info:
                st.markdown("##### Informations utiles détectées")
                st.markdown(f"""
                <div style="background-color:#E8F5E9; padding:10px; border-left:4px solid #4CAF50; margin:10px 0; border-radius:4px;">
                    {useful_info}
                </div>
                """, unsafe_allow_html=True)
            
            # Afficher la recherche KB
            if kb_searches or kb_results:
                st.markdown("##### Recherche dans la base de connaissances")
                col1, col2 = st.columns(2)
                
                with col1:
                    if kb_searches:
                        st.markdown("**Requêtes**")
                        for search in kb_searches:
                            st.markdown(f"""
                            <div style="background-color:#FFF8E1; padding:8px; border-left:4px solid #FFA000; margin:8px 0; border-radius:3px;">
                                {search}
                            </div>
                            """, unsafe_allow_html=True)
                
                with col2:
                    if kb_results:
                        st.markdown("**Résultats**")
                        st.code("\n".join(kb_results), language="text")
            
            # Afficher les autres logs
            if other_lines:
                with st.expander("Logs détaillés", expanded=False):
                    # Conteneur
                    st.markdown("""
                    <div style="background-color:#f8f9fa; padding:10px; border-radius:5px; margin:10px 0; font-family:monospace;">
                    """, unsafe_allow_html=True)
                    
                    # Affichage ligne par ligne
                    for line in other_lines:
                        if "[Recherche KB]" in line:
                            st.markdown(f'<div style="padding:2px 0; color:#f57c00;">{line}</div>', unsafe_allow_html=True)
                        elif "[Recherche approfondie]" in line:
                            st.markdown(f'<div style="padding:2px 0; color:#1976d2;">{line}</div>', unsafe_allow_html=True)
                        elif "[Recherche double-chemin]" in line:
                            st.markdown(f'<div style="padding:2px 0; color:#7b1fa2;">{line}</div>', unsafe_allow_html=True)
                        else:
                            st.markdown(f'<div style="padding:2px 0; color:#666;">{line}</div>', unsafe_allow_html=True)
                    
                    st.markdown("</div>", unsafe_allow_html=True)
        else:
            # Aucune itération détectée : affichage par type
            deep_research_logs = [line for line in log_lines if "[Recherche approfondie]" in line]
            kb_search_logs = [line for line in log_lines if "[Recherche KB]" in line]
            other_logs = [
                line
                for line in log_lines
                if "[Recherche approfondie]" not in line and "[Recherche KB]" not in line
            ]
            
            # Utiliser des onglets
            log_tabs = st.tabs(["Recherche approfondie", "Recherche KB", "Autres logs"])
            
            with log_tabs[0]:
                for line in deep_research_logs:
                    if "Information utile" in line:
                        useful_info = re.sub(r"\[Recherche approfondie\] Information utile:", "", line).strip()
                        st.markdown(f"""
                        <div style="background-color:#E8F5E9; padding:10px; border-left:4px solid #4CAF50; margin:10px 0; border-radius:4px;">
                            <span style="color:#4CAF50; font-weight:bold;">Information utile :</span><br>{useful_info}
                        </div>
                        """, unsafe_allow_html=True)
                    elif "Requête" in line:
                        query = re.sub(r"\[Recherche approfondie\] Requête:", "", line).strip()
                        st.markdown(f"""
                        <div style="background-color:#f5f5f5; padding:8px; border-left:4px solid #4CAF50; margin:8px 0; border-radius:3px;">
                            <span style="color:#4CAF50; font-weight:bold;">Requête :</span> {query}
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"<span style='color:#1976d2;'>{line}</span>", unsafe_allow_html=True)
            
            with log_tabs[1]:
                for line in kb_search_logs:
                    if "Début recherche" in line:
                        search = re.sub(r"\[Recherche KB\] Début recherche:", "", line).strip()
                        st.markdown(f"""
                        <div style="background-color:#FFF8E1; padding:8px; border-left:4px solid #FFA000; margin:8px 0; border-radius:3px;">
                            <span style="color:#FFA000; font-weight:bold;">Début recherche :</span> {search}
                        </div>
                        """, unsafe_allow_html=True)
                    elif "Résultat" in line:
                        st.markdown(f"<span style='color:#f57c00; font-weight:bold;'>{line}</span>", unsafe_allow_html=True)
                    else:
                        st.markdown(f"<span style='color:#f57c00;'>{line}</span>", unsafe_allow_html=True)
            
            with log_tabs[2]:
                if other_logs:
                    # Conteneur
                    st.markdown("""
                    <div style="background-color:#f8f9fa; padding:10px; border-radius:5px; font-family:monospace;">
                    """, unsafe_allow_html=True)
                    
                    for line in other_logs:
                        if "[Recherche double-chemin]" in line:
                            st.markdown(f'<div style="padding:2px 0; color:#7b1fa2;">{line}</div>', unsafe_allow_html=True)
                        else:
                            st.markdown(f'<div style="padding:2px 0; color:#666;">{line}</div>', unsafe_allow_html=True)
                    
                    st.markdown("</div>", unsafe_allow_html=True)
                else:
                    st.info("Aucun autre log")
    else:
        # Sans marqueur : affichage simple
        st.code("\n".join(log_lines), language="text")

def add_performance_tab(tabs):
    """Ajouter l'onglet de monitoring des performances."""
    with tabs[4]:  # 5e onglet
        st.markdown('<div class="debug-header">Statistiques de performance</div>', unsafe_allow_html=True)
        display_performance_stats()
        
        # Bouton de nettoyage
        if st.button("Effacer les données de performance"):
            clear_performance_data()
            st.rerun()

def display_debug_panel():
    """Afficher le panneau de debug."""
    st.subheader("🔍 Informations de debug")
    
    # Onglets de debug
    tabs = st.tabs([
        "Trace d'exécution",
        "Graphe de connaissances",
        "Contenu source",
        "Gestion du graphe",
        "Performance",
    ])
    
    # Trace d'exécution
    display_execution_trace_tab(tabs)
    
    # Graphe
    display_knowledge_graph_tab(tabs)
    
    # Sources
    display_source_content_tab(tabs)
    
    # Gestion du graphe - chargement à la demande
    if st.session_state.current_tab == "Gestion du graphe":
        display_kg_management_tab(tabs)
    else:
        with tabs[3]:
            if st.button("Charger le panneau de gestion du graphe", key="load_kg_management"):
                st.session_state.current_tab = "Gestion du graphe"
                st.rerun()
            else:
                st.info("Cliquez sur le bouton ci-dessus pour charger le panneau de gestion du graphe.")
    
    # Performance
    add_performance_tab(tabs)
    
    # Contrôler le changement d'onglet via JS
    #
    # NOTE:
    # L'ancien script écoutait `DOMContentLoaded`, or Streamlit rerun n'émet pas
    # cet événement → les boutons ("Charger la source", "Extraire le graphe")
    # semblent "ne rien faire" car l'onglet ne bascule pas.
    #
    # Ici on exécute une logique idempotente à chaque rerun :
    # - on cible le groupe d'onglets de debug (celui qui contient "Trace d'exécution")
    # - on clique l'onglet dont le texte == `st.session_state.current_tab`
    desired_tab = st.session_state.current_tab or "Trace d'exécution"
    desired_tab_js = json.dumps(desired_tab, ensure_ascii=False)
    anchor_tab_js = json.dumps("Trace d'exécution", ensure_ascii=False)
    
    # CSS : gestion du graphe
    kg_management_css = KG_MANAGEMENT_CSS
    st.markdown(kg_management_css, unsafe_allow_html=True)

    # Injecter du JS pour basculer automatiquement sur l'onglet ciblé
    tab_js = f"""
    <script>
      (function() {{
        const desired = {desired_tab_js};
        const anchor = {anchor_tab_js}; // permet d'identifier le bon groupe d'onglets (debug)

        function normalize(s) {{
          return (s || '').replace(/\\s+/g, ' ').trim();
        }}

        function trySelect() {{
          const groups = Array.from(document.querySelectorAll('[data-testid=\"stTabs\"]'));
          for (const g of groups) {{
            const tabs = Array.from(g.querySelectorAll('[data-baseweb=\"tab\"]'));
            const texts = tabs.map(t => normalize(t.textContent));
            if (!texts.includes(anchor)) continue; // pas le groupe "debug"

            const idx = texts.indexOf(normalize(desired));
            if (idx >= 0 && tabs[idx]) {{
              tabs[idx].click();
            }}
            return true;
          }}
          return false;
        }}

        // Retenter quelques fois: Streamlit peut rendre les tabs après ce script
        let attempts = 0;
        (function tick() {{
          attempts += 1;
          if (trySelect()) return;
          if (attempts < 25) setTimeout(tick, 120);
        }})();
      }})();
    </script>
    """
    
    # Injecter le JS uniquement si nécessaire
    if "current_tab" in st.session_state:
        st.markdown(tab_js, unsafe_allow_html=True)