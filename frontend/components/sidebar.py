import streamlit as st
from utils.api import clear_chat
from frontend_config.settings import examples

def display_sidebar():
    """Afficher la barre latérale de l'application."""
    with st.sidebar:
        st.title("📚 GraphRAG")
        st.markdown("---")
        
        # Sélection de l'agent
        st.header("Sélection de l'agent")
        agent_type = st.radio(
            "Choisir la stratégie de recherche :",
            ["graph_agent", "hybrid_agent", "naive_rag_agent", "deep_research_agent", "fusion_agent"],
            index=0 if st.session_state.agent_type == "graph_agent" 
                    else (1 if st.session_state.agent_type == "hybrid_agent" 
                         else (2 if st.session_state.agent_type == "naive_rag_agent" 
                              else (3 if st.session_state.agent_type == "deep_research_agent"
                                   else 4))),
            help=(
                "graph_agent : recherche locale + globale sur le graphe ; "
                "hybrid_agent : recherche hybride (graphe + sémantique) ; "
                "naive_rag_agent : RAG vectoriel simple ; "
                "deep_research_agent : recherche approfondie multi-étapes ; "
                "fusion_agent : analyse fusionnée basée sur plusieurs techniques."
            ),
            key="sidebar_agent_type"
        )
        # Mettre à jour l'agent global
        st.session_state.agent_type = agent_type

        # Options de raisonnement (uniquement pour deep_research_agent)
        if agent_type == "deep_research_agent":
            # Afficher le raisonnement
            show_thinking = st.checkbox("Afficher le raisonnement", 
                                    value=st.session_state.get("show_thinking", False), 
                                    key="sidebar_show_thinking",
                                    help="Afficher le processus de raisonnement de l'IA")
            # Mettre à jour show_thinking
            st.session_state.show_thinking = show_thinking
            
            # Outil avancé
            use_deeper = st.checkbox("Utiliser l'outil de recherche avancé", 
                                value=st.session_state.get("use_deeper_tool", True), 
                                key="sidebar_use_deeper",
                                help="Activer l'amélioration via détection de communautés et enrichissement du graphe")
            # Mettre à jour use_deeper_tool
            st.session_state.use_deeper_tool = use_deeper
            
            # Description de l'outil
            if use_deeper:
                st.info(
                    "Outil avancé : combine détection de communautés et enrichissement du graphe "
                    "pour un raisonnement multi-niveaux plus profond."
                )
            else:
                st.info("Outil standard : recherche et raisonnement multi-étapes de base.")
                
        elif "show_thinking" in st.session_state:
            # Si l'agent change, réinitialiser l'affichage du raisonnement
            st.session_state.show_thinking = False
        
        st.markdown("---")
        
        # Paramètres (debug + streaming)
        st.header("Paramètres")
        
        # Mode debug
        debug_mode = st.checkbox("Activer le mode debug", 
                               value=st.session_state.debug_mode, 
                               key="sidebar_debug_mode",
                               help="Afficher la trace d'exécution, le graphe de connaissances et les sources")
        
        # Si on active le debug, désactiver le streaming
        previous_debug_mode = st.session_state.debug_mode
        if debug_mode != previous_debug_mode:
            if debug_mode:
                # Désactiver le streaming en mode debug
                st.session_state.use_stream = False
        
        # Mettre à jour debug_mode
        st.session_state.debug_mode = debug_mode
        
        # Streaming (seulement si debug désactivé)
        if not debug_mode:
            use_stream = st.checkbox("Utiliser la réponse en streaming", 
                                   value=st.session_state.get("use_stream", True), 
                                   key="sidebar_use_stream",
                                   help="Afficher la génération en temps réel")
            # Mettre à jour use_stream
            st.session_state.use_stream = use_stream
        else:
            st.info("Le streaming est désactivé en mode debug.")
        
        st.markdown("---")
        
        # Exemples de questions
        st.header("Exemples de questions")
        example_questions = examples
        
        for question in example_questions:
            st.markdown(f"""
            <div style="background-color: #f7f7f7; padding: 8px; 
                 border-radius: 4px; margin: 5px 0; font-size: 14px; cursor: pointer;">
                {question}
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # À propos
        st.markdown("""
        ### À propos
        Cette démo GraphRAG construit un graphe de connaissances à partir de documents locaux et répond via différentes stratégies d'agents.
        
        Le **mode debug** permet d'afficher :
        - Trace d'exécution
        - Visualisation du graphe
        - Contenu source
        - Monitoring des performances
        """)
        
        # Bouton reset
        if st.button("🗑️ Effacer l'historique", key="clear_chat"):
            clear_chat()