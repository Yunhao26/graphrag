import os
import sys

import streamlit as st

# Ensure the repository root is on sys.path so we import the local `graphrag_agent`
# package (and not an unrelated copy from PYTHONPATH).
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _REPO_ROOT not in sys.path:
    # Keep the script dir first (Streamlit relies on it for `utils.*` imports).
    sys.path.insert(1 if sys.path else 0, _REPO_ROOT)

from utils.state import init_session_state
from components.styles import custom_css
from components.chat import display_chat_interface
from components.sidebar import display_sidebar
from components.debug import display_debug_panel
from utils.performance import init_performance_monitoring

def main():
    """Point d'entrée principal de l'application Streamlit."""
    # Configuration de la page
    st.set_page_config(
        page_title="Interface de chat GraphRAG",
        page_icon="🤖",
        layout="wide"
    )
    
    # Initialiser l'état de session
    init_session_state()
    
    # Initialiser le monitoring des performances
    init_performance_monitoring()
    
    # CSS personnalisé
    custom_css()
    
    # Afficher la barre latérale
    display_sidebar()
    
    # Mise en page principale
    if st.session_state.debug_mode:
        # Mode debug (chat à gauche, debug à droite)
        col1, col2 = st.columns([5, 4])
        
        with col1:
            display_chat_interface()
            
        with col2:
            display_debug_panel()
    else:
        # Mode normal (chat uniquement)
        display_chat_interface()

if __name__ == "__main__":
    import shutup
    shutup.please()
    main()