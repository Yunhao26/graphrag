import os
import sys

import uvicorn
from fastapi import FastAPI
from routers import api_router
from server_config.database import get_db_manager
from server_config.settings import UVICORN_CONFIG
from services.agent_service import agent_manager

# 修复：如果 .env 残留 GRAPHRAG_DISABLE_NEO4J=1，会导致后端 driver 为 None，
# 从而在查询时触发 `'NoneType' object has no attribute execute_query'`。
# 后端默认应启用 Neo4j；如需显式禁用，请在运行命令中自行设置该环境变量。
if (os.getenv("GRAPHRAG_DISABLE_NEO4J") or "").strip().lower() in {"1", "true", "yes", "y", "on"}:
    os.environ["GRAPHRAG_DISABLE_NEO4J"] = "0"

# Ensure both `server/` and repo root are importable across entrypoints:
# - `python server/main.py`
# - `python -m uvicorn server.main:app`
_SERVER_DIR = os.path.abspath(os.path.dirname(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_SERVER_DIR, os.pardir))

# Keep `server/` first so `routers` resolves locally.
if _SERVER_DIR not in sys.path:
    sys.path.insert(0, _SERVER_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(1, _REPO_ROOT)

# Initialisation de l'application FastAPI
app = FastAPI(
    title="Système de questions/réponses sur graphe de connaissances",
    description="API backend pour un système de QA basé sur un graphe de connaissances",
)

# Routes
app.include_router(api_router)

# Connexion base de données
db_manager = get_db_manager()


@app.on_event("shutdown")
def shutdown_event():
    """Nettoyer les ressources lors de l'arrêt de l'application."""
    # Fermer toutes les ressources Agent
    agent_manager.close_all()
    
    # Fermer la connexion Neo4j
    try:
        driver = db_manager.get_driver()
    except Exception:
        driver = None
    if driver:
        driver.close()
        print("Connexion Neo4j fermée")


# Démarrer le serveur
if __name__ == "__main__":
    uvicorn.run("main:app", **UVICORN_CONFIG)
