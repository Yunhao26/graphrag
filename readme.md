# GraphRAG Agent — Guide de démarrage

Ce document décrit uniquement **la configuration de l’environnement** et **la procédure de démarrage** (backend + frontend).

## Prérequis

- Python **3.11+** (recommandé : 3.11)
- Windows 10/11 (PowerShell)
- (Optionnel) Neo4j si vous utilisez la base de connaissances/graphes

## Configuration de l’environnement

### 1) Créer et activer un environnement virtuel

Depuis la racine du projet :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2) Installer les dépendances

```powershell
pip install -r requirements.txt
```

## Variables d’environnement

Le backend lit des variables depuis `.env`.

```powershell
copy .env.example .env
```

Ensuite, éditez `.env` et renseignez au minimum :
- vos clés LLM (ex. OpenAI) si utilisées
- la configuration Neo4j (URI / user / password) si utilisée

## Démarrer le projet

Ouvrez **deux terminaux** (PowerShell) à la racine du dépôt.

### A) Démarrer le backend (FastAPI / Uvicorn)

Sous Windows, l’import `routers` (dans `server/`) peut nécessiter un `PYTHONPATH` incluant `server/` et la racine.

```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH="$PWD\server;$PWD"
python -m uvicorn server.main:app --reload --host 127.0.0.1 --port 8002
```

Backend :
- URL : `http://127.0.0.1:8002`
- Docs : `http://127.0.0.1:8002/docs`

### B) Démarrer le frontend (Streamlit)

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run frontend\app.py --server.address 127.0.0.1 --server.port 8501
```

Frontend :
- URL : `http://127.0.0.1:8501`

## Dépannage rapide

- Si le backend échoue avec `No module named 'routers'` ou `No module named 'graphrag_agent'`, relancez le backend avec la ligne :

```powershell
$env:PYTHONPATH="$PWD\server;$PWD"
```

- Si un port est déjà utilisé, changez `--port 8002` (backend) ou `--server.port 8501` (frontend).

