# MemoryMesh: Conflict-Aware Long-Term AI Memory

MemoryMesh determines whether incoming information should **REPLACE**, **MODIFY**, **COEXIST**, or **REJECT** existing memories while tracking temporal validity, source provenance, context scope, contradictions, and downstream dependency staleness.

## Setup

### 1. Create `.env`

```bash
cp .env.example .env
```

Edit `.env` with your running MySQL credentials:

```env
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=your_mysql_password
MYSQL_DATABASE=memorymesh
```

### 2. Optional: Add a Gemini API Key

- Generate a key in Google AI Studio: https://aistudio.google.com/apikey
- Paste it into `GEMINI_API_KEY=` in `.env`.
- If `GEMINI_API_KEY` is left empty, MemoryMesh automatically uses its zero-key local NLP & rule-based contradiction engine.

### 3. Run FastAPI Backend and Streamlit Frontend

Terminal 1 (FastAPI):

```bash
source venv/bin/activate
uvicorn backend.main:app --reload --port 8000
```

Terminal 2 (Streamlit):

```bash
source venv/bin/activate
streamlit run app.py
```
