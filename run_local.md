# Run Locally Without Docker

This folder is adapted for running without Docker.  
Services run separately in different terminals.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/Mac
.venv\Scripts\activate    # Windows

python -m pip install --upgrade pip
```

## Install requirements
```bash
pip install -r apps/orchestrator/requirements.txt
pip install -r apps/ir_agent/requirements.txt
pip install -r apps/nlp_agent/requirements.txt
pip install -r apps/curriculum_agent/requirements.txt
```

## Run Services

- Terminal A (Curriculum Agent, port 8001)
```bash
cd apps/curriculum_agent
uvicorn main:app --host 0.0.0.0 --port 8001 --reload
```

- Terminal B (IR Agent, port 8002)
```bash
cd apps/ir_agent
uvicorn main:app --host 0.0.0.0 --port 8002 --reload
```

- Terminal C (NLP Agent, port 8003)
```bash
cd apps/nlp_agent
uvicorn main:app --host 0.0.0.0 --port 8003 --reload
```

- Terminal D (Orchestrator, port 8000)
```bash
cd apps/orchestrator
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## JWT for Testing
Generate a JWT (with `{"sub":"demo"}` payload):

```python
from jose import jwt
print(jwt.encode({"sub":"demo"}, "change_me_super_secret", algorithm="HS256"))
```

Use it as `Authorization: Bearer <token>`.
