from fastapi import FastAPI, Depends, HTTPException, Security
from pydantic import BaseModel
import os, time
import httpx
from jose import jwt, JWTError
from typing import Dict, Any
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from datetime import datetime, timedelta

JWT_SECRET = os.getenv("JWT_SECRET", "change_me")
JWT_ALG = os.getenv("JWT_ALG", "HS256")
CURR_BASE = os.getenv("ORCH_CURRICULUM_BASE", "http://localhost:8001")
IR_BASE   = os.getenv("ORCH_IR_BASE", "http://localhost:8002")
NLP_BASE  = os.getenv("ORCH_NLP_BASE", "http://localhost:8003")

# --- Stub Mode ---
STUB_MODE = os.getenv("STUB_MODE", "0") == "1"

# --- Simple rate limiter (per-process, per-subject) ---
BUCKETS: Dict[str, Dict[str, Any]] = {}
RATE = 60  # tokens
REFILL = 60  # per minute

app = FastAPI(title="Orchestrator Agent")

class DesignReq(BaseModel):
    course_title: str
    level: str = "Beginner"
    top_k: int = 5

class AuthUser(BaseModel):
    sub: str

# ---- Swagger/OpenAPI bearer auth scheme ----
bearer_scheme = HTTPBearer(auto_error=True)

def verify_jwt(credentials: HTTPAuthorizationCredentials = Security(bearer_scheme)) -> AuthUser:
    token = credentials.credentials
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALG])
        sub = payload.get("sub")
        if not sub:
            raise HTTPException(401, "Invalid token: no sub")
        return AuthUser(sub=sub)
    except JWTError:
        raise HTTPException(401, "Invalid token")

def rate_limit(user: AuthUser):
    now = time.time()
    b = BUCKETS.get(user.sub)
    if not b:
        BUCKETS[user.sub] = {"tokens": RATE, "ts": now}
        return
    # refill
    elapsed = now - b["ts"]
    refill = (elapsed / 60.0) * REFILL
    b["tokens"] = min(RATE, b["tokens"] + refill)
    b["ts"] = now
    if b["tokens"] < 1:
        raise HTTPException(429, "Rate limit exceeded")
    b["tokens"] -= 1

# --- Token endpoint (30-day expiry) ---
@app.post("/token")
def generate_token(username: str = "demo-user"):
    expire = datetime.utcnow() + timedelta(days=30)
    claims = {"sub": username, "exp": expire}
    token = jwt.encode(claims, JWT_SECRET, algorithm=JWT_ALG)
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_at": expire.isoformat()
    }

# --- Helper endpoint to debug tokens ---
@app.get("/whoami")
def whoami(user: AuthUser = Depends(verify_jwt)):
    return {"sub": user.sub}

# --- Main orchestrator endpoint ---
@app.post("/design_course")
async def design_course(req: DesignReq, user: AuthUser = Depends(verify_jwt)):
    rate_limit(user)
    title = req.course_title.strip()
    if len(title) > 200:
        raise HTTPException(400, "course_title too long")

    # 🔹 Stub mode: return fake data without hitting other services
    if STUB_MODE:
        return {
            "course_title": title,
            "level": req.level,
            "grounding_summary": "stub redacted",
            "citations": [{"text": "stub"}],
            "outcomes": ["Outcome 1", "Outcome 2"],
            "modules": ["Module 1", "Module 2"],
            "assessments": ["Assessment 1", "Assessment 2"],
            "trace": {"user": user.sub, "title": title, "steps": ["stub"]},
        }

    # --- Real flow with external services ---
    trace = {"user": user.sub, "title": title, "steps": []}

    async with httpx.AsyncClient(timeout=60.0) as client:
        # 1) IR
        ir_payload = {"query": title, "k": req.top_k}
        r = await client.post(f"{IR_BASE}/search", json=ir_payload)
        r.raise_for_status()
        ir = r.json()
        trace["steps"].append({"ir_results": ir})

        # 2) Summarize
        joined = "\n\n".join([x.get("text", "") for x in ir.get("results", [])])[:4000]
        sum_payload = {"text": joined, "max_words": 200}
        r = await client.post(f"{NLP_BASE}/summarize", json=sum_payload)
        r.raise_for_status()
        summary = r.json().get("summary", "")
        trace["steps"].append({"summary": summary})

        # 3) Redact
        r = await client.post(f"{NLP_BASE}/ner_redact", json={"text": summary})
        r.raise_for_status()
        redacted = r.json().get("redacted", summary)
        trace["steps"].append({"redacted_summary": redacted})

        # 4) Curriculum
        payload_common = {"course_title": title, "level": req.level, "grounding": redacted}

        r = await client.post(f"{CURR_BASE}/outcomes", json=payload_common)
        r.raise_for_status()
        outcomes = r.json().get("outcomes")
        trace["steps"].append({"outcomes": outcomes})

        r = await client.post(f"{CURR_BASE}/modules", json={**payload_common, "learning_outcomes": outcomes})
        r.raise_for_status()
        modules_resp = r.json().get("modules")

        # ✅ Normalize modules for assessments
        if isinstance(modules_resp, dict):
            modules_payload = modules_resp
        elif isinstance(modules_resp, list):
            modules_payload = modules_resp
        else:
            modules_payload = {"Module": "Unknown", "Description": str(modules_resp)}

        trace["steps"].append({"modules": modules_payload})

        r = await client.post(f"{CURR_BASE}/assessments", json={**payload_common, "modules": modules_payload})
        r.raise_for_status()
        assessments = r.json().get("assessments")
        trace["steps"].append({"assessments": assessments})

    return {
        "course_title": title,
        "level": req.level,
        "grounding_summary": redacted,
        "citations": ir.get("results", []),
        "outcomes": outcomes,
        "modules": modules_payload,  # ✅ use normalized payload
        "assessments": assessments,
        "trace": trace,
    }
