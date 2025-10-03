from fastapi import FastAPI, Request, Depends, HTTPException, status, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader, HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field, ConfigDict, field_validator
from typing import Any, Dict, List
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import os, json, re, time, hmac, hashlib, base64

MODEL_NAME = os.getenv("CURRICULUM_MODEL", "google/gemma-2b-it")

app = FastAPI(title="Curriculum Agent")

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
mdl = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
gen = pipeline(
    "text-generation",
    model=mdl,
    tokenizer=tok,
    # Keep defaults lean; we override per-endpoint if needed
    max_new_tokens=400,
    temperature=0.7,
    do_sample=True,
    return_full_text=False,
)

# ---------------------------
# Security (API Key for Swagger Authorize)
# ---------------------------

API_KEY_NAME = "X-API-Key"
API_KEY_ENV = "CURRICULUM_API_KEY"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

def get_api_key(api_key: str = Depends(api_key_header)):
    expected = os.getenv(API_KEY_ENV)
    if not expected:
        # No key set on server -> allow all (dev mode)
        return None
    if api_key == expected:
        return api_key
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing API key")

# ---------------------------
# NEW: JWT utilities (generation + verification)
# ---------------------------

JWT_SECRET_ENV = "CURRICULUM_JWT_SECRET"
JWT_DEFAULT_SECRET = "dev-jwt-secret-CHANGE-ME"
JWT_ALG = "HS256"
bearer_scheme = HTTPBearer(auto_error=False)

def _now_ts() -> int:
    return int(time.time())

def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")

def _b64url_dec(s: str) -> bytes:
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode((s + pad).encode("ascii"))

def _hmac_sha256(data: bytes, secret: bytes) -> bytes:
    return hmac.new(secret, data, hashlib.sha256).digest()

def create_jwt(username: str, ttl_hours: int = 24) -> Dict[str, Any]:
    """
    Create a compact JWT (HS256) manually:
      header.payload.signature  (base64url, no padding)
    payload: { "sub": <username>, "iat": <ts>, "exp": <ts> }
    """
    iat = _now_ts()
    exp = iat + max(1, ttl_hours) * 3600

    header = {"alg": JWT_ALG, "typ": "JWT"}
    payload = {"sub": username, "iat": iat, "exp": exp}

    header_b = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")

    secret = os.getenv(JWT_SECRET_ENV, JWT_DEFAULT_SECRET).encode("utf-8")

    signing_input = _b64url(header_b) + "." + _b64url(payload_b)
    sig = _b64url(_hmac_sha256(signing_input.encode("ascii"), secret))

    token = signing_input + "." + sig
    return {"access_token": token, "token_type": "bearer", "username": username, "issued_at": iat, "expires_at": exp}

def verify_jwt(token: str) -> Dict[str, Any] | None:
    """
    Verify HS256 JWT and return payload (claims) if valid, else None.
    """
    try:
        header_b64, payload_b64, sig_b64 = token.split(".", 3)
        header = json.loads(_b64url_dec(header_b64))
        if header.get("alg") != JWT_ALG:
            return None
        payload_bytes = _b64url_dec(payload_b64)
        payload = json.loads(payload_bytes)
        secret = os.getenv(JWT_SECRET_ENV, JWT_DEFAULT_SECRET).encode("utf-8")

        signing_input = header_b64 + "." + payload_b64
        sig_expected = _hmac_sha256(signing_input.encode("ascii"), secret)
        sig_given = _b64url_dec(sig_b64)

        if not hmac.compare_digest(sig_expected, sig_given):
            return None

        now = _now_ts()
        if isinstance(payload, dict) and isinstance(payload.get("exp"), int) and now > payload["exp"]:
            return None

        return payload
    except Exception:
        return None

def get_jwt_identity(credentials: HTTPAuthorizationCredentials = Security(bearer_scheme)) -> Dict[str, Any]:
    """
    Dependency for JWT-protected routes. Raises 401 if token is invalid/missing.
    """
    if not credentials or not credentials.credentials:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing bearer token")
    claims = verify_jwt(credentials.credentials)
    if not claims:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    return {"auth": "jwt", "user": claims.get("sub", "unknown"), "claims": claims}

def get_identity_combined(
    credentials: HTTPAuthorizationCredentials = Security(bearer_scheme),
    api_key: str = Depends(api_key_header),
):
    """
    Combined identity: prefer JWT bearer; else fallback to API key.
    """
    # Try JWT first
    if credentials and credentials.credentials:
        claims = verify_jwt(credentials.credentials)
        if claims:
            return {"auth": "jwt", "user": claims.get("sub", "unknown"), "claims": claims}

    # Fallback to API key
    expected = os.getenv(API_KEY_ENV)
    if expected and api_key == expected:
        return {"auth": "api_key", "user": "env-key", "claims": None}

    # If neither configured, allow open dev mode (optional: make this strict if you prefer)
    if not os.getenv(JWT_SECRET_ENV) and not expected:
        return {"auth": "dev-open", "user": "anonymous", "claims": None}

    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized")

# Bodies for auth endpoints
class JWTCreateReq(BaseModel):
    username: str = Field(..., description="Username for the JWT 'sub' claim")
    ttl_hours: int = Field(24, ge=1, le=24*365, description="Token lifetime in hours (default 24)")

class JWTCreateResp(BaseModel):
    access_token: str
    token_type: str
    username: str
    issued_at: int
    expires_at: int

# ---------------------------
# Helpers
# ---------------------------

# --- REPLACE your current extract_json with this version ---
def extract_json(text: str):
    """
    Robustly extract the FIRST balanced JSON object or array from text.
    Returns parsed Python obj if possible, else the raw candidate string,
    else the original stripped text.
    """
    if not isinstance(text, str):
        return text

    # If fenced, prefer that first
    fenced = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1).strip()
        try:
            return json.loads(candidate)
        except Exception:
            return candidate

    s = text
    start = None
    stack = []
    in_str = False
    esc = False

    for i, ch in enumerate(s):
        if start is None:
            if ch in "{[":
                start = i
                stack = [ch]
        else:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch in "{[":
                    stack.append(ch)
                elif ch in "}]":
                    if not stack:
                        break
                    opench = stack.pop()
                    if (opench == "{" and ch != "}") or (opench == "[" and ch != "]"):
                        # mismatched braces; give up and return original
                        return text.strip()
                    if not stack:
                        candidate = s[start:i+1]
                        candidate = candidate.strip()
                        try:
                            return json.loads(candidate)
                        except Exception:
                            return candidate
    return text.strip()


def _coerce_list_of_str(value: Any) -> List[str]:
    """
    Accept:
      - list[str]
      - JSON string of list
      - newline/comma separated string
    """
    if value is None:
        return []
    if isinstance(value, list):
        return [x if isinstance(x, str) else str(x) for x in value]
    if isinstance(value, str):
        s = value.strip()
        # JSON array?
        if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
            try:
                loaded = json.loads(s)
                if isinstance(loaded, list):
                    return [x if isinstance(x, str) else str(x) for x in loaded]
            except Exception:
                pass
        # split lines/commas
        return [p.strip() for p in re.split(r"[\n,]", s) if p.strip()]
    return [str(value)]

def _coerce_modules(value: Any) -> Dict[str, Any]:
    """
    Accept:
      - dict
      - list[dict]  -> promote to {"Module 1": ..., "Module 2": ...}
      - JSON string of either dict or list
    """
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        out = {}
        for i, item in enumerate(value, start=1):
            out[f"Module {i}"] = item
        return out
    if isinstance(value, str):
        s = value.strip()
        try:
            loaded = json.loads(s)
            return _coerce_modules(loaded)
        except Exception:
            return {"Module 1": {"raw": s}}
    return {"Module 1": {"raw": value}}

# ---------- OUTPUT NORMALIZERS (UPDATED) ----------
# (Only this section added/changed; all other functions untouched.)

def _maybe_recover_array_from_string_list(lst: List[str]) -> Any:
    """
    If the model emitted a list of lines that are actually a JSON array/object broken into pieces
    (e.g., starts with ```json, [, {, etc.), try to join and parse.
    Returns parsed JSON (list/dict) on success, else None.
    """
    if not lst:
        return None
    text = "\n".join(lst)
    if any(tok in text for tok in ("```", "[", "{")):
        recovered = extract_json(text)
        if isinstance(recovered, (list, dict)):
            return recovered
    return None

def _mk_outcome_from_obj(obj: Dict[str, Any]) -> str:
    """
    Convert an object like {"verb": "Identify", "description": "..."} into a single outcome string.
    """
    verb = str(obj.get("verb", "")).strip()
    desc = str(obj.get("description", "")).strip()
    if verb and desc:
        # lower-case first letter of description to read naturally after the verb
        if desc and desc[0].isalpha():
            desc = desc[0].lower() + desc[1:]
        return f"{verb} {desc}".strip()
    return json.dumps(obj, ensure_ascii=False)

def _extract_topics_from_markdown(desc: str) -> List[str]:
    """
    Pull bullet topics from a markdown-looking description block.
    Recognizes lines that start with '-' or '*' possibly indented.
    Skips label lines like 'Topics:'.
    """
    if not isinstance(desc, str):
        return []
    bullets = []
    for line in desc.splitlines():
        m = re.match(r"\s*[*-]\s+(.*)", line.strip())
        if m:
            t = m.group(1).strip()
            if not re.match(r"(?i)topics?:\s*$", t):
                bullets.append(t)
    return bullets

def _extract_hours_from_text(text: str, default: int = 1) -> int:
    m = re.search(r"(?i)Estimated\s*Hours?\s*:\s*(\d+)", text or "")
    if m:
        try:
            return int(m.group(1))
        except Exception:
            pass
    return default

def _expand_markdown_modules_from_description(big_desc: str) -> List[Dict[str, Any]]:
    """
    If a single module blob actually contains **Module 1**, **Module 2**, **Module 3** sections,
    split them into discrete module dicts.
    """
    if not isinstance(big_desc, str) or "**Module" not in big_desc:
        return []

    pattern = re.compile(r"\*\*Module\s+(\d+)\s*:\s*([^\*\n]+)\*\*", re.IGNORECASE)
    matches = list(pattern.finditer(big_desc))
    if not matches:
        return []

    sections = []
    for idx, m in enumerate(matches):
        mod_num = int(m.group(1))
        title = m.group(2).strip()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(big_desc)
        chunk = big_desc[start:end].strip()

        desc_match = re.search(r"(?i)Description\s*:\s*(.*)", chunk)
        desc = desc_match.group(1).strip() if desc_match else chunk

        topics_block = []
        topics_label = re.search(r"(?is)Topics\s*:\s*(.*)", chunk)
        if topics_label:
            topics_block = _extract_topics_from_markdown(topics_label.group(1))
        if not topics_block:
            topics_block = _extract_topics_from_markdown(chunk)

        hours = _extract_hours_from_text(chunk, default=1)

        sections.append({
            "Title": title if title else f"Module {mod_num}",
            "Description": desc,
            "Topics": topics_block,
            "Estimated Hours": hours
        })
    return sections

def normalize_outcomes(x: Any) -> List[str]:
    """
    Always return a list[str].
    Repairs cases where the model returned a list of JSON fragments (markdown-fenced).
    Supports objects like {"verb": "...", "description": "..."} by joining into one sentence.
    """
    # Already a clean list of strings?
    if isinstance(x, list) and all(isinstance(i, str) for i in x):
        # If they look like code/JSON fragments, try to recover
        if any(("```" in i or "{" in i or "[" in i or ":" in i) for i in x):
            recovered = _maybe_recover_array_from_string_list(x)
            if isinstance(recovered, list):
                if recovered and all(isinstance(it, dict) for it in recovered):
                    return [_mk_outcome_from_obj(it) for it in recovered]
                if recovered and all(isinstance(it, str) for it in recovered):
                    return [it.strip() for it in recovered if str(it).strip()]
            # Best-effort: strip code fences and return non-empty lines
            cleaned = []
            for line in x:
                line = re.sub(r"^```json\s*$|^```\s*$|^```$", "", line.strip(), flags=re.IGNORECASE)
                if line:
                    cleaned.append(line)
            return cleaned
        return [i.strip() for i in x if str(i).strip()]

    # String -> try JSON or split
    if isinstance(x, str):
        try:
            j = json.loads(x)
            return normalize_outcomes(j)
        except Exception:
            return [p.strip() for p in re.split(r"[\n,]", x) if p.strip()]

    # List with dicts -> stringify
    if isinstance(x, list) and any(isinstance(i, dict) for i in x):
        return [_mk_outcome_from_obj(i) if isinstance(i, dict) else str(i) for i in x]

    # Dict with outcomes or verb/description
    if isinstance(x, dict):
        for k in ("outcomes", "learningOutcomes", "learning_outcomes"):
            v = x.get(k)
            if v is not None:
                return normalize_outcomes(v)
        if "verb" in x and "description" in x:
            return [_mk_outcome_from_obj(x)]
        return [json.dumps(x, ensure_ascii=False)]

    return [str(x)]

def _normalize_module_item(i: Any) -> Dict[str, Any]:
    """
    Standardize one module:
      { "Title": str, "Description": str, "Topics": [str], "Estimated Hours": int }
    Also tries to derive Topics/Hours from markdown in Description if missing.
    """
    if not isinstance(i, dict):
        return {"Title": "Module", "Description": str(i), "Topics": [], "Estimated Hours": 1}

    title = i.get("Title") or i.get("title") or i.get("name")
    desc = i.get("Description") or i.get("description") or i.get("summary") or ""

    if not title:
        words = re.findall(r"\w[\w\-']*", desc) if desc else []
        title = " ".join(words[:6]).title() if words else "Module"

    topics = i.get("Topics") or i.get("topics") or i.get("outline") or []
    if isinstance(topics, str):
        topics = _coerce_list_of_str(topics)
    elif not isinstance(topics, list):
        topics = [str(topics)]
    if not topics:
        topics = _extract_topics_from_markdown(desc)

    hours = i.get("Estimated Hours") or i.get("hours") or i.get("estimated_hours") or 1
    try:
        hours = int(hours)
    except Exception:
        hours = _extract_hours_from_text(desc, default=1)

    return {"Title": str(title), "Description": str(desc), "Topics": topics, "Estimated Hours": hours}

def normalize_modules_output(x: Any) -> Dict[str, Dict[str, Any]]:
    """
    Always return {"Module 1": {...}, "Module 2": {...}, ...}
    Repairs the case where the model dumps multiple **Module N** sections
    inside one module's Description.
    """
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except Exception:
            expanded = _expand_markdown_modules_from_description(x)
            if expanded:
                return {f"Module {idx+1}": _normalize_module_item(it) for idx, it in enumerate(expanded)}
            return {"Module 1": _normalize_module_item({"Description": x})}

    if isinstance(x, list):
        return {f"Module {idx+1}": _normalize_module_item(item) for idx, item in enumerate(x)}

    if isinstance(x, dict):
        if any(k.lower().startswith("module") for k in x.keys()):
            # If single module contains multiple sections, expand
            if len(x) == 1:
                sole = list(x.values())[0]
                if isinstance(sole, dict):
                    desc = sole.get("Description") or sole.get("description") or ""
                    expanded = _expand_markdown_modules_from_description(desc)
                    if expanded:
                        return {f"Module {idx+1}": _normalize_module_item(it) for idx, it in enumerate(expanded)}
            return {k: _normalize_module_item(v) for k, v in x.items()}

        # Otherwise treat values as list of modules
        vals = list(x.values())
        if vals and isinstance(vals[0], dict):
            first_desc = vals[0].get("Description") if isinstance(vals[0], dict) else ""
            expanded = _expand_markdown_modules_from_description(first_desc or "")
            if expanded:
                return {f"Module {idx+1}": _normalize_module_item(it) for idx, it in enumerate(expanded)}
            return {f"Module {idx+1}": _normalize_module_item(item) for idx, item in enumerate(vals)}
        return {"Module 1": _normalize_module_item(x)}

    return {"Module 1": _normalize_module_item({"Description": str(x)})}

def _stringify_question(item: Any) -> str:
    """
    Turn a question object into a readable string.
    Supports keys: question, type, options, correctAnswer.
    Fallback: stringify the whole item.
    """
    if not isinstance(item, dict):
        return str(item)
    q = item.get("question") or item.get("q") or ""
    typ = item.get("type") or item.get("kind") or ""
    opts = item.get("options") or item.get("choices") or []
    ans = item.get("correctAnswer") or item.get("answer") or None

    parts = []
    if q:
        parts.append(q.strip())
    if typ:
        parts.append(f"({typ})")
    if isinstance(opts, list) and opts:
        parts.append("Options: " + ", ".join(map(str, opts)))
    if ans:
        parts.append(f"Answer: {ans}")
    return " ".join(parts) if parts else json.dumps(item, ensure_ascii=False)

def _extract_first_array(text: str) -> List[Any] | None:
    """
    If the model returned a string blob, try to pull the first balanced JSON array from it.
    """
    if not isinstance(text, str):
        return None
    s = text
    start = None
    stack = []
    in_str = False
    esc = False
    for i, ch in enumerate(s):
        if start is None:
            if ch == "[":
                start = i
                stack = ["["]
        else:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "[":
                    stack.append("[")
                elif ch == "]":
                    if not stack:
                        break
                    stack.pop()
                    if not stack:
                        candidate = s[start:i+1].strip()
                        try:
                            arr = json.loads(candidate)
                            if isinstance(arr, list):
                                return arr
                        except Exception:
                            return None
    return None

def normalize_assessments_output(x: Any) -> List[str]:
    """
    Always return list[str]. Handles:
    - list[str|dict] -> stringify dicts to one-line questions
    - dict with 'assessments'/'questions'/'items' -> use that array
    - string -> try to extract the first array from it, or split lines
    """
    if isinstance(x, list):
        return [i if isinstance(i, str) else _stringify_question(i) for i in x]

    if isinstance(x, dict):
        for k in ("assessments", "questions", "items"):
            v = x.get(k)
            if isinstance(v, list):
                return [i if isinstance(i, str) else _stringify_question(i) for i in v]
        return [json.dumps(x, ensure_ascii=False)]

    if isinstance(x, str):
        try:
            j = json.loads(x)
            return normalize_assessments_output(j)
        except Exception:
            pass
        arr = _extract_first_array(x)
        if arr is not None:
            return [i if isinstance(i, str) else _stringify_question(i) for i in arr]
        return [p.strip() for p in re.split(r"[\n]", x) if p.strip()]

    return [str(x)]

# ---------------------------
# Models (Pydantic v2)
# ---------------------------

class Common(BaseModel):
    # Accept both "course_title" and "title"
    course_title: str = Field(alias="title")
    level: str = "Beginner"
    grounding: str = ""

    model_config = ConfigDict(
        populate_by_name=True,   # allow aliases both ways
        extra="ignore"           # ignore unexpected keys (prevents 422)
    )

class ModulesReq(Common):
    # Accept "learning_outcomes" and "outcomes"
    learning_outcomes: List[str] = Field(default_factory=list, alias="outcomes")

    @field_validator("learning_outcomes", mode="before")
    @classmethod
    def _normalize_outcomes_input(cls, v):
        return _coerce_list_of_str(v)

class AssessReq(Common):
    # Accept anything for "modules" and normalize
    modules: Dict[str, Any]

    @field_validator("modules", mode="before")
    @classmethod
    def _normalize_modules_input(cls, v):
        return _coerce_modules(v)

# ---------- Orchestrator request/response models (for Swagger clarity) ----------

class DesignReq(BaseModel):
    title: str = Field(..., description="Course title")
    level: str = Field("Beginner", description="Audience level")
    grounding: str = Field("", description="Optional context/notes")

class DesignResp(BaseModel):
    title: str
    outcomes: List[str]
    modules: Dict[str, Dict[str, Any]]
    assessments: List[str]

# ---------------------------
# Error diagnostics for 422
# ---------------------------

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    body = await request.body()
    return JSONResponse(
        status_code=422,
        content={
            "message": "Validation failed",
            "errors": exc.errors(),
            "received": body.decode("utf-8", errors="ignore"),
        },
    )

# ---------------------------
# Health
# ---------------------------

@app.get("/", tags=["health"])
def root():
    return {
        "status": "ok",
        "endpoints": [
            "/design_course",
            "/design_course_auth",
            "/outcomes",
            "/modules",
            "/assessments",
            "/auth/jwt",
            "/auth/whoami",
            "/docs",
        ],
    }

# ---------------------------
# Auth Endpoints (JWT)
# ---------------------------

@app.post("/auth/jwt", response_model=JWTCreateResp, tags=["auth"])
def auth_jwt(req: JWTCreateReq):
    """
    Generate a JWT for the given username. Set CURRICULUM_JWT_SECRET in env for production.
    Use the token in Swagger's 'Authorize' as:  Authorization: Bearer <token>
    """
    return create_jwt(req.username, req.ttl_hours)

@app.get("/auth/whoami", tags=["auth"])
def whoami(identity: Dict[str, Any] = Depends(get_identity_combined)):
    """
    Return the identity derived from either Bearer JWT or X-API-Key (JWT preferred).
    """
    return identity

# ---------------------------
# Core Routes
# ---------------------------

@app.post("/outcomes")
def outcomes(req: Common):
    prompt = f"""
You are a curriculum designer.
Course: {req.course_title}
Level: {req.level}
Grounding (summarized, redacted):
{req.grounding}

Task: Generate 5–6 clear, measurable learning outcomes using Bloom's verbs.
Return ONLY valid JSON array.
"""
    out = gen(prompt, max_new_tokens=180, do_sample=False, temperature=0.0, truncation=True)[0]["generated_text"]
    raw = extract_json(out)
    return {"outcomes": normalize_outcomes(raw)}

@app.post("/modules")
def modules(req: ModulesReq):
    prompt = f"""
You are a course planner.
Course: {req.course_title}
Learning Outcomes: {req.learning_outcomes}
Grounding: {req.grounding}

Task: Create 3 modules with Title, Description, 2–3 Topics, Estimated Hours.
Return ONLY valid JSON object keyed by "Module 1", "Module 2", "Module 3".
"""
    out = gen(prompt, max_new_tokens=240, do_sample=False, temperature=0.0, truncation=True)[0]["generated_text"]
    raw = extract_json(out)
    return {"modules": normalize_modules_output(raw)}

@app.post("/assessments")
def assessments(req: AssessReq):
    prompt = f"""
You are an assessment designer.
Course: {req.course_title}
Modules: {req.modules}
Grounding: {req.grounding}

Task: Create EXACTLY 5 questions. 
Return ONLY a JSON array of 5 strings (one-line each; no embedded JSON or fields).
Example:
[
  "Q1 ...?",
  "Q2 ...?",
  "Q3 ...?",
  "Q4 ...?",
  "Q5 ...?"
]
"""
    out = gen(prompt, max_new_tokens=180, do_sample=False, temperature=0.0, truncation=True)[0]["generated_text"]
    raw = extract_json(out)
    return {"assessments": normalize_assessments_output(raw)}

# ---------------------------
# Orchestrators
# ---------------------------

@app.post("/design_course", response_model=DesignResp, tags=["orchestrator"], dependencies=[Depends(get_api_key)])
def design_course(req: DesignReq):
    # 1) Outcomes
    outcomes_prompt = f"""
You are a curriculum designer.
Course: {req.title}
Level: {req.level}
Grounding (summarized, redacted):
{req.grounding}

Task: Generate 5–6 clear, measurable learning outcomes using Bloom's verbs.
Return ONLY valid JSON array.
"""
    outcomes_text = gen(outcomes_prompt, max_new_tokens=180, do_sample=False, temperature=0.0, truncation=True)[0]["generated_text"]
    outcomes_raw = extract_json(outcomes_text)
    outcomes_list = normalize_outcomes(outcomes_raw)

    # 2) Modules
    modules_prompt = f"""
You are a course planner.
Course: {req.title}
Learning Outcomes: {outcomes_list}
Grounding: {req.grounding}

Task: Create 3 modules with Title, Description, 2–3 Topics, Estimated Hours.
Return ONLY valid JSON object keyed by "Module 1", "Module 2", "Module 3".
"""
    modules_text = gen(modules_prompt, max_new_tokens=240, do_sample=False, temperature=0.0, truncation=True)[0]["generated_text"]
    modules_raw = extract_json(modules_text)
    modules_dict = normalize_modules_output(modules_raw)

    # 3) Assessments
    assessments_prompt = f"""
You are an assessment designer.
Course: {req.title}
Modules: {modules_dict}
Grounding: {req.grounding}

Task: Create EXACTLY 5 questions. 
Return ONLY a JSON array of 5 strings (one-line each; no embedded JSON or fields).
"""
    assessments_text = gen(assessments_prompt, max_new_tokens=180, do_sample=False, temperature=0.0, truncation=True)[0]["generated_text"]
    assessments_raw = extract_json(assessments_text)
    assessments_list = normalize_assessments_output(assessments_raw)

    return {
        "title": req.title,
        "outcomes": outcomes_list,
        "modules": modules_dict,
        "assessments": assessments_list,
    }

@app.post("/design_course_auth", response_model=DesignResp, tags=["orchestrator"], dependencies=[Depends(get_identity_combined)])
def design_course_auth(req: DesignReq):
    """
    Same as /design_course but accepts EITHER Bearer JWT or X-API-Key (JWT preferred).
    """
    # 1) Outcomes
    outcomes_prompt = f"""
You are a curriculum designer.
Course: {req.title}
Level: {req.level}
Grounding (summarized, redacted):
{req.grounding}

Task: Generate 5–6 clear, measurable learning outcomes using Bloom's verbs.
Return ONLY valid JSON array.
"""
    outcomes_text = gen(outcomes_prompt, max_new_tokens=180, do_sample=False, temperature=0.0, truncation=True)[0]["generated_text"]
    outcomes_raw = extract_json(outcomes_text)
    outcomes_list = normalize_outcomes(outcomes_raw)

    # 2) Modules
    modules_prompt = f"""
You are a course planner.
Course: {req.title}
Learning Outcomes: {outcomes_list}
Grounding: {req.grounding}

Task: Create 3 modules with Title, Description, 2–3 Topics, Estimated Hours.
Return ONLY valid JSON object keyed by "Module 1", "Module 2", "Module 3".
"""
    modules_text = gen(modules_prompt, max_new_tokens=240, do_sample=False, temperature=0.0, truncation=True)[0]["generated_text"]
    modules_raw = extract_json(modules_text)
    modules_dict = normalize_modules_output(modules_raw)

    # 3) Assessments
    assessments_prompt = f"""
You are an assessment designer.
Course: {req.title}
Modules: {modules_dict}
Grounding: {req.grounding}

Task: Create EXACTLY 5 questions. 
Return ONLY a JSON array of 5 strings (one-line each; no embedded JSON or fields).
"""
    assessments_text = gen(assessments_prompt, max_new_tokens=180, do_sample=False, temperature=0.0, truncation=True)[0]["generated_text"]
    assessments_raw = extract_json(assessments_text)
    assessments_list = normalize_assessments_output(assessments_raw)

    return {
        "title": req.title,
        "outcomes": outcomes_list,
        "modules": modules_dict,
        "assessments": assessments_list,
    }
