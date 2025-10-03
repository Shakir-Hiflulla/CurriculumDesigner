@echo off
REM Launch all services with env vars preset (Windows)
set CURRICULUM_MODEL=google/gemma-2b-it
set JWT_SECRET=change_me_super_secret
start cmd /k "cd apps\curriculum_agent && uvicorn main:app --host 0.0.0.0 --port 8001 --reload"
start cmd /k "cd apps\ir_agent && uvicorn main:app --host 0.0.0.0 --port 8002 --reload"
start cmd /k "cd apps\nlp_agent && uvicorn main:app --host 0.0.0.0 --port 8003 --reload"
start cmd /k "cd apps\orchestrator && uvicorn main:app --host 0.0.0.0 --port 8000 --reload"
