#!/bin/bash
export CURRICULUM_MODEL=google/gemma-2b-it
export JWT_SECRET=change_me_super_secret
gnome-terminal -- bash -c "cd apps/curriculum_agent && uvicorn main:app --host 0.0.0.0 --port 8001 --reload"
gnome-terminal -- bash -c "cd apps/ir_agent && uvicorn main:app --host 0.0.0.0 --port 8002 --reload"
gnome-terminal -- bash -c "cd apps/nlp_agent && uvicorn main:app --host 0.0.0.0 --port 8003 --reload"
gnome-terminal -- bash -c "cd apps/orchestrator && uvicorn main:app --host 0.0.0.0 --port 8000 --reload"
