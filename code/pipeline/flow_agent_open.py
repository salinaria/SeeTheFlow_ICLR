#!/usr/bin/env python3
"""Exact / Ollama open-model entrypoint for SeeTheFlow Prior-Q.

Forces Ollama backend (LocalForward 11435 → Exact 11434) then runs the shared
``flow_agent`` CLI. Prefer ``Codes/iclr/run_exact_rwa.sh`` for batch RWA runs.
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

os.environ.setdefault("STF_VLM_BACKEND", "ollama")
os.environ.setdefault("STF_OLLAMA_URL", "http://127.0.0.1:11435")
os.environ.setdefault("STF_OLLAMA_MODEL", "gemma3:27b")
os.environ.setdefault("STF_OPEN_POLICY", "1")
os.environ.setdefault("COST_DETAIL", "low")
os.environ.setdefault("COST_MAX_DIM", "1600")
os.environ.setdefault("COST_MAX_TOKENS", "4096")

HERE = Path(__file__).resolve().parent
if "--model-name" not in sys.argv:
    sys.argv.extend(["--model-name", "Exact-Gemma3-27B"])
if "--model" not in sys.argv:
    sys.argv.extend(["--model", os.environ["STF_OLLAMA_MODEL"]])

# Execute shared agent as __main__ so its CLI entrypoint runs unchanged.
sys.path.insert(0, str(HERE))
runpy.run_path(str(HERE / "flow_agent.py"), run_name="__main__")
