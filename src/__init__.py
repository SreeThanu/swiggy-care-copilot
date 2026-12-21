"""Swiggy Care Copilot: refund risk, ticket triage and policy answers."""
import os

# XGBoost and PyTorch each ship their own OpenMP runtime. When both run
# multi-threaded in one process (the Part D checks, the Part E agent, the
# Part F API) the two runtimes crash or deadlock on macOS. One OpenMP thread
# avoids that and keeps results identical run to run. It must be set before
# either library loads, which is why it lives here: this file runs before any
# src module. setdefault keeps a value the user sets on purpose.
os.environ.setdefault("OMP_NUM_THREADS", "1")
