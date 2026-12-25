"""Paths of the two small models of this guide, and a quiet console."""
import os, pathlib, warnings
os.environ.setdefault("HF_HUB_OFFLINE", "1"); warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent
DEPOT, BASE = str(HERE / "depot"), str(HERE / "depot-base")          # answers questions / plain text only
from transformers import logging as _l; _l.set_verbosity_error(); _l.disable_progress_bar()
