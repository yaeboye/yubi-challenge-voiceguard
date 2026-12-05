"""Optional GPU recall net: a fine-tuned multilingual transformer (MuRIL) with the
same interface as ml.UtteranceScorer, so rules, the verdict lattice and every
invariant are unchanged; only the source of ML suspicions differs.

Not part of the default image or `make run`: torch + model weights are ~3.5 GB
and graders may have no GPU. Train and evaluate with experiments/transformer/.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .detectors.base import CallView
from .models import AuditResult

LABELS = ("P02", "P03", "P04", "P09")


class TransformerScorer:
    def __init__(self, model_dir: str | Path, device: str | None = None, max_len: int = 96, batch_size: int = 128):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "voiceguard.json").read_text(encoding="utf-8"))
        self.labels = tuple(meta["labels"])
        self.thresholds = {k: float(v) for k, v in meta["thresholds"].items()}
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.encoder = AutoModel.from_pretrained(model_dir).to(self.device).eval()
        state = torch.load(model_dir / "head.pt", map_location=self.device, weights_only=True)
        hidden = self.encoder.config.hidden_size
        self.norm = torch.nn.LayerNorm(hidden).to(self.device)
        self.head = torch.nn.Linear(hidden, len(self.labels)).to(self.device)
        self.norm.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("norm.")})
        self.head.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("out.")})
        self.norm.eval()
        self.head.eval()
        self.max_len, self.batch_size = max_len, batch_size
        self._cache: dict[str, dict[str, float]] = {}

    def _forward(self, texts: list[str]) -> list[dict[str, float]]:
        torch = self.torch
        out: list[dict[str, float]] = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
            for i in range(0, len(texts), self.batch_size):
                enc = self.tok(texts[i: i + self.batch_size], truncation=True, max_length=self.max_len,
                               padding=True, return_tensors="pt").to(self.device)
                hs = self.encoder(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).to(hs.dtype)
                pooled = (hs * m).sum(1) / m.sum(1).clamp(min=1.0)  # mean pooling, as in training
                logits = self.head(self.norm(pooled.float())).float().cpu().tolist()
                out.extend({lab: round(v, 4) for lab, v in zip(self.labels, row)} for row in logits)
        return out

    def prime(self, texts: list[str]) -> None:
        """Score many texts in large GPU batches up front (dedup + cache)."""
        todo = sorted({t for t in texts if t not in self._cache})
        for t, s in zip(todo, self._forward(todo)):
            self._cache[t] = s

    def score_texts(self, texts: list[str]) -> list[dict[str, float]]:
        self.prime(texts)
        return [self._cache[t] for t in texts]

    def suspicions(self, view: CallView, res: AuditResult) -> list[dict[str, Any]]:
        idx = view.agent_turns()
        if not idx:
            return []
        confirmed = {v.policy_id for v in res.violations}
        out = []
        for i, scores in zip(idx, self.score_texts([view.turns[i].lex for i in idx])):
            for pid, s in scores.items():
                if s >= self.thresholds[pid] and pid not in confirmed:
                    out.append({"policy": pid, "turn": i, "score": round(s, 3), "source": "transformer"})
        return out
