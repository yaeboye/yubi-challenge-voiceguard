"""Audit engine: runs every detector on a call, fail-closed."""
from __future__ import annotations

import time
from typing import Sequence

from .detectors import CallView, Detector, default_detectors, opt_out_turn
from .models import AuditResult, Call
from .policy import PolicyPack
from .state import CustomerLedger


class AuditEngine:
    def __init__(self, pack: PolicyPack, detectors: Sequence[Detector] | None = None, scorer=None):
        self.pack = pack
        self.detectors = list(detectors) if detectors is not None else default_detectors()
        self.scorer = scorer  # optional ML recall net (voiceguard.ml.UtteranceScorer)
        covered = {p for d in self.detectors for p in d.policy_ids} | {"P11", "P15"}
        unknown = covered - set(pack.policies)
        if unknown:
            raise ValueError(f"detectors reference unknown policies: {sorted(unknown)}")

    def audit(self, call: Call, ledger: CustomerLedger | None = None) -> AuditResult:
        t0 = time.perf_counter_ns()
        res = AuditResult(call.call_id, call.customer_id, call.campaign, policy_version=self.pack.version)
        try:
            view = CallView.of(call)
        except Exception as e:  # pragma: no cover - normalisation is total on valid calls
            res.detector_errors.append(f"normalise: {type(e).__name__}: {e}")
            res.latency_us = (time.perf_counter_ns() - t0) // 1000
            return res

        if ledger is not None:
            try:
                res.violations.extend(ledger.pre_call(call, self.pack))
            except Exception as e:
                res.detector_errors.append(f"ledger: {type(e).__name__}: {e}")

        for det in self.detectors:
            if not any(self.pack.applies(p, call.campaign, call.direction) for p in det.policy_ids):
                continue
            try:
                found = det.detect(view, self.pack)
            except Exception as e:
                # Fail closed: a crashing check can never yield PASS.
                res.detector_errors.append(f"{det.name}: {type(e).__name__}: {e}")
                continue
            res.violations.extend(
                v for v in found if self.pack.applies(v.policy_id, call.campaign, call.direction)
            )

        if self.scorer is not None:
            try:
                res.suspicions.extend(self.scorer.suspicions(view, res))
            except Exception as e:
                res.detector_errors.append(f"ml_scorer: {type(e).__name__}: {e}")

        if ledger is not None:
            try:
                ledger.post_call(call, opt_out_turn(view, self.pack) is not None)
            except Exception as e:  # pragma: no cover
                res.detector_errors.append(f"ledger_post: {type(e).__name__}: {e}")

        res.violations.sort(key=lambda v: (v.turn, v.policy_id, v.span))
        res.latency_us = (time.perf_counter_ns() - t0) // 1000
        return res
