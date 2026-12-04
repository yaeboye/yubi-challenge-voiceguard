"""Call-metadata policies that need no cross-call state."""
from __future__ import annotations

from datetime import time

from ..models import Violation
from ..policy import PolicyPack
from .base import CallView, violation


class CallingHoursDetector:
    """P06 - outbound call started outside [start, end) in the customer's
    local time. Half-open interval: 19:00:00 is already outside."""

    name = "calling_hours"
    policy_ids = ("P06",)

    def detect(self, view: CallView, pack: PolicyPack) -> list[Violation]:
        start = time(pack.param("calling_hours_start", 8))
        end_h = pack.param("calling_hours_end", 19)
        local = view.call.local_start
        lt = local.timetz().replace(tzinfo=None)
        inside = start <= lt and (end_h == 24 or lt < time(end_h))
        if inside:
            return []
        msg = f"call started {local.strftime('%Y-%m-%d %H:%M:%S %z')} local"
        return [violation(pack, "P06", self.name, -1, msg, (0, len(msg)))]
