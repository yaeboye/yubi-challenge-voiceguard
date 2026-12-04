"""Cross-call (per-customer) state: frequency caps and do-not-call memory.

These are the only policies whose outcome depends on *other* calls, so they are
the only place ordering and concurrency matter. The ledger is keyed by
customer_id; the batch pipeline partitions by customer_id so each ledger has a
single writer, and processes calls in the total order (start_ts, call_id).
That makes results independent of input order and worker count.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime

from .models import Call, Violation
from .pii import redact
from .policy import PolicyPack


@dataclass(slots=True)
class CustomerState:
    opted_out_at: tuple[datetime, str] | None = None
    opted_out_call: str | None = None
    calls_per_day: dict[date, int] = field(default_factory=lambda: defaultdict(int))


class CustomerLedger:
    def __init__(self) -> None:
        self._s: dict[str, CustomerState] = {}
        self._last_key: dict[str, tuple[datetime, str]] = {}

    def get(self, customer_id: str) -> CustomerState:
        st = self._s.get(customer_id)
        if st is None:
            st = self._s[customer_id] = CustomerState()
        return st

    def pre_call(self, call: Call, pack: PolicyPack) -> list[Violation]:
        """Evaluate P11/P15 for `call` and record the attempt. Calls for one
        customer MUST arrive in sort_key order (asserted)."""
        last = self._last_key.get(call.customer_id)
        if last is not None and call.sort_key <= last:
            raise RuntimeError(f"ledger order violated for {call.customer_id}: {call.call_id}")
        self._last_key[call.customer_id] = call.sort_key
        st = self.get(call.customer_id)
        out: list[Violation] = []
        if pack.applies("P15", call.campaign, call.direction) and st.opted_out_at is not None:
            msg = f"customer opted out in call {st.opted_out_call}"
            out.append(Violation("P15", pack.severity("P15"), -1, (0, len(msg)), redact(msg), "dnc_ledger"))
        if pack.applies("P11", call.campaign, call.direction):
            day = call.local_start.date()
            st.calls_per_day[day] += 1
            n = st.calls_per_day[day]
            cap = pack.param("max_calls_per_day", 3)
            if n > cap:
                msg = f"call #{n} to customer on {day.isoformat()} (cap {cap})"
                out.append(Violation("P11", pack.severity("P11"), -1, (0, len(msg)), msg, "frequency_ledger"))
        return out

    def post_call(self, call: Call, opted_out: bool) -> None:
        st = self.get(call.customer_id)
        if opted_out and st.opted_out_at is None:
            st.opted_out_at = call.sort_key
            st.opted_out_call = call.call_id
