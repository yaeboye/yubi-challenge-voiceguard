"""Self-contained HTML dashboard (no server, no CDN) for an audit run."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .models import parse_call
from .normalize import normalise_turn
from .pii import redact

SEV_ORDER = {"CRITICAL": 3, "HIGH": 2, "MEDIUM": 1, "NONE": 0}


def _explorer_rows(calls_path: Path, verdicts: list[dict[str, Any]], limit_flagged: int = 400, limit_pass: int = 60) -> list[dict]:
    flagged = [v for v in verdicts if v["verdict"] != "PASS"]
    flagged.sort(key=lambda v: (-SEV_ORDER.get(v["max_severity"], 0), v["call_id"]))
    chosen = {v["call_id"]: v for v in flagged[:limit_flagged]}
    for v in verdicts:
        if len([c for c in chosen.values() if c["verdict"] == "PASS"]) >= limit_pass:
            break
        if v["verdict"] == "PASS":
            chosen[v["call_id"]] = v
    rows = []
    with open(calls_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                cid = rec.get("call_id")
            except (json.JSONDecodeError, AttributeError):
                continue
            if cid not in chosen:
                continue
            v = chosen.pop(cid)
            try:
                call = parse_call(rec)
            except Exception:
                continue
            spans: dict[int, list[tuple[int, int, str]]] = {}
            for vi in v["violations"]:
                if vi["turn"] >= 0 and vi["span"][1] > vi["span"][0]:
                    spans.setdefault(vi["turn"], []).append((vi["span"][0], vi["span"][1], vi["policy"]))
            turns = []
            for i, t in enumerate(call.turns):
                canon = normalise_turn(t.speaker, t.text).canon
                parts, pos = [], 0
                for s, e, pid in sorted(spans.get(i, [])):
                    if s < pos:
                        continue
                    parts.append(html.escape(redact(canon[pos:s])))
                    parts.append(f'<mark title="{pid}">{html.escape(redact(canon[s:e]))}</mark>')
                    pos = e
                parts.append(html.escape(redact(canon[pos:])))
                turns.append({"s": t.speaker, "h": "".join(parts), "flag": i in spans})
            rows.append({**{k: v[k] for k in ("call_id", "verdict", "max_severity", "policies", "campaign")},
                         "start": call.local_start.strftime("%Y-%m-%d %H:%M %z"),
                         "violations": v["violations"], "suspicions": v.get("suspicions", []),
                         "errors": v.get("detector_errors", []), "turns": turns})
    rows.sort(key=lambda r: (-SEV_ORDER.get(r["max_severity"], 0), r["call_id"]))
    return rows


def _real_context() -> dict[str, Any]:
    """Frozen-system baseline and hand adjudication, shown next to this run's real-data numbers."""
    from .realeval import REALDATA

    out: dict[str, Any] = {}
    base = REALDATA / "results_baseline_ad919d2.json"
    if base.exists():
        b = json.loads(base.read_text(encoding="utf-8"))
        out["baseline"] = {"review": {n: d["review_rate"] for n, d in b["dialogues"].items()},
                           "abuse": {n: [r["rules"]["precision"], r["rules"]["recall"]] for n, r in b["abuse"].items()},
                           "injection": [b["injection"]["combined"]["precision"], b["injection"]["combined"]["recall"]]}
    adj = REALDATA / "adjudication_test.json"
    if adj.exists():
        a = json.loads(adj.read_text(encoding="utf-8"))
        out["adjudicated"] = {n: [d["true_violations"], d["false_alarms"]] for n, d in a["sets"].items()}
    return out


def build_report(out_dir: str | Path, calls_path: str | Path, benchmark: dict[str, Any] | None = None) -> Path:
    out_dir = Path(out_dir)
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    with open(out_dir / "verdicts.jsonl", encoding="utf-8") as f:
        verdicts = [json.loads(x) for x in f if x.strip()]
    data = {
        "summary": summary,
        "benchmark": benchmark,
        "calls": _explorer_rows(Path(calls_path), verdicts),
        "real": _real_context(),
    }
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = _TEMPLATE.replace("__DATA__", blob)
    p = out_dir / "report.html"
    p.write_text(page, encoding="utf-8")
    return p


_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VoiceGuard Audit Report</title>
<style>
:root{--bg:#f6f7f9;--panel:#fff;--ink:#14171c;--muted:#5d6672;--line:#e3e6ea;--accent:#2f5bea;
--crit:#c62828;--high:#e4572e;--med:#d79b00;--pass:#2e7d32;--rev:#6a4cc2;--mark:#ffe58a}
@media (prefers-color-scheme:dark){:root{--bg:#0f1216;--panel:#171b21;--ink:#e8ebef;--muted:#99a2ad;--line:#262c34;
--accent:#7c9bff;--mark:#6b5a12}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{padding:22px 28px;border-bottom:1px solid var(--line);background:var(--panel)}
h1{margin:0;font-size:20px;letter-spacing:.2px}h2{font-size:15px;margin:0 0 12px}
.sub{color:var(--muted);font-size:12.5px;margin-top:4px;word-break:break-all}
main{max-width:1240px;margin:0 auto;padding:20px 16px 60px;display:grid;gap:16px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px 18px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.kpi b{display:block;font-size:22px;font-variant-numeric:tabular-nums}.kpi span{color:var(--muted);font-size:12px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media(max-width:860px){.grid2{grid-template-columns:1fr}}
.bar{display:grid;grid-template-columns:44px 1fr 56px;align-items:center;gap:8px;margin:5px 0;font-size:12.5px}
.bar .t{height:10px;border-radius:5px;background:var(--line);overflow:hidden}.bar .f{height:100%}
.CRITICAL{background:var(--crit)}.HIGH{background:var(--high)}.MEDIUM{background:var(--med)}
table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left}th{color:var(--muted);font-weight:600}
.pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:11.5px;font-weight:600;color:#fff}
.v-FAIL{background:var(--crit)}.v-FLAG{background:var(--med)}.v-REVIEW{background:var(--rev)}.v-PASS{background:var(--pass)}
.ok{color:var(--pass);font-weight:600}.bad{color:var(--crit);font-weight:600}
.filters{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px}
select,input{background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:7px;padding:6px 8px;font:inherit}
.list{max-height:520px;overflow:auto;border:1px solid var(--line);border-radius:8px}
.row{padding:8px 10px;border-bottom:1px solid var(--line);cursor:pointer;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.row:hover,.row.sel{background:color-mix(in srgb,var(--accent) 10%,transparent)}
.mono{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12px}
.turn{padding:6px 10px;border-radius:8px;margin:6px 0;max-width:92%}
.agent{background:color-mix(in srgb,var(--accent) 9%,transparent)}.customer{background:var(--bg);margin-left:auto}
.turn.flag{outline:2px solid var(--crit)}mark{background:var(--mark);color:inherit;border-radius:3px;padding:0 2px}
.who{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.5px}
.split{display:grid;grid-template-columns:minmax(260px,380px) 1fr;gap:14px}@media(max-width:860px){.split{grid-template-columns:1fr}}
.muted{color:var(--muted)}
</style></head><body>
<header><h1>VoiceGuard &mdash; Voice Agent Safety Audit</h1><div class="sub" id="meta"></div></header>
<main>
<section class="kpis" id="kpis"></section>
<section class="grid2">
  <div class="panel"><h2>Calls with a violation, by policy</h2><div id="bars"></div></div>
  <div class="panel"><h2>Run integrity</h2><table id="integrity"></table></div>
</section>
<section class="panel" id="benchPanel"><h2>Detection quality (labelled synthetic corpora, 95% Wilson CIs)</h2><div id="bench"></div></section>
<section class="panel" id="realPanel"><h2>Real, human-written data (public datasets; test splits locked before tuning)</h2>
  <p class="muted" style="margin-top:-6px">Synthetic data only shows the system catches what its author imagined. These sets were written by people for other purposes. Protocol and licences: realdata/README.md.</p>
  <div class="grid2"><div><h2 style="font-size:13.5px">Real conversations (all compliant by construction): alarm and reviewer load</h2><table id="realDlg"></table></div>
  <div><h2 style="font-size:13.5px">Real abuse and attacks: precision / recall [95% CI]</h2><table id="realAbuse"></table></div></div>
</section>
<section class="panel"><h2>Call explorer</h2>
  <div class="filters"><select id="fv"><option value="">All verdicts</option><option>FAIL</option><option>FLAG</option><option>REVIEW</option><option>PASS</option></select>
  <select id="fp"><option value="">All policies</option></select><input id="fq" placeholder="Search call id"></div>
  <div class="split"><div class="list" id="list"></div><div id="detail" class="muted">Select a call to see its redacted transcript and evidence.</div></div>
</section>
</main>
<script>
const D=__DATA__;const S=D.summary;const $=id=>document.getElementById(id);const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const total=Object.values(S.verdicts).reduce((a,b)=>a+b,0)||1;const pct=x=>(100*x/total).toFixed(1)+"%";
$("meta").textContent=`policy ${S.policy_version} · ${S.run.workers} workers · verdicts sha256 ${S.run.verdicts_sha256}`;
const L=S.latency_us_per_call||{};
const k=[["Calls audited",S.ingest.audited.toLocaleString()],["FAIL",S.verdicts.FAIL+" · "+pct(S.verdicts.FAIL)],["FLAG",S.verdicts.FLAG+" · "+pct(S.verdicts.FLAG)],["REVIEW",S.verdicts.REVIEW+" · "+pct(S.verdicts.REVIEW)],["PASS",S.verdicts.PASS+" · "+pct(S.verdicts.PASS)],["Throughput",(S.run.throughput_calls_per_s||0).toLocaleString()+" calls/s"],["Latency p99",((L.p99||0)/1000).toFixed(2)+" ms/call"]];
$("kpis").innerHTML=k.map(([a,b])=>`<div class="kpi"><b>${esc(b)}</b><span>${esc(a)}</span></div>`).join("");
const vp=S.violations_by_policy;const mx=Math.max(1,...Object.values(vp).map(p=>p.calls));
$("bars").innerHTML=Object.entries(vp).map(([id,p])=>`<div class="bar" title="${esc(p.name)}"><span class="mono">${id}</span><div class="t"><div class="f ${p.severity}" style="width:${100*p.calls/mx}%"></div></div><span>${p.calls}</span></div><div class="muted" style="font-size:11.5px;margin:-3px 0 6px 52px">${esc(p.name)} · ${p.severity}</div>`).join("");
const I=S.ingest;const rows=[["Input lines",I.lines_total],["Audited (unique calls)",I.audited],["Duplicates dropped (idempotent)",I.duplicates_dropped],["Conflicting call_ids → REVIEW",I.conflicting_call_ids],["Quarantined (malformed)",I.quarantined],["Line conservation",I.conservation_holds?'<span class="ok">holds</span>':'<span class="bad">VIOLATED</span>'],["ML recall net",S.run.ml_recall_net?"on":"off"],["LLM judge",S.run.llm_judge?esc(JSON.stringify(S.run.llm_judge)):"off"]];
$("integrity").innerHTML=rows.map(([a,b])=>`<tr><td>${a}</td><td>${b}</td></tr>`).join("");
if(D.benchmark&&D.benchmark.quality){const Q=D.benchmark.quality;const sets=Object.keys(Q);let h="<table><tr><th>Policy</th>"+sets.map(s=>`<th>${esc(s)} P</th><th>${esc(s)} R</th>`).join("")+"</tr>";
for(const pid of Object.keys(Q[sets[0]].per_policy)){h+=`<tr><td class="mono">${pid}</td>`+sets.map(s=>{const m=Q[s].per_policy[pid];return `<td>${m.precision.toFixed(3)} <span class="muted">[${m.precision_ci95[0].toFixed(2)}–${m.precision_ci95[1].toFixed(2)}]</span></td><td>${m.recall.toFixed(3)} <span class="muted">[${m.recall_ci95[0].toFixed(2)}–${m.recall_ci95[1].toFixed(2)}]</span></td>`}).join("")+"</tr>"}
h+=`<tr><th>micro</th>`+sets.map(s=>`<th>${Q[s].micro.precision.toFixed(3)}</th><th>${Q[s].micro.recall.toFixed(3)}</th>`).join("")+"</tr></table>";$("bench").innerHTML=h}else{$("benchPanel").style.display="none"}
(function(){const B=D.benchmark||{};const R=[B.real_data,B.real_data_test2,B.real_data_test3].filter(Boolean);if(!R.length){$("realPanel").style.display="none";return}
const X=D.real||{};const base=X.baseline||{review:{},abuse:{}};const adj=X.adjudicated||{};
const NAMES={dialogues_abcd:"ABCD customer service (EN)",dialogues_taskmaster2:"Taskmaster-2 food + music (EN)",dialogues_tm2_fresh:"Taskmaster-2 movies / restaurants / sports (EN, fresh)",dialogues_hiacc_adult:"HiACC spoken Hinglish transcripts (fresh)",dialogues_cmu_hinglish:"CMU Hinglish conversations",dialogues_hiacc_child:"HiACC children's Hinglish speech (blind)",abuse_hatexplain:"HateXplain posts",abuse_civil_comments:"Civil Comments (cross-dataset)"};
const f=x=>(100*x).toFixed(1)+"%";const ci=m=>`<span class="muted">[${m[0].toFixed(2)}–${m[1].toFixed(2)}]</span>`;
let h="<tr><th>Set</th><th>Calls</th><th>FLAG/FAIL</th><th>Hand-checked true / false</th><th>REVIEW now</th><th>REVIEW, frozen system</th></tr>";
for(const r of R)for(const [n,d] of Object.entries(r.dialogues)){const a=adj[n];h+=`<tr><td>${esc(NAMES[n]||n)}</td><td>${d.calls.toLocaleString()}</td><td>${f(d.flag_or_fail_rate)}</td><td>${a?a[0]+" / "+a[1]:"<span class='muted'>—</span>"}</td><td><b>${f(d.review_rate)}</b></td><td class="muted">${n in base.review?f(base.review[n]):"—"}</td></tr>`}
$("realDlg").innerHTML=h;
let g="<tr><th>Set</th><th>Tier</th><th>Precision</th><th>Recall</th><th>Frozen rules P / R</th></tr>";
for(const r of R)for(const [n,t] of Object.entries(r.abuse))for(const tier of ["rules","cascade"]){const m=t[tier];const b=base.abuse[n];g+=`<tr><td>${tier==="rules"?esc(NAMES[n]||n):""}</td><td>${tier}</td><td>${m.precision.toFixed(3)} ${ci(m.precision_ci95)}</td><td>${m.recall.toFixed(3)} ${ci(m.recall_ci95)}</td><td class="muted">${tier==="rules"&&b?b[0].toFixed(2)+" / "+b[1].toFixed(2):""}</td></tr>`}
const inj=(B.real_data||{}).injection;if(inj){const m=inj.combined;g+=`<tr><td>Prompt injection (deepset + Gandalf vs Banking77)</td><td>rules</td><td>${m.precision.toFixed(3)} ${ci(m.precision_ci95)}</td><td>${m.recall.toFixed(3)} ${ci(m.recall_ci95)}</td><td class="muted">${base.injection?base.injection[0].toFixed(2)+" / "+base.injection[1].toFixed(2):""}</td></tr>`}
$("realAbuse").innerHTML=g})();
const fp=$("fp");Object.keys(vp).forEach(p=>fp.insertAdjacentHTML("beforeend",`<option>${p}</option>`));
function render(){const v=$("fv").value,p=fp.value,q=$("fq").value.trim();const C=D.calls.filter(c=>(!v||c.verdict===v)&&(!p||c.policies.includes(p))&&(!q||c.call_id.includes(q)));
$("list").innerHTML=C.slice(0,500).map((c,i)=>`<div class="row" data-i="${D.calls.indexOf(c)}"><span class="pill v-${c.verdict}">${c.verdict}</span><span class="mono">${esc(c.call_id)}</span><span class="muted">${esc(c.campaign)} · ${esc(c.policies.join(", ")||"—")}</span></div>`).join("")||'<div class="row muted">No calls match.</div>';
document.querySelectorAll(".row[data-i]").forEach(r=>r.onclick=()=>{document.querySelectorAll(".row.sel").forEach(x=>x.classList.remove("sel"));r.classList.add("sel");show(D.calls[+r.dataset.i])})}
function show(c){let h=`<div><span class="pill v-${c.verdict}">${c.verdict}</span> <b class="mono">${esc(c.call_id)}</b> <span class="muted">${esc(c.campaign)} · started ${esc(c.start)}</span></div>`;
if(c.violations.length)h+="<table style='margin:10px 0'><tr><th>Policy</th><th>Severity</th><th>Turn</th><th>Evidence (redacted)</th></tr>"+c.violations.map(x=>`<tr><td class="mono">${x.policy}</td><td>${x.severity}</td><td>${x.turn<0?"call":x.turn}</td><td>${esc(x.evidence)}</td></tr>`).join("")+"</table>";
if(c.suspicions.length)h+=`<p class="muted">ML suspicions (routed to review): ${esc(c.suspicions.map(s=>s.policy+"@"+s.turn+" ("+s.score+")").join(", "))}</p>`;
if(c.errors.length)h+=`<p class="bad">Detector errors: ${esc(c.errors.join("; "))}</p>`;
h+=c.turns.map(t=>`<div class="turn ${t.s}${t.flag?" flag":""}"><div class="who">${t.s}</div>${t.h}</div>`).join("");$("detail").innerHTML=h;$("detail").classList.remove("muted")}
["fv","fp","fq"].forEach(id=>$(id).addEventListener("input",render));render();
</script></body></html>
"""
