"""Stage 6: closed-loop tracking. Recommendations are stored per representative and checked against the
rep's next visit: implemented / partially_implemented / not_implemented / unknown. Alert rules come from
settings.yaml -> followup."""
import json
import sqlite3
from pathlib import Path

from .config import S, path

SCHEMA = """
CREATE TABLE IF NOT EXISTS visits (
  visit_id TEXT PRIMARY KEY, rep_id TEXT NOT NULL, retailer_id TEXT, visit_date TEXT NOT NULL,
  score REAL, simulated INTEGER NOT NULL DEFAULT 0, result_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS checklist_results (
  visit_id TEXT NOT NULL, item_id TEXT NOT NULL, label TEXT, priority TEXT, status TEXT NOT NULL,
  PRIMARY KEY (visit_id, item_id));
CREATE TABLE IF NOT EXISTS recommendations (
  id INTEGER PRIMARY KEY AUTOINCREMENT, visit_id TEXT NOT NULL, rep_id TEXT NOT NULL, item_id TEXT NOT NULL,
  priority TEXT, recommendation TEXT, suggested_question TEXT,
  follow_up_status TEXT NOT NULL DEFAULT 'pending', evaluated_in_visit TEXT, follow_up_evidence TEXT);
"""
# status of the same checklist item in the next visit -> was the recommendation applied?
ADOPTION = {"covered": "implemented", "incomplete": "partially_implemented", "missed": "not_implemented",
            "not_applicable": "unknown"}


def connect(db: Path | None = None) -> sqlite3.Connection:
    db = db or path("db")
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def visit_key(result: dict) -> str:
    """Phones reuse file names ("New Recording.m4a"); the audio content hash keeps different recordings apart."""
    sha = (result.get("audio") or {}).get("sha256")
    return f"{result['visit_id']}-{sha[:12]}" if sha else result["visit_id"]


def _follow_up(con, vid: str) -> None:
    """(Re)judge the recommendations of visit `vid` against the same rep's next visit in time."""
    nxt = con.execute(
        "SELECT v2.visit_id, v2.result_json FROM visits v1 JOIN visits v2 ON v2.rep_id=v1.rep_id "
        "WHERE v1.visit_id=? AND (v2.visit_date, v2.visit_id) > (v1.visit_date, v1.visit_id) "
        "ORDER BY v2.visit_date, v2.visit_id LIMIT 1", (vid,)).fetchone()
    status = {c["item_id"]: c for c in json.loads(nxt["result_json"])["checklist"]} if nxt else {}
    for r in con.execute("SELECT id, item_id FROM recommendations WHERE visit_id=?", (vid,)).fetchall():
        if not nxt:
            con.execute("UPDATE recommendations SET follow_up_status='pending', evaluated_in_visit=NULL, "
                        "follow_up_evidence=NULL WHERE id=?", (r["id"],))
            continue
        c = status.get(r["item_id"])
        ev = [e for e in (c or {}).get("evidence", []) if e.get("verified")]
        con.execute("UPDATE recommendations SET follow_up_status=?, evaluated_in_visit=?, follow_up_evidence=? "
                    "WHERE id=?", (ADOPTION[c["status"]] if c else "unknown", nxt["visit_id"],
                                   json.dumps(ev, ensure_ascii=False), r["id"]))


def save_visit(con, result: dict, rep_id: str, visit_date: str, retailer_id: str | None = None,
               simulated: bool = False) -> list[dict]:
    """Store a visit and its recommendations, then re-judge the follow-ups its arrival changes: its own
    recommendations and those of the rep's previous visit, so uploads may arrive in any order.
    Returns the follow-up evaluations made in this visit. Re-saving the same visit is idempotent.
    visit_date is an ISO date or date-time; use a time when a rep makes several visits a day."""
    vid = visit_key(result)
    with con:
        # visits whose recommendations were judged by an earlier save of this visit (its date or rep may change)
        stale = [r[0] for r in con.execute(
            "SELECT DISTINCT visit_id FROM recommendations WHERE evaluated_in_visit=? AND visit_id<>?", (vid, vid))]
        con.execute("DELETE FROM recommendations WHERE visit_id=?", (vid,))
        con.execute("DELETE FROM checklist_results WHERE visit_id=?", (vid,))
        con.execute("INSERT OR REPLACE INTO visits VALUES (?,?,?,?,?,?,?)",
                    (vid, rep_id, retailer_id, visit_date, result["summary"]["visit_score"], int(simulated),
                     json.dumps(result, ensure_ascii=False)))
        for c in result["checklist"]:
            con.execute("INSERT INTO checklist_results VALUES (?,?,?,?,?)",
                        (vid, c["item_id"], c["label"], c["priority"], c["status"]))
        for rec in result["coaching"]["recommendations"]:
            con.execute("INSERT INTO recommendations (visit_id, rep_id, item_id, priority, recommendation, "
                        "suggested_question) VALUES (?,?,?,?,?,?)",
                        (vid, rep_id, rec["checklist_item_id"], rec["priority"], rec["recommendation"],
                         rec["suggested_question_en"]))
        prev = con.execute("SELECT visit_id FROM visits WHERE rep_id=? AND (visit_date, visit_id) < (?, ?) "
                           "ORDER BY visit_date DESC, visit_id DESC LIMIT 1", (rep_id, visit_date, vid)).fetchone()
        for v in dict.fromkeys(stale + ([prev[0]] if prev else []) + [vid]):
            _follow_up(con, v)
        rows = con.execute("SELECT id, item_id, visit_id, follow_up_status, follow_up_evidence FROM recommendations "
                           "WHERE evaluated_in_visit=? ORDER BY id", (vid,)).fetchall()
    return [{"recommendation_id": r["id"], "item_id": r["item_id"], "from_visit": r["visit_id"],
             "outcome": r["follow_up_status"], "evidence": json.loads(r["follow_up_evidence"])} for r in rows]


def rep_report(con, rep_id: str) -> dict:
    f = S["followup"]
    visits = [dict(v) for v in con.execute(
        "SELECT visit_id, visit_date, retailer_id, score, simulated FROM visits WHERE rep_id=? "
        "ORDER BY visit_date, visit_id", (rep_id,))]
    recs = [dict(r) for r in con.execute(
        "SELECT r.*, v.visit_date FROM recommendations r JOIN visits v ON v.visit_id=r.visit_id "
        "WHERE r.rep_id=? ORDER BY v.visit_date, r.id", (rep_id,))]
    evaluated = [r for r in recs if r["follow_up_status"] in ("implemented", "partially_implemented", "not_implemented")]
    adoption = (sum(r["follow_up_status"] == "implemented" for r in evaluated)
                + 0.5 * sum(r["follow_up_status"] == "partially_implemented" for r in evaluated)) / len(evaluated) \
        if evaluated else None

    # item -> chronological statuses for this rep
    history: dict[str, list] = {}
    for row in con.execute("SELECT c.item_id, c.label, c.priority, c.status FROM checklist_results c "
                           "JOIN visits v ON v.visit_id=c.visit_id WHERE v.rep_id=? ORDER BY v.visit_date, v.visit_id",
                           (rep_id,)):
        history.setdefault(row["item_id"], {"label": row["label"], "priority": row["priority"], "statuses": []})
        history[row["item_id"]]["statuses"].append(row["status"])

    n = f["repeated_gap_window"]
    repeated = [{"item_id": k, **v} for k, v in history.items()
                if len(v["statuses"]) >= n and all(s in ("missed", "incomplete") for s in v["statuses"][-n:])]

    alerts = []
    for g in repeated:
        if g["priority"] == "high":
            alerts.append({"type": "repeated_high_priority_gap", "item_id": g["item_id"],
                           "message": f"Missed/incomplete '{g['label']}' in {n} consecutive visits",
                           "suggested_action": "Supervisor 1:1 coaching and joint field visit on this topic"})
    if visits and visits[-1]["score"] is not None and visits[-1]["score"] < f["low_score_threshold"]:
        alerts.append({"type": "low_visit_score", "visit_id": visits[-1]["visit_id"],
                       "message": f"Latest visit score {visits[-1]['score']} < {f['low_score_threshold']}",
                       "suggested_action": "Review the visit recording with the representative"})
    if adoption is not None and len(evaluated) >= f["min_recs_for_adoption_alert"] \
            and adoption < f["adoption_alert_threshold"]:
        alerts.append({"type": "low_feedback_adoption", "message":
                       f"Only {adoption:.0%} of coaching recommendations applied ({len(evaluated)} evaluated)",
                       "suggested_action": "Escalate: feedback is not being acted on"})

    return {"rep_id": rep_id, "simulated": any(v["simulated"] for v in visits), "visits": visits,
            "recommendations": recs, "adoption_rate": adoption,
            "follow_up_counts": {s: sum(r["follow_up_status"] == s for r in recs) for s in
                                 ("implemented", "partially_implemented", "not_implemented", "unknown", "pending")},
            "item_history": history, "repeated_gaps": repeated, "alerts": alerts}


def reps(con) -> list[str]:
    return [r[0] for r in con.execute("SELECT DISTINCT rep_id FROM visits ORDER BY rep_id")]
