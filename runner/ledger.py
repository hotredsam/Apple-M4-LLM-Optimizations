#!/usr/bin/env python3
"""The optimization genome: a SQLite ledger of every experiment, kept or reverted.

This is the durable source of truth across agent sessions. Use the CLI:

  python runner/ledger.py init
  python runner/ledger.py log --id e01 --title "symmetric KV q8" --status kept \
      --model Qwen3-8B-4bit --baseline-eff 19.8 --new-eff 21.6 --kl 4e-4 \
      --predicted 0.10 --limiter-before bandwidth --limiter-after bandwidth \
      --notes "fused FA path confirmed" --repro "bench.py --kv-bits 8"
  python runner/ledger.py status
  python runner/ledger.py leaderboard
  python runner/ledger.py stack          # the current kept stack
  python runner/ledger.py export results/ledger_export.json
"""
import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone

DB = os.environ.get("M4LAB_DB", "results/ledger.sqlite")

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
  pk            INTEGER PRIMARY KEY AUTOINCREMENT,
  ts            TEXT NOT NULL,
  exp_id        TEXT NOT NULL,           -- e.g. e01
  title         TEXT NOT NULL,
  status        TEXT NOT NULL,           -- kept | reverted | inprogress | abandoned
  model         TEXT,
  context       INTEGER,
  workload      TEXT,
  baseline_eff  REAL,                    -- effective tok/s of the stack BEFORE this change
  new_eff       REAL,                    -- effective tok/s WITH this change (in-stack)
  decode_eff    REAL,                    -- decode-only tok/s with change (record, don't headline)
  delta_pct     REAL,                    -- (new-baseline)/baseline, effective
  predicted_pct REAL,                    -- hypothesized delta, for surprise tracking
  surprise      REAL,                    -- abs(delta - predicted)
  kl            REAL,                    -- mean KL vs bf16 reference
  quality_pass  INTEGER,                 -- 1/0
  peak_mem_gb   REAL,
  limiter_before TEXT,
  limiter_after  TEXT,
  spread_pct    REAL,                    -- run-to-run spread of effective tok/s
  repro         TEXT,                    -- exact command / patch ref
  notes         TEXT
);
CREATE TABLE IF NOT EXISTS stack (
  exp_id TEXT PRIMARY KEY,
  title  TEXT,
  applied_ts TEXT
);
"""


def conn():
    os.makedirs(os.path.dirname(DB) or ".", exist_ok=True)
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    return c


def cmd_init(_):
    with conn() as c:
        c.executescript(SCHEMA)
    print(f"initialized {DB}")


def cmd_log(a):
    with conn() as c:
        c.executescript(SCHEMA)
        delta = None
        if a.baseline_eff and a.new_eff:
            delta = (a.new_eff - a.baseline_eff) / a.baseline_eff
        surprise = None
        if delta is not None and a.predicted is not None:
            surprise = abs(delta - a.predicted)
        c.execute(
            """INSERT INTO experiments
            (ts,exp_id,title,status,model,context,workload,baseline_eff,new_eff,decode_eff,
             delta_pct,predicted_pct,surprise,kl,quality_pass,peak_mem_gb,limiter_before,
             limiter_after,spread_pct,repro,notes)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (datetime.now(timezone.utc).isoformat(), a.id, a.title, a.status, a.model,
             a.context, a.workload, a.baseline_eff, a.new_eff, a.decode_eff, delta,
             a.predicted, surprise, a.kl, 1 if a.quality_pass else 0, a.peak_mem_gb,
             a.limiter_before, a.limiter_after, a.spread, a.repro, a.notes),
        )
        if a.status == "kept":
            c.execute("INSERT OR REPLACE INTO stack(exp_id,title,applied_ts) VALUES (?,?,?)",
                      (a.id, a.title, datetime.now(timezone.utc).isoformat()))
        elif a.status in ("reverted", "abandoned"):
            c.execute("DELETE FROM stack WHERE exp_id=?", (a.id,))
    d = f"{delta*100:+.1f}%" if delta is not None else "n/a"
    print(f"logged {a.id} [{a.status}] {a.title}  effective {d}"
          + (f"  KL={a.kl}" if a.kl is not None else ""))


def cmd_status(_):
    with conn() as c:
        c.executescript(SCHEMA)
        n = c.execute("SELECT COUNT(*) n FROM experiments").fetchone()["n"]
        kept = c.execute("SELECT COUNT(*) n FROM experiments WHERE status='kept'").fetchone()["n"]
        rev = c.execute("SELECT COUNT(*) n FROM experiments WHERE status='reverted'").fetchone()["n"]
        print(f"DB: {DB}")
        print(f"experiments logged: {n}  (kept={kept}, reverted={rev})")
        print("\ncurrent kept stack:")
        rows = c.execute("SELECT exp_id,title,applied_ts FROM stack ORDER BY applied_ts").fetchall()
        if not rows:
            print("  (empty)")
        for r in rows:
            print(f"  {r['exp_id']:>5}  {r['title']}")
        print("\nlast 8 experiments:")
        rows = c.execute(
            "SELECT ts,exp_id,status,title,delta_pct,kl FROM experiments ORDER BY pk DESC LIMIT 8"
        ).fetchall()
        for r in rows:
            d = f"{r['delta_pct']*100:+.1f}%" if r["delta_pct"] is not None else "  n/a"
            kl = f"KL={r['kl']:.1e}" if r["kl"] is not None else ""
            print(f"  {r['ts'][:19]}  {r['exp_id']:>5}  {r['status']:<9} {d:>7}  {kl:<9} {r['title']}")


def cmd_leaderboard(_):
    with conn() as c:
        c.executescript(SCHEMA)
        rows = c.execute(
            """SELECT exp_id,title,MAX(delta_pct) d, kl FROM experiments
               WHERE status='kept' AND delta_pct IS NOT NULL
               GROUP BY exp_id ORDER BY d DESC"""
        ).fetchall()
        print("kept optimizations by measured in-stack effective gain:")
        if not rows:
            print("  (none yet)")
        for r in rows:
            print(f"  {r['d']*100:+6.1f}%  {r['exp_id']:>5}  {r['title']}")


def cmd_stack(_):
    with conn() as c:
        c.executescript(SCHEMA)
        rows = c.execute("SELECT exp_id,title FROM stack ORDER BY applied_ts").fetchall()
        print(json.dumps([{"id": r["exp_id"], "title": r["title"]} for r in rows], indent=2))


def cmd_export(a):
    with conn() as c:
        c.executescript(SCHEMA)
        rows = [dict(r) for r in c.execute("SELECT * FROM experiments ORDER BY pk").fetchall()]
    with open(a.path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"exported {len(rows)} rows -> {a.path}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    lg = sub.add_parser("log")
    lg.add_argument("--id", required=True)
    lg.add_argument("--title", required=True)
    lg.add_argument("--status", required=True, choices=["kept", "reverted", "inprogress", "abandoned"])
    lg.add_argument("--model")
    lg.add_argument("--context", type=int)
    lg.add_argument("--workload")
    lg.add_argument("--baseline-eff", type=float, dest="baseline_eff")
    lg.add_argument("--new-eff", type=float, dest="new_eff")
    lg.add_argument("--decode-eff", type=float, dest="decode_eff")
    lg.add_argument("--predicted", type=float)
    lg.add_argument("--kl", type=float)
    lg.add_argument("--quality-pass", action="store_true", dest="quality_pass")
    lg.add_argument("--peak-mem-gb", type=float, dest="peak_mem_gb")
    lg.add_argument("--limiter-before")
    lg.add_argument("--limiter-after")
    lg.add_argument("--spread", type=float)
    lg.add_argument("--repro")
    lg.add_argument("--notes")
    sub.add_parser("status")
    sub.add_parser("leaderboard")
    sub.add_parser("stack")
    ex = sub.add_parser("export")
    ex.add_argument("path")

    args = p.parse_args()
    {"init": cmd_init, "log": cmd_log, "status": cmd_status, "leaderboard": cmd_leaderboard,
     "stack": cmd_stack, "export": cmd_export}[args.cmd](args)


if __name__ == "__main__":
    main()
