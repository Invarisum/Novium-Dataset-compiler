"""Engram scheduler — decay, RL reinforcement, and archival pruning.

Memory-as-policy loop over a compiled pack:

- **Decay** — untouched engrams fade: ``strength *= 0.5^(age/half_life)`` measured
  from ``last_accessed`` (else ``created_at``); importance fades 4x slower
  (intrinsic value outlives the trace). Recent recalls barely decay.
- **Reinforce (RL)** — the retriever records ``last_activation`` on recall; the
  scheduler treats it as reward R and applies a delta-rule update
  ``s <- s + learn_rate * (R - s)`` plus a reward EMA per engram
  (``r_ema``) for policy stats. High-usage engrams strengthen toward what
  recall actually pays out.
- **Prune** — engrams under the strength floor are moved to
  ``engram_pruned.jsonl`` (archive, reversible) instead of deleted.

Run one cycle::

    python -m rag_engine.engram.scheduler output
    python -m rag_engine.engram.scheduler output --decay-days 14 --no-prune
"""
import json, math, time, pathlib, logging, argparse
from datetime import datetime, timezone
from .retriever import EngramRetriever

logger = logging.getLogger("rag_engine")

SCHED_VERSION = "1.0"


def _parse_iso(s):
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


class EngramScheduler:
    def __init__(self, pack_path, decay_days: float = 30.0, floor: float = 0.05,
                 learn_rate: float = 0.15, imp_decay_ratio: float = 4.0):
        self.pack_path = pathlib.Path(pack_path)
        self.decay_days = max(0.01, float(decay_days))
        self.floor = float(floor)
        self.learn_rate = min(1.0, max(0.01, float(learn_rate)))
        self.imp_decay_ratio = max(1.0, float(imp_decay_ratio))
        self.retriever = EngramRetriever(self.pack_path)

    # ---------- decay ----------
    def decay(self, now: float | None = None) -> dict:
        now = now or time.time()
        decayed = reinforced_recently = 0
        for e in self.retriever.engrams:
            ref = _parse_iso(e.get("last_accessed")) or _parse_iso(e.get("created_at"))
            if ref is None:
                continue
            age = max(0.0, now - ref) / 86400.0
            if e.get("last_activation") is not None:
                reinforced_recently += 1  # reward pending: decay applied AFTER reinforcement
            factor = 0.5 ** (age / self.decay_days)
            # no floor on decay: strength must be able to sink BELOW the prune
            # threshold, otherwise forgettable engrams never reach it
            e["strength"] = round(max(0.0, float(e.get("strength", 0.5)) * factor), 4)
            imp_factor = 0.5 ** (age / (self.decay_days * self.imp_decay_ratio))
            e["importance"] = round(max(self.floor, float(e.get("importance", 0.5)) * imp_factor), 4)
            decayed += 1
        return {"decayed": decayed, "pending_rewards": reinforced_recently}

    # ---------- reinforcement ----------
    def reinforce(self, now: float | None = None, events: list[tuple[str, float]] | None = None) -> dict:
        """Delta-rule update from recall rewards.

        events: explicit [(engram_id, activation)]; defaults to the pack's
        pending ``last_activation`` marks left by EngramRetriever.recall().
        """
        now = now or time.time()
        a = self.learn_rate
        rewards = []
        if events:
            for eid, r in events:
                e = self.retriever._by_id.get(eid)
                if e is not None:
                    self._apply_reward(e, r, now)
                    rewards.append(r)
        else:
            for e in self.retriever.engrams:
                r = e.pop("last_activation", None)
                if r is not None:
                    self._apply_reward(e, float(r), now)
                    rewards.append(float(r))
        n = len(rewards)
        return {
            "reinforced": n,
            "avg_reward": round(sum(rewards) / n, 4) if n else 0.0,
            "total_reward": round(sum(rewards), 4),
        }

    def _apply_reward(self, e: dict, r: float, now: float) -> None:
        a = self.learn_rate
        s = float(e.get("strength", 0.5))
        e["strength"] = round(min(1.0, max(self.floor, s + a * (r - s))), 4)
        # reward EMA — long-run payoff per engram (policy stats)
        r_ema = float(e.get("r_ema", 0.0))
        e["r_ema"] = round(r_ema * (1 - a) + r * a, 4)
        e["last_reinforced"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
        # reinforce importance slightly too — used memories matter
        imp = float(e.get("importance", 0.5))
        e["importance"] = round(min(1.0, imp + 0.05 * a * (r - imp)), 4)

    # ---------- dead-chain prune ----------
    def prune_dead_chains(self, archive: bool = True) -> dict:
        """Prune superseded engrams that were never rewarded/touched (dead chains).

        A dead chain link is an engram carrying ``superseded_by`` that has
        never been accessed (access_count == 0) and carries no reward signal.
        These are archived (reversible) like ordinary pruning.
        """
        dead = [e for e in self.retriever.engrams
                if e.get("superseded_by")
                and int(e.get("access_count", 0)) == 0
                and e.get("last_activation") is None
                and float(e.get("r_ema", 0.0)) == 0.0]
        if not dead:
            return {"pruned_dead_chains": 0,
                    "archive": str(self.pack_path.parent / "engram_pruned.jsonl") if archive else None}
        keep = [e for e in self.retriever.engrams if e not in dead]
        if archive:
            arch = self.pack_path.parent / "engram_pruned.jsonl"
            with open(arch, "a", encoding="utf-8", newline="") as f:
                for e in dead:
                    e["pruned_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    e["pruned_reason"] = "dead_chain"
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
        self.retriever.engrams = keep
        self.retriever._by_id = {e["id"]: e for e in keep}
        logger.info(f"Pruned {len(dead)} dead-chain engrams")
        return {"pruned_dead_chains": len(dead),
                "archive": str(self.pack_path.parent / "engram_pruned.jsonl") if archive else None}

    # ---------- prune ----------
    def prune(self, threshold: float | None = None, archive: bool = True) -> dict:
        threshold = self.floor if threshold is None else float(threshold)
        weak = [e for e in self.retriever.engrams if float(e.get("strength", 0.5)) < threshold]
        if not weak:
            return {"pruned": 0, "archive": str(self.pack_path.parent / "engram_pruned.jsonl") if archive else None}
        keep = [e for e in self.retriever.engrams if e not in weak]
        if archive:
            arch = self.pack_path.parent / "engram_pruned.jsonl"
            with open(arch, "a", encoding="utf-8", newline="") as f:
                for e in weak:
                    e["pruned_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
        self.retriever.engrams = keep
        self.retriever._by_id = {e["id"]: e for e in keep}
        logger.info(f"Pruned {len(weak)} engrams below strength {threshold} (archived={archive})")
        return {"pruned": len(weak), "archived": archive,
                "archive": str(self.pack_path.parent / "engram_pruned.jsonl") if archive else None}

    # ---------- cycle ----------
    def cycle(self, events: list[tuple[str, float]] | None = None, prune: bool = True, save: bool = True) -> dict:
        """Full forgetting+reinforcement pass: decay -> reinforce -> prune -> save."""
        report = {"version": SCHED_VERSION, "pack": str(self.pack_path), "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        report.update(self.decay())
        rep_re = self.reinforce(events=events)
        report.update(rep_re)
        if prune:
            report["prune"] = self.prune()
        report["prune_dead_chains"] = self.prune_dead_chains()
        report["engrams"] = len(self.retriever.engrams)
        report["stats"] = self.retriever.stats()
        if save:
            self.retriever.save()
            rep_path = self.pack_path.parent / "engram_schedule_report.json"
            tmp = rep_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(rep_path)
        logger.info(f"Scheduler cycle: {report['decayed']} decayed, {report['reinforced']} reinforced, "
                    f"avg_reward={report['avg_reward']}, engrams={report['engrams']}")
        return report

    # ---------- restore ----------
    def restore(self, ids: list[str] | None = None) -> int:
        """Reinstate archived engrams (reversible forgetting). All if ids is None."""
        arch = self.pack_path.parent / "engram_pruned.jsonl"
        if not arch.exists():
            return 0
        rows = [json.loads(l) for l in arch.read_text(encoding="utf-8").splitlines() if l.strip()]
        restore = [e for e in rows if ids is None or e["id"] in ids]
        if not restore:
            return 0
        existing = set(self.retriever._by_id)
        added = 0
        for e in restore:
            if e["id"] not in existing:
                e["strength"] = round(max(self.floor, float(e.get("strength", 0.5)) + 0.10), 4)  # rehearsal bonus
                self.retriever.engrams.append(e)
                self.retriever._by_id[e["id"]] = e
                added += 1
        remaining = [e for e in rows if e not in restore]
        if remaining:
            with open(arch, "w", encoding="utf-8", newline="") as f:
                for e in remaining:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
        else:
            arch.unlink()
        self.retriever.save()
        logger.info(f"Restored {added} engrams from archive")
        return added


def run_cycle(pack_path, decay_days: float = 30.0, floor: float = 0.05, learn_rate: float = 0.15,
              prune: bool = True, save: bool = True) -> dict:
    return EngramScheduler(pack_path, decay_days=decay_days, floor=floor, learn_rate=learn_rate).cycle(prune=prune, save=save)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Engram decay + RL reinforcement scheduler")
    ap.add_argument("pack", help="Path to engram_pack.jsonl (or its directory)")
    ap.add_argument("--decay-days", type=float, default=30.0, help="Strength half-life in days")
    ap.add_argument("--floor", type=float, default=0.05, help="Strength floor / prune threshold")
    ap.add_argument("--learn-rate", type=float, default=0.15, help="RL learning rate alpha")
    ap.add_argument("--no-prune", action="store_true", help="Skip archiving weak engrams")
    ap.add_argument("--restore", nargs="*", help="Restore archived engram ids (all if none given)")
    args = ap.parse_args()
    p = pathlib.Path(args.pack)
    if p.is_dir():
        p = p / "engram_pack.jsonl"
    if args.restore is not None:
        n = EngramScheduler(p).restore(args.restore or None)
        print(f"Restored {n} engrams")
    else:
        rep = run_cycle(p, decay_days=args.decay_days, floor=args.floor, learn_rate=args.learn_rate, prune=not args.no_prune)
        print(json.dumps(rep, indent=2))
