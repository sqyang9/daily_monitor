"""Phase 0: Model/config version hashing, append-only run audit log, and immutable signal ledger."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from . import config

RUNS_FIELDNAMES: List[str] = [
    "run_id",
    "generated_at",
    "asof_date",
    "eval_date",
    "origin",
    "version_id",
    "git_commit",
    "config_hash",
    "composite",
    "regime",
    "phase",
    "confidence",
    "pillar_L",
    "pillar_V",
    "pillar_C",
    "pillar_T",
    "pillar_M",
    "pillar_S",
    "score_P",
    "score_F",
    "score_S",
    "score_O",
    "risk_alert_level",
    "opp_alert_level",
]


def _read_git_commit(project_root: Path = config.PROJECT_ROOT) -> str:
    """Resolve short git HEAD commit SHA directly from .git without spawning subprocesses."""
    git_dir = project_root / ".git"
    head_file = git_dir / "HEAD"
    if not head_file.exists():
        return "nogit"
    try:
        head_val = head_file.read_text(encoding="utf-8").strip()
        if head_val.startswith("ref:"):
            ref_rel = head_val.split(":", 1)[1].strip()
            ref_path = git_dir / ref_rel
            if ref_path.exists():
                return ref_path.read_text(encoding="utf-8").strip()[:8]
            packed = git_dir / "packed-refs"
            if packed.exists():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or line.startswith("^"):
                        continue
                    parts = line.split()
                    if len(parts) >= 2 and parts[1] == ref_rel:
                        return parts[0][:8]
            return "unborn"
        return head_val[:8]
    except Exception:
        return "nogit"


def _config_payload() -> Dict[str, Any]:
    """Every serializable config constant, so any threshold edit moves the fingerprint."""
    payload: Dict[str, Any] = {}
    for name in dir(config):
        if name.startswith("_") or name.islower():
            continue
        val = getattr(config, name)
        if isinstance(val, (str, int, float, bool, list, dict, tuple)) and not isinstance(val, Path):
            payload[name] = val
    return payload


def compute_code_hash(project_root: Path = config.PROJECT_ROOT) -> str:
    """Hash of monitor/*.py source tree; any code edit (dirty or not) moves version_id."""
    h = hashlib.sha256()
    for p in sorted((project_root / "monitor").glob("*.py")):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()[:10]


def compute_config_hash() -> str:
    """Deterministic digest over ALL config constants + indicator specs (fatal-7 fix)."""
    payload = {
        "all_config": _config_payload(),
        "model_tag": config.MODEL_VERSION_TAG,
        "pillar_weights": config.PILLAR_WEIGHTS,
        "z_window": config.Z_WINDOW,
        "z_min_periods": config.Z_MIN_PERIODS,
        "z_clip": config.Z_CLIP,
        "regime_thresholds": config.REGIME_THRESHOLDS,
        "indicators": [
            {
                "id": s.id,
                "pillar": s.pillar,
                "sign": s.sign,
                "weight": s.weight,
                "max_stale_days": s.max_stale_days,
                "z_window": s.z_window,
                "min_periods": s.min_periods,
            }
            for s in config.INDICATORS
        ],
            "pfso": {
            "window": config.PFSO_Z_WINDOW,
            "min_periods": config.PFSO_MIN_PERIODS,
            "stress_scale": config.PFSO_STRESS_Z_SCALE,
            "pos_weights": [config.PFSO_PRICE_POS_WEIGHT, config.PFSO_VAL_POS_WEIGHT],
            "opp_ema": config.PFSO_OPP_EMA_SPAN,
            "opp_confirm": config.PFSO_OPP_CONFIRM_DAYS,
            "risk_l1": [config.RISK_ALERT_L1_MIN_P, config.RISK_ALERT_L1_MIN_F],
            "risk_l2": [config.RISK_ALERT_L2_MIN_P, config.RISK_ALERT_L2_MIN_F, config.RISK_ALERT_L2_MIN_CHANNELS],
            "opp_l1": [config.OPP_ALERT_L1_MAX_P, config.OPP_ALERT_L1_MIN_O],
            "opp_l2": [config.OPP_ALERT_L2_MAX_P, config.OPP_ALERT_L2_MIN_O],
        },
    }
    canon = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:10]


def get_version_meta(project_root: Path = config.PROJECT_ROOT) -> Dict[str, str]:
    git_sha = _read_git_commit(project_root)
    cfg_hash = compute_config_hash()
    code_hash = compute_code_hash(project_root)
    return {
        "model_version": config.MODEL_VERSION_TAG,
        "git_commit": git_sha,
        "config_hash": cfg_hash,
        "code_hash": code_hash,
        # code hash in the id: a dirty tree can no longer masquerade as HEAD
        "version_id": f"{config.MODEL_VERSION_TAG}@{git_sha}:{cfg_hash}+code{code_hash}",
    }


VALID_ORIGINS = {"live", "backfill", "replay", "offline"}
VALID_SIGNAL_TYPES = {"risk", "opportunity"}


class LedgerCorruptError(RuntimeError):
    pass


def determine_origin(
    *,
    eval_date: str,
    calendar: pd.DatetimeIndex,
    issued_date: str,
    offline: bool = False,
) -> str:
    """Live eligibility (fatal-6): only the latest trading day, issued
    within one trading day of it, and not an offline/historical rerun.
    Anything else is replay/offline and never counted as live."""
    if offline:
        return "offline"
    try:
        ev = pd.Timestamp(eval_date).normalize()
        issued = pd.Timestamp(issued_date).normalize()
    except Exception:
        return "replay"
    if len(calendar) == 0 or ev != calendar[-1].normalize():
        return "replay"
    # issued may be eval day (post-close) or the next trading day;
    # allow weekend/holiday calendar slack up to 4 days, never before eval
    if issued < ev or (issued - ev).days > 4:
        return "replay"
    return "live"


def _record_hash(rec: Dict[str, Any], prev_hash: str) -> str:
    body = {k: v for k, v in rec.items() if k not in ("record_hash", "prev_hash")}
    canon = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256((prev_hash + "|" + canon).encode("utf-8")).hexdigest()


def verify_ledger_chain(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Verify hash chain. Legacy records without hashes are a flagged prefix."""
    prev = "GENESIS"
    legacy = 0
    for i, rec in enumerate(records):
        if "record_hash" not in rec:
            legacy += 1
            prev = _record_hash(rec, prev)
            continue
        if rec.get("prev_hash") != prev:
            return {"ok": False, "legacy_prefix": legacy, "broken_at": i, "reason": "prev_hash mismatch"}
        if _record_hash(rec, prev) != rec["record_hash"]:
            return {"ok": False, "legacy_prefix": legacy, "broken_at": i, "reason": "record_hash mismatch (tampered)"}
        prev = rec["record_hash"]
    return {"ok": True, "legacy_prefix": legacy, "broken_at": None, "reason": ""}


def _round_opt(val: Optional[float], digits: int = 4) -> Optional[float]:
    if val is None or pd.isna(val):
        return None
    return round(float(val), digits)


def append_composite_run(
    *,
    run_id: str,
    scoring_res: Any,
    pfso_res: Optional[Any],
    version_meta: Dict[str, str],
    origin: str = "live",
    path: Path = config.COMPOSITE_RUNS_PATH,
) -> None:
    """Append an immutable per-run snapshot row (never overwrites prior runs on the same date)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0

    row: Dict[str, Any] = {
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "asof_date": scoring_res.asof_date,
        "eval_date": scoring_res.eval_date,
        "origin": origin,
        "version_id": version_meta["version_id"],
        "git_commit": version_meta["git_commit"],
        "config_hash": version_meta["config_hash"],
        "composite": _round_opt(scoring_res.latest_composite, 4),
        "regime": scoring_res.latest_regime or "数据不足",
        "phase": scoring_res.latest_phase or "",
        "confidence": scoring_res.latest_confidence,
        "pillar_L": _round_opt(scoring_res.latest_pillars.get("L"), 4),
        "pillar_V": _round_opt(scoring_res.latest_pillars.get("V"), 4),
        "pillar_C": _round_opt(scoring_res.latest_pillars.get("C"), 4),
        "pillar_T": _round_opt(scoring_res.latest_pillars.get("T"), 4),
        "pillar_M": _round_opt(scoring_res.latest_pillars.get("M"), 4),
        "pillar_S": _round_opt(scoring_res.latest_ai_score, 4),
        "score_P": _round_opt(pfso_res.latest_scores.get("P"), 1) if pfso_res else None,
        "score_F": _round_opt(pfso_res.latest_scores.get("F"), 1) if pfso_res else None,
        "score_S": _round_opt(pfso_res.latest_scores.get("S"), 1) if pfso_res else None,
        "score_O": _round_opt(pfso_res.latest_scores.get("O"), 1) if pfso_res else None,
        "risk_alert_level": pfso_res.risk_alert["level"] if pfso_res else 0,
        "opp_alert_level": pfso_res.opp_alert["level"] if pfso_res else 0,
    }

    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RUNS_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def load_signals_ledger(path: Path = config.SIGNALS_LEDGER_PATH) -> List[Dict[str, Any]]:
    """Read ledger records. Corrupt lines raise instead of being silently
    swallowed (fatal-5): a torn line must be visible, not vanish."""
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception as exc:
            raise LedgerCorruptError(f"{path}:{lineno}: unparseable ledger line") from exc
        if not isinstance(obj, dict):
            raise LedgerCorruptError(f"{path}:{lineno}: ledger line is not an object")
        records.append(obj)
    return records


def _validate_signal(sig: Dict[str, Any]) -> Optional[str]:
    """Schema gate on append: bad records never enter (and poison) the ledger."""
    if str(sig.get("signal_type", "")) not in VALID_SIGNAL_TYPES:
        return "unknown signal_type"
    if str(sig.get("origin", "live")) not in VALID_ORIGINS:
        return "unknown origin"
    try:
        lvl = int(sig.get("level", 0))
    except Exception:
        return "bad level"
    if lvl not in (1, 2):
        return "level out of range"
    try:
        ev = pd.Timestamp(str(sig.get("eval_date", "")))
        if pd.isna(ev) or ev.year < 1990 or ev.year > 2100:
            return "bad eval_date"
    except Exception:
        return "bad eval_date"
    return None


def record_signals(
    *,
    new_signals: List[Dict[str, Any]],
    calendar: pd.DatetimeIndex,
    path: Path = config.SIGNALS_LEDGER_PATH,
    cooldown_days: int = 10,
) -> List[Dict[str, Any]]:
    """Append new alert onset / escalation records to immutable JSONL ledger.

    Rules:
    1. Existing lines in `path` are NEVER overwritten, deleted, or modified.
    2. Exact duplicate `(eval_date, signal_type, level, origin)` is skipped.
    3. For consecutive days in the same episode (`origin == 'live'`), suppress redundant
       same-level re-issuance within `cooldown_days` trading days unless `level` escalated
       or no `live` signal of this type exists yet.
    """
    if not new_signals:
        return []

    path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_signals_ledger(path)
    exact_keys = {
        (str(r.get("eval_date")), str(r.get("signal_type")), int(r.get("level", 0)), str(r.get("origin", "")))
        for r in existing
    }
    pos_map = {dt.strftime("%Y-%m-%d"): idx for idx, dt in enumerate(calendar)}

    chain = verify_ledger_chain(existing)
    if not chain["ok"]:
        raise LedgerCorruptError(f"ledger hash chain broken at record {chain['broken_at']}: {chain['reason']}")
    prev_hash = "GENESIS"
    for r in existing:
        prev_hash = r.get("record_hash") or _record_hash(r, prev_hash)

    appended: List[Dict[str, Any]] = []
    with path.open("a", encoding="utf-8") as f:
        for sig in new_signals:
            ev_dt = str(sig["eval_date"])
            s_type = str(sig["signal_type"])
            lvl = int(sig["level"])
            orig = str(sig.get("origin", "live"))
            if lvl <= 0:
                continue
            if _validate_signal(sig) is not None:
                continue

            key = (ev_dt, s_type, lvl, orig)
            if key in exact_keys:
                continue

            if orig == "live" and ev_dt in pos_map:
                cur_pos = pos_map[ev_dt]
                prior_live_same_type = [
                    r
                    for r in (existing + appended)
                    if r.get("origin") == "live"
                    and r.get("signal_type") == s_type
                    and str(r.get("eval_date")) in pos_map
                    and 0 < (cur_pos - pos_map[str(r.get("eval_date"))]) < cooldown_days
                ]
                if prior_live_same_type:
                    max_prior_lvl = max(int(r.get("level", 0)) for r in prior_live_same_type)
                    if lvl <= max_prior_lvl:
                        continue

            rec = dict(sig)
            rec["prev_hash"] = prev_hash
            rec["record_hash"] = _record_hash(rec, prev_hash)
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())
            prev_hash = rec["record_hash"]
            exact_keys.add(key)
            appended.append(rec)

    return appended


def evaluate_ledger_outcomes(
    records: List[Dict[str, Any]],
    spy_close: pd.Series,
    smh_close: Optional[pd.Series],
    eval_date: str,
    *,
    pfso_history: Optional[pd.DataFrame] = None,
    aux: Optional[Dict[str, pd.Series]] = None,
) -> List[Dict[str, Any]]:
    """Compute realized post-hoc returns, drawdowns, auto-invalidation, and falsification verdicts without mutating ledger."""
    if not records or spy_close is None or spy_close.empty:
        return []

    eval_ts = pd.Timestamp(eval_date)
    spy = spy_close.loc[spy_close.index <= eval_ts].dropna()
    smh = smh_close.loc[smh_close.index <= eval_ts].dropna() if (smh_close is not None and not smh_close.empty) else pd.Series(dtype="float64")
    if spy.empty:
        return []

    cal = spy.index
    pos_map = {dt.strftime("%Y-%m-%d"): i for i, dt in enumerate(cal)}

    evaluated: List[Dict[str, Any]] = []
    for rec in sorted(records, key=lambda r: (str(r.get("eval_date", "")), str(r.get("issued_at", ""))), reverse=True):
        dt_str = str(rec.get("eval_date", ""))
        item = dict(rec)
        if dt_str not in pos_map:
            # Find nearest trading day <= dt_str
            elig = cal[cal <= pd.Timestamp(dt_str)]
            if len(elig) == 0:
                item.update(
                    {
                        "elapsed_days": 0,
                        "spy_ret_21d": None,
                        "spy_ret_63d": None,
                        "spy_mdd_63d": None,
                        "spy_mfe_63d": None,
                        "smh_ret_63d": None,
                        "verdict": "待评估",
                        "verdict_tone": "mid",
                    }
                )
                evaluated.append(item)
                continue
            p0 = pos_map[elig[-1].strftime("%Y-%m-%d")]
        else:
            p0 = pos_map[dt_str]

        # Causal entry (fatal-1): signal is known after eval-day close,
        # so outcomes are measured from the NEXT trading day close.
        p0 = min(p0 + 1, len(cal) - 1)
        p_end = len(cal) - 1
        elapsed = max(0, p_end - p0)
        px0 = float(spy.iloc[p0])

        def _ret_at(h: int) -> Optional[float]:
            if elapsed < h or px0 <= 0:
                return None
            return float(spy.iloc[p0 + h] / px0 - 1.0)

        win_end = min(p_end, p0 + 63)
        if win_end > p0 and px0 > 0:
            path_slice = spy.iloc[p0 + 1 : win_end + 1]
            mdd_63 = float(min(0.0, float(path_slice.min()) / px0 - 1.0))
            mfe_63 = float(max(0.0, float(path_slice.max()) / px0 - 1.0))
            mtm_ret = float(spy.iloc[win_end] / px0 - 1.0)
        else:
            mdd_63 = None
            mfe_63 = None
            mtm_ret = None

        smh_ret_63 = None
        if not smh.empty and cal[p0] in smh.index and elapsed >= 63 and cal[p0 + 63] in smh.index:
            s0 = float(smh.at[cal[p0]])
            if s0 > 0:
                smh_ret_63 = float(smh.at[cal[p0 + 63]] / s0 - 1.0)

        ret_5 = _ret_at(5)
        ret_21 = _ret_at(21)
        ret_63 = _ret_at(63)
        s_type = str(rec.get("signal_type", ""))

        # Programmatic invalidation check on post-signal path (days p0+1 .. win_end)
        invalid_reason: Optional[str] = None
        if win_end > p0 and pfso_history is not None and not pfso_history.empty:
            post_dates = cal[p0 + 1 : win_end + 1]
            post_pf = pfso_history.reindex(post_dates)
            if s_type == "opportunity":
                if "credit_veto" in post_pf.columns and bool(post_pf["credit_veto"].fillna(False).any()):
                    invalid_reason = "条件失效（信用走阔否决）"
                elif "val_eps_veto" in post_pf.columns and bool(post_pf["val_eps_veto"].fillna(False).any()):
                    invalid_reason = "条件失效（盈利下修否决）"
                elif aux and "VIX_VIX3M" in aux:
                    v2_post = aux["VIX_VIX3M"].reindex(post_dates).dropna()
                    if len(v2_post) >= 2 and bool((v2_post > 1.03).any()):
                        invalid_reason = "条件失效（期限深度倒挂）"
            elif s_type == "risk":
                if (
                    mtm_ret is not None
                    and mtm_ret >= 0.04
                    and (mdd_63 is None or mdd_63 > -0.025)
                    and "F" in post_pf.columns
                    and not post_pf["F"].dropna().empty
                    and float(post_pf["F"].dropna().iloc[-1]) < 42.0
                ):
                    invalid_reason = "条件失效（广度信用扩散突破）"

        if s_type not in VALID_SIGNAL_TYPES:
            verdict, tone = "待评估（未知信号类型）", "mid"
        elif s_type == "opportunity" and invalid_reason:
            # Invalidation is terminal: a later rally does not rescue it.
            verdict, tone = invalid_reason, "neg"
        elif s_type == "risk":
            if mdd_63 is not None and mdd_63 <= config.VAL_DRAWDOWN_SEVERE_THRESH:
                verdict, tone = "命中（深幅回撤）", "ok"
            elif mdd_63 is not None and mdd_63 <= config.VAL_DRAWDOWN_MOD_THRESH:
                verdict, tone = "命中（回撤兑现）", "ok"
            elif elapsed >= 63:
                verdict, tone = "误报 / 已证伪", "neg"
            elif invalid_reason:
                verdict, tone = invalid_reason, "neg"
            elif elapsed >= 21 and (mtm_ret is not None and mtm_ret >= 0.05) and (mdd_63 is not None and mdd_63 > -0.025):
                verdict, tone = "观察中（上行背离）", "neg"
            else:
                verdict, tone = f"进行中 ({elapsed}/63d)", "mid"
        else:  # opportunity
            if elapsed >= 63 and ret_63 is not None:
                if ret_63 >= 0.03 and (mdd_63 is None or mdd_63 > -0.08):
                    verdict, tone = "命中（稳健修复）", "ok"
                elif ret_63 > 0.0 and mdd_63 is not None and mdd_63 <= -0.08:
                    verdict, tone = "过早（先跌后涨）", "mid"
                elif ret_63 > 0.0:
                    verdict, tone = "命中（温和修复）", "ok"
                else:
                    verdict, tone = "错误 / 已证伪", "neg"
            elif invalid_reason:
                verdict, tone = invalid_reason, "neg"
            elif elapsed >= 21 and ret_21 is not None:
                if mdd_63 is not None and mdd_63 <= -0.08 and ret_21 < 0:
                    verdict, tone = f"承压进行中 ({elapsed}/63d)", "neg"
                else:
                    verdict, tone = f"进行中 ({elapsed}/63d)", "mid"
            else:
                verdict, tone = f"进行中 ({elapsed}/63d)", "mid"

        item.update(
            {
                "elapsed_days": elapsed,
                "spy_ret_5d": ret_5,
                "spy_ret_21d": ret_21,
                "spy_ret_63d": ret_63,
                "spy_mtm_63d": mtm_ret,
                "spy_mdd_63d": mdd_63,
                "spy_mfe_63d": mfe_63,
                "smh_ret_63d": smh_ret_63,
                "verdict": verdict,
                "verdict_tone": tone,
            }
        )
        evaluated.append(item)

    return evaluated
