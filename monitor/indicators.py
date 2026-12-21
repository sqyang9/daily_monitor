"""Raw indicator series computation and underlying observation date tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config, valuation
from .ingest import Sources
from .market import MarketData


@dataclass
class IndicatorBundle:
    calendar: pd.DatetimeIndex
    raw: pd.DataFrame  # columns = indicator IDs, index = calendar
    obs_dates: pd.DataFrame  # columns = indicator IDs, index = calendar, values = last raw obs Timestamp <= t
    series_last_dates: Dict[str, Optional[str]] = field(default_factory=dict)
    aux: Dict[str, pd.Series] = field(default_factory=dict)  # SPY, QQQ, SMH, VIX, VIX3M, HYG/IEF, net_liq_bil, etc.
    valuation: Optional[Any] = None  # ValuationBundle (Forward PE, ERP, Implied EPS revisions, Shiller CAPE)


def _clean_series(s: Optional[pd.Series], cutoff_date: Optional[str] = None) -> pd.Series:
    if s is None or len(s) == 0:
        return pd.Series(dtype="float64")
    idx = pd.to_datetime(s.index, errors="coerce")
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out = pd.Series(pd.to_numeric(s.values, errors="coerce"), index=idx.normalize(), dtype="float64")
    out = out[out.index.notna()].dropna()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    if cutoff_date:
        try:
            cutoff_ts = pd.Timestamp(cutoff_date).normalize()
            out = out[out.index <= cutoff_ts]
        except Exception:
            pass
    return out


def _align_to_calendar(raw: pd.Series, calendar: pd.DatetimeIndex, ffill_limit: int) -> Tuple[pd.Series, pd.Series]:
    """Align a raw series onto NY trading calendar and return (aligned_values, last_obs_date_series)."""
    if raw.empty:
        empty_val = pd.Series(np.nan, index=calendar, dtype="float64")
        empty_dt = pd.Series(pd.NaT, index=calendar, dtype="datetime64[ns]")
        return empty_val, empty_dt

    union_idx = calendar.union(raw.index).sort_values()
    aligned = raw.reindex(union_idx).ffill(limit=ffill_limit).reindex(calendar)

    obs_raw = pd.Series(raw.index, index=raw.index, dtype="datetime64[ns]")
    obs_aligned = obs_raw.reindex(union_idx).ffill().reindex(calendar)
    return aligned, obs_aligned


def _min_obs_dates(*date_series: pd.Series) -> pd.Series:
    valid = [s for s in date_series if s is not None]
    if not valid:
        return pd.Series(dtype="datetime64[ns]")
    df = pd.concat(valid, axis=1)
    # If any input is NaT on date t, result is NaT (cannot compute indicator)
    any_nat = df.isna().any(axis=1)
    min_dt = df.min(axis=1)
    return min_dt.where(~any_nat, pd.NaT)


def _col_or_empty(df: pd.DataFrame, col: str, cutoff_date: Optional[str] = None) -> pd.Series:
    if df is None or df.empty or col not in df.columns:
        return pd.Series(dtype="float64")
    return _clean_series(df[col], cutoff_date=cutoff_date)


def _realized_vol_20d(price: pd.Series) -> pd.Series:
    log_ret = np.log(price / price.shift(1))
    return log_ret.rolling(20, min_periods=15).std(ddof=1) * np.sqrt(252.0) * 100.0


def build_indicators(market: MarketData, sources: Sources) -> IndicatorBundle:
    """Compute all raw indicator series aligned to SPY trading days."""
    spy_raw = _clean_series(market.series.get("SPY"))
    if spy_raw.empty:
        raise ValueError("SPY market series is empty; cannot establish NY trading calendar.")
    calendar = spy_raw.index

    # Prepare cleaned raw inputs
    liq_dates = sources.liq_source_dates
    # For net_liq_bil & LSI the observation date is the OLDEST of
    # walcl/tga/rrp: the composite is only as current as its stalest
    # input (deep_audit fatal-3; was max(), which topped L1/L2 up to
    # the freshest component date).
    net_liq_cutoffs = [liq_dates[k] for k in ("walcl", "tga", "rrp") if k in liq_dates]
    net_liq_cutoff = min(net_liq_cutoffs) if net_liq_cutoffs else None

    raw_inputs: Dict[str, Tuple[pd.Series, int]] = {
        # Market daily series (ffill limit = 5)
        "SPY": (spy_raw, config.DAILY_FFILL_LIMIT),
        "QQQ": (_clean_series(market.series.get("QQQ")), config.DAILY_FFILL_LIMIT),
        "SMH": (_clean_series(market.series.get("SMH")), config.DAILY_FFILL_LIMIT),
        "RSP": (_clean_series(market.series.get("RSP")), config.DAILY_FFILL_LIMIT),
        "IWM": (_clean_series(market.series.get("IWM")), config.DAILY_FFILL_LIMIT),
        "HYG": (_clean_series(market.series.get("HYG")), config.DAILY_FFILL_LIMIT),
        "IEF": (_clean_series(market.series.get("IEF")), config.DAILY_FFILL_LIMIT),
        "^GSPC": (_clean_series(market.series.get("^GSPC")), config.DAILY_FFILL_LIMIT),
        "^NDX": (_clean_series(market.series.get("^NDX")), config.DAILY_FFILL_LIMIT),
        "^IXIC": (_clean_series(market.series.get("^IXIC")), config.DAILY_FFILL_LIMIT),
        "^VIX": (_clean_series(market.series.get("^VIX")), config.DAILY_FFILL_LIMIT),
        "^VIX3M": (_clean_series(market.series.get("^VIX3M")), config.DAILY_FFILL_LIMIT),
        "^VIX9D": (_clean_series(market.series.get("^VIX9D")), config.DAILY_FFILL_LIMIT),
        "^VVIX": (_clean_series(market.series.get("^VVIX")), config.DAILY_FFILL_LIMIT),
        "^SKEW": (_clean_series(market.series.get("^SKEW")), config.DAILY_FFILL_LIMIT),
        "DX-Y.NYB": (_clean_series(market.series.get("DX-Y.NYB")), config.DAILY_FFILL_LIMIT),
        "^TNX": (_clean_series(market.series.get("^TNX")), config.DAILY_FFILL_LIMIT),
        "USDJPY=X": (_clean_series(market.series.get("USDJPY=X")), config.DAILY_FFILL_LIMIT),
        # Native FRED / liquidity series
        "net_liq_bil": (_col_or_empty(sources.lsi, "net_liq_bil", net_liq_cutoff), config.WEEKLY_FFILL_LIMIT),
        "LSI": (_col_or_empty(sources.lsi, "LSI", net_liq_cutoff), config.WEEKLY_FFILL_LIMIT),
        "reserves": (_col_or_empty(sources.liq_panel, "reserves", liq_dates.get("reserves")), config.WEEKLY_FFILL_LIMIT),
        "sofr": (_col_or_empty(sources.liq_panel, "sofr", liq_dates.get("sofr")), config.DAILY_FFILL_LIMIT),
        "iorb": (_col_or_empty(sources.liq_panel, "iorb", liq_dates.get("iorb")), config.DAILY_FFILL_LIMIT),
        "hy_oas": (_col_or_empty(sources.liq_panel, "hy_oas", liq_dates.get("hy_oas")), config.DAILY_FFILL_LIMIT),
        "dgs10": (_col_or_empty(sources.liq_panel, "dgs10", liq_dates.get("dgs10")), config.DAILY_FFILL_LIMIT),
        "dfii10": (_col_or_empty(sources.liq_panel, "dfii10", liq_dates.get("dfii10")), config.DAILY_FFILL_LIMIT),
        "t10y2y": (_col_or_empty(sources.liq_panel, "t10y2y", liq_dates.get("t10y2y")), config.DAILY_FFILL_LIMIT),
        "nfci": (_col_or_empty(sources.liq_panel, "nfci", liq_dates.get("nfci")), config.WEEKLY_FFILL_LIMIT),
        "baa10y": (_col_or_empty(sources.liq_panel, "baa10y", liq_dates.get("baa10y")), config.DAILY_FFILL_LIMIT),
        "aaa10y": (_col_or_empty(sources.liq_panel, "aaa10y", liq_dates.get("aaa10y")), config.DAILY_FFILL_LIMIT),
        "ig_oas": (_col_or_empty(sources.liq_panel, "ig_oas", liq_dates.get("ig_oas")), config.DAILY_FFILL_LIMIT),
        "ccc_oas": (_col_or_empty(sources.liq_panel, "ccc_oas", liq_dates.get("ccc_oas")), config.DAILY_FFILL_LIMIT),
        "bb_oas": (_col_or_empty(sources.liq_panel, "bb_oas", liq_dates.get("bb_oas")), config.DAILY_FFILL_LIMIT),
        "yen_fallback": (_col_or_empty(sources.yen, "USDJPY"), config.DAILY_FFILL_LIMIT),
        # SqueezeMetrics GEX & SPX
        "gex": (_col_or_empty(sources.opt_panel, "gex"), config.DAILY_FFILL_LIMIT),
    }

    # Add 11 GICS sector ETFs
    for sec in config.SECTOR_ETFS:
        raw_inputs[sec] = (_clean_series(market.series.get(sec)), config.DAILY_FFILL_LIMIT)

    # SPX: prefer native ^GSPC from market cache, fallback to legacy liq_panel/opt_panel
    gspc_s = raw_inputs["^GSPC"][0]
    if not gspc_s.empty:
        raw_inputs["SPX"] = (gspc_s, config.DAILY_FFILL_LIMIT)
    else:
        raw_inputs["SPX"] = (
            _col_or_empty(sources.liq_panel, "SPX", liq_dates.get("SPX"))
            if not _col_or_empty(sources.liq_panel, "SPX", liq_dates.get("SPX")).empty
            else _col_or_empty(sources.opt_panel, "spx_close"),
            config.DAILY_FFILL_LIMIT,
        )

    # USDJPY fallback if USDJPY=X is empty
    if raw_inputs["USDJPY=X"][0].empty and not raw_inputs["yen_fallback"][0].empty:
        raw_inputs["USDJPY=X"] = raw_inputs["yen_fallback"]

    aligned: Dict[str, pd.Series] = {}
    obs: Dict[str, pd.Series] = {}
    series_last_dates: Dict[str, Optional[str]] = {}

    for key, (raw_s, limit) in raw_inputs.items():
        if key == "yen_fallback":
            continue
        series_last_dates[key] = raw_s.index.max().strftime("%Y-%m-%d") if not raw_s.empty else None
        aligned[key], obs[key] = _align_to_calendar(raw_s, calendar, ffill_limit=limit)
        # Publication lag (fatal-1): value dated t is usable only at
        # t+lag trading days. obs_dates keep the true observation date,
        # so freshness accounting stays honest.
        lag = config.RELEASE_LAG_TRADING_DAYS.get(key, 0)
        if lag:
            aligned[key] = aligned[key].shift(lag)

    spy = aligned["SPY"]
    qqq = aligned["QQQ"]
    smh = aligned["SMH"]
    rsp = aligned["RSP"]
    iwm = aligned["IWM"]
    hyg = aligned["HYG"]
    ief = aligned["IEF"]
    vix = aligned["^VIX"]
    vix3m = aligned["^VIX3M"]
    vix9d = aligned["^VIX9D"]
    vvix = aligned["^VVIX"]
    skew = aligned["^SKEW"]
    dxy = aligned["DX-Y.NYB"]
    tnx = aligned["^TNX"]
    usdjpy = aligned["USDJPY=X"]

    net_liq = aligned["net_liq_bil"]
    lsi = aligned["LSI"]
    reserves = aligned["reserves"]
    sofr = aligned["sofr"]
    iorb = aligned["iorb"]
    hy_oas = aligned["hy_oas"]
    gex = aligned["gex"]

    spy_rv20 = _realized_vol_20d(spy)
    smh_rv20 = _realized_vol_20d(smh)
    hyg_ief_ratio = hyg / ief.replace(0.0, np.nan)
    hyg_ief_log = np.log(hyg_ief_ratio.where(hyg_ief_ratio > 0))
    smh_spy_ratio = smh / spy.replace(0.0, np.nan)
    smh_spy_log = np.log(smh_spy_ratio.where(smh_spy_ratio > 0))
    qqq_spy_log = np.log((qqq / spy).where((qqq > 0) & (spy > 0)))

    # True Breadth T3: 11 S&P GICS sectors % above MA50 & MA100 (average)
    sec_above50_list, sec_above100_list, sec_obs_list = [], [], []
    for sec in config.SECTOR_ETFS:
        s_px = aligned[sec]
        if s_px.dropna().empty:
            continue
        ma50 = s_px.rolling(50, min_periods=40).mean()
        ma100 = s_px.rolling(100, min_periods=80).mean()
        sec_above50_list.append((s_px > ma50).where(s_px.notna() & ma50.notna()).astype("float64"))
        sec_above100_list.append((s_px > ma100).where(s_px.notna() & ma100.notna()).astype("float64"))
        sec_obs_list.append(obs[sec])

    if sec_above50_list:
        sec_pct50 = pd.concat(sec_above50_list, axis=1).mean(axis=1) * 100.0
        sec_pct100 = pd.concat(sec_above100_list, axis=1).mean(axis=1) * 100.0
        t3_sector_breadth = (sec_pct50 + sec_pct100) / 2.0
        t3_obs = pd.concat(sec_obs_list, axis=1).max(axis=1)
    else:
        sec_pct50 = pd.Series(np.nan, index=calendar, dtype="float64")
        sec_pct100 = pd.Series(np.nan, index=calendar, dtype="float64")
        t3_sector_breadth = pd.Series(np.nan, index=calendar, dtype="float64")
        t3_obs = pd.Series(pd.NaT, index=calendar, dtype="datetime64[ns]")

    # True Breadth T4: 4 Major Indices (SPX/NDX/IXIC/IWM) x (MA20/MA50/MA100) composite % above MA
    idx_ma_flags, idx_obs_list = [], []
    for bidx in config.BREADTH_INDICES:
        b_px = aligned[bidx]
        if b_px.dropna().empty:
            continue
        for win, minp in ((20, 15), (50, 40), (100, 80)):
            ma = b_px.rolling(win, min_periods=minp).mean()
            idx_ma_flags.append((b_px > ma).where(b_px.notna() & ma.notna()).astype("float64"))
        idx_obs_list.append(obs[bidx])

    if idx_ma_flags:
        t4_index_breadth = pd.concat(idx_ma_flags, axis=1).mean(axis=1) * 100.0
        t4_obs = _min_obs_dates(*idx_obs_list)
    else:
        t4_index_breadth = pd.Series(np.nan, index=calendar, dtype="float64")
        t4_obs = pd.Series(pd.NaT, index=calendar, dtype="datetime64[ns]")

    raw_dict: Dict[str, pd.Series] = {
        # L: Liquidity
        "L1": net_liq.pct_change(63, fill_method=None) * 100.0,
        "L2": lsi,
        "L3": reserves.pct_change(63, fill_method=None) * 100.0,
        "L4": ((sofr - iorb) * 100.0).rolling(20, min_periods=10).mean(),
        # V: Volatility structure
        "V1": np.log(vix.where(vix > 0)),
        "V2": vix / vix3m.replace(0.0, np.nan),
        "V3": vix9d / vix.replace(0.0, np.nan),
        "V4": vvix,
        "V5": vix - spy_rv20,
        "V6": skew,
        "V7": gex / 1e9,
        # C: Credit
        "C1": hyg_ief_log.diff(63) * 100.0,
        "C2": hyg_ief_log.diff(20) * 100.0,
        "C3": hy_oas.diff(20) * 100.0,
        # T: Trend & Breadth
        "T1": (spy / spy.rolling(200, min_periods=150).mean() - 1.0) * 100.0,
        "T2": spy.pct_change(63, fill_method=None) * 100.0,
        "T3": t3_sector_breadth,
        "T4": t4_index_breadth,
        "T5": (spy / spy.rolling(252, min_periods=63).max() - 1.0) * 100.0,
        # M: Macro / Cross-asset
        "M1": usdjpy.pct_change(21, fill_method=None) * 100.0,
        "M2": dxy.pct_change(21, fill_method=None) * 100.0,
        "M3": tnx.diff(21),
        # S: AI / Semiconductor leadership
        "S1": smh_spy_log.diff(63) * 100.0,
        "S2": (smh / smh.rolling(200, min_periods=150).mean() - 1.0) * 100.0,
        "S3": qqq_spy_log.diff(63) * 100.0,
        "S4": smh_rv20,
    }

    obs_dict: Dict[str, pd.Series] = {
        "L1": obs["net_liq_bil"],
        "L2": obs["LSI"],
        "L3": obs["reserves"],
        "L4": _min_obs_dates(obs["sofr"], obs["iorb"]),
        "V1": obs["^VIX"],
        "V2": _min_obs_dates(obs["^VIX"], obs["^VIX3M"]),
        "V3": _min_obs_dates(obs["^VIX9D"], obs["^VIX"]),
        "V4": obs["^VVIX"],
        "V5": _min_obs_dates(obs["^VIX"], obs["SPY"]),
        "V6": obs["^SKEW"],
        "V7": obs["gex"],
        "C1": _min_obs_dates(obs["HYG"], obs["IEF"]),
        "C2": _min_obs_dates(obs["HYG"], obs["IEF"]),
        "C3": obs["hy_oas"],
        "T1": obs["SPY"],
        "T2": obs["SPY"],
        "T3": t3_obs,
        "T4": t4_obs,
        "T5": obs["SPY"],
        "M1": obs["USDJPY=X"],
        "M2": obs["DX-Y.NYB"],
        "M3": obs["^TNX"],
        "S1": _min_obs_dates(obs["SMH"], obs["SPY"]),
        "S2": obs["SMH"],
        "S3": _min_obs_dates(obs["QQQ"], obs["SPY"]),
        "S4": obs["SMH"],
    }

    raw_df = pd.DataFrame(raw_dict, index=calendar)
    obs_df = pd.DataFrame(obs_dict, index=calendar)

    aux = {
        "SPY": spy,
        "SPX": aligned["SPX"] if not aligned["SPX"].dropna().empty else spy * 10.0,
        "QQQ": qqq,
        "SMH": smh,
        "IWM": iwm,
        "VIX": vix,
        "VIX3M": vix3m,
        "VIX_VIX3M": raw_dict["V2"],
        "HYG_IEF": hyg_ief_ratio,
        "SMH_SPY": smh_spy_ratio,
        "USDJPY": usdjpy,
        "net_liq_bil": net_liq,
        "SPY_200DMA": spy.rolling(200, min_periods=150).mean(),
        "SMH_50DMA": smh.rolling(50, min_periods=40).mean(),
        "VIX_3Y_PCT": vix.rolling(config.Z_WINDOW, min_periods=252).apply(
            lambda a: float(np.sum(a <= a[-1]) / len(a) * 100.0), raw=True
        ),
        "net_liq_4w_chg": net_liq.pct_change(20, fill_method=None) * 100.0,
        # Phase 3 high-value forward macro & granular credit series
        "DGS10": aligned["dgs10"],
        "DFII10": aligned["dfii10"],
        "T10Y2Y": aligned["t10y2y"],
        "NFCI": aligned["nfci"],
        "BAA10Y": aligned["baa10y"],
        "BAA_AAA": aligned["baa10y"] - aligned["aaa10y"],
        "IG_OAS": aligned["ig_oas"],
        "CCC_BB": aligned["ccc_oas"] - aligned["bb_oas"],
    }

    val_bundle = valuation.build_valuation_bundle(
        calendar=calendar,
        prices=aux,
        fred_panel=sources.liq_panel,
        asof_date=calendar[-1].strftime("%Y-%m-%d"),
        offline=True,
    )
    for vcol in val_bundle.daily.columns:
        aux[f"VAL_{vcol}"] = val_bundle.daily[vcol]

    return IndicatorBundle(
        calendar=calendar,
        raw=raw_df,
        obs_dates=obs_df,
        series_last_dates=series_last_dates,
        aux=aux,
        valuation=val_bundle,
    )
