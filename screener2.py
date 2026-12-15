#!/usr/bin/env python3
"""
S&P 500 Correction Screener: profitable S&P 500 companies 35%+ below their 52-week high.

Setup:   pip install -U yfinance pandas lxml requests
Run:     python screener6.py                  (S&P 500 universe from Wikipedia)
         python screener6.py --tickers my.txt (custom ticker list, annotated with S&P info)
         python screener6.py --refresh        (ignore saved data, download everything again)
         python screener6.py --no-open        (don't open the webpage automatically)
Output:  screener_results.html (webpage) + screener_results.csv

Optional: create holdings.txt next to this script (tickers separated by commas or
new lines) and those stocks get a star in the webpage.
"""
import argparse
import datetime
import hashlib
import html
import io
import json
import math
import sys
import time
import webbrowser
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

# ----------------------------- THE GATE (edit me) -----------------------------
MIN_DROP = 0.35          # at least this far below the 52-week high
MIN_MCAP = 0.0           # optional market cap floor, USD (0 = no floor for S&P 500)
MIN_ADV = 0.0            # optional avg daily dollar volume floor, USD
# Cache: how long saved data is reused before it's downloaded again
CACHE_DIR = Path(".screener_cache")
CACHE_VERSION = "v5_sp500_vol"
PRICE_TTL_HOURS = 12     # price/drawdown/HV/volume data
FUND_TTL_DAYS = 7        # fundamentals
UNIVERSE_TTL_DAYS = 7    # S&P 500 list from Wikipedia
LAST_RUN_FILE = CACHE_DIR / "last_run_tickers.json"
# Soft checks: don't exclude, just flag
MIN_FCF_YEARS = 4        # flag if FCF was positive in fewer than this many of the last 4 fiscal years
MAX_DEBT_TO_EQUITY = 2.0 # flag if debt/equity is above this
MAX_SBC_PCT_REV = 0.15   # flag if stock comp is above this share of revenue
HOLDINGS_FILE = "holdings.txt"
# ------------------------------------------------------------------------------


# ------------------------------- small helpers --------------------------------
def _num(x):
    """Float or None (rejects NaN, infinity and strings like 'Infinity')."""
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _fresh(path, max_hours):
    """True if the file exists and is younger than max_hours."""
    try:
        age = datetime.datetime.now().timestamp() - Path(path).stat().st_mtime
        return age < max_hours * 3600
    except OSError:
        return False


def money(x):
    if x is None or pd.isna(x):
        return ""
    return f"{x/1e9:,.2f}B" if abs(x) >= 1e9 else f"{x/1e6:,.0f}M"


def shares_fmt(x):
    if x is None or pd.isna(x):
        return ""
    ax = abs(float(x))
    if ax >= 1e9:
        return f"{x/1e9:,.2f}B"
    if ax >= 1e6:
        return f"{x/1e6:,.2f}M"
    if ax >= 1e3:
        return f"{x/1e3:,.0f}K"
    return f"{x:,.0f}"


def load_holdings():
    p = Path(HOLDINGS_FILE)
    if not p.exists():
        return set()
    txt = p.read_text().replace(",", " ").replace("*", " ")
    return {w.strip().upper().replace(".", "-") for w in txt.split() if w.strip()}


def load_last_run():
    if not LAST_RUN_FILE.exists():
        return None
    try:
        return set(json.loads(LAST_RUN_FILE.read_text()))
    except Exception:
        return None


def save_last_run(tickers):
    CACHE_DIR.mkdir(exist_ok=True)
    LAST_RUN_FILE.write_text(json.dumps(sorted(set(tickers))))


# ---------------------------- S&P 500 universe --------------------------------
def fetch_sp500_meta():
    """Fetch S&P 500 constituents (name, sector, sub_industry) from Wikipedia."""
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0 (SP500CorrectionScreener/1.0)"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text))
    df = tables[0]
    meta = {}
    for _, row in df.iterrows():
        raw_sym = str(row["Symbol"]).strip().upper()
        sym = raw_sym.replace(".", "-")
        meta[sym] = {
            "name": str(row.get("Security", "")).strip(),
            "sector": str(row.get("GICS Sector", "")).strip(),
            "sub_industry": str(row.get("GICS Sub-Industry", "")).strip(),
        }
    return meta


def cached_sp500_meta(refresh):
    f = CACHE_DIR / "sp500_meta.json"
    if not refresh and _fresh(f, UNIVERSE_TTL_DAYS * 24):
        try:
            data = json.loads(f.read_text())
            print("  using cached S&P 500 constituents")
            return data
        except Exception:
            pass
    try:
        meta = fetch_sp500_meta()
        if meta:
            CACHE_DIR.mkdir(exist_ok=True)
            f.write_text(json.dumps(meta, indent=2))
            return meta
    except Exception as e:
        print(f"  Wikipedia fetch failed ({e}), checking fallback cache...")
        if f.exists():
            return json.loads(f.read_text())
        raise
    return {}


# ---------------------------- stage 1: price data ------------------------------
NUMERIC_PX = [
    "price", "high52", "below_high", "adv", "volume", "avg_vol_63d", "vol_ratio",
    "above_low", "days_since_peak", "ret_1m", "ret_3m", "ret_1y", "hv30", "vol_1y"
]


def _parse_prices(df, t):
    d = df[t] if isinstance(df.columns, pd.MultiIndex) else df
    d = d.dropna(subset=["Close"])
    if len(d) < 100:
        return None
    high = float(d["High"].max())
    low = float(d["Low"].min())
    price = float(d["Close"].iloc[-1])
    adv = float((d["Close"] * d["Volume"]).tail(63).mean())
    vol_series = d["Volume"].dropna() if "Volume" in d.columns else pd.Series(dtype=float)
    last_vol = float(vol_series.iloc[-1]) if len(vol_series) >= 1 else None
    avg_vol_63d = float(vol_series.tail(63).mean()) if len(vol_series) >= 5 else None
    vol_ratio = (last_vol / avg_vol_63d) if (last_vol is not None and avg_vol_63d and avg_vol_63d > 0) else None
    peak_date = d["High"].idxmax()

    rets = d["Close"].pct_change().dropna()
    vol_1y = float(rets.std() * math.sqrt(252)) if len(rets) > 20 else None
    hv30 = float(rets.tail(30).std() * math.sqrt(252)) if len(rets) >= 20 else None
    ret_1y = float(price / d["Close"].iloc[0] - 1) if d["Close"].iloc[0] else None

    spark = [round(float(v), 2) for v in d["Close"].iloc[::5]]
    if len(d) % 5 != 1:
        spark.append(round(float(price), 2))

    return dict(
        price=price,
        high52=high,
        below_high=price / high - 1,
        adv=adv,
        volume=last_vol,
        avg_vol_63d=avg_vol_63d,
        vol_ratio=vol_ratio,
        above_low=price / low - 1,
        days_since_peak=(d.index[-1] - peak_date).days,
        ret_1m=float(price / d["Close"].iloc[-22] - 1) if len(d) >= 22 else None,
        ret_3m=float(price / d["Close"].iloc[-64] - 1) if len(d) >= 64 else None,
        ret_1y=ret_1y,
        hv30=hv30,
        vol_1y=vol_1y,
        spark=spark,
    )


def price_stage(tickers):
    """Drawdown from 52-wk high (split-adjusted), liquidity, volume, volatility & sparklines."""
    rows = {}
    all_symbols = sorted(set(tickers) | {"^GSPC", "^VIX"})
    for i in range(0, len(all_symbols), 100):
        chunk = all_symbols[i:i + 100]
        print(f"  prices {min(i + 100, len(all_symbols))}/{len(all_symbols)}", end="\r")
        try:
            df = yf.download(chunk, period="1y", auto_adjust=True,
                             group_by="ticker", progress=False, threads=True)
        except Exception:
            continue
        for t in chunk:
            try:
                r = _parse_prices(df, t)
                if r:
                    rows[t] = r
            except Exception:
                continue

    missing = [t for t in all_symbols if t not in rows]
    if missing:
        print(f"\n  retrying {len(missing)} tickers one by one...")
    for t in missing:
        for _ in range(2):
            try:
                df = yf.download([t], period="1y", auto_adjust=True,
                                 group_by="ticker", progress=False, threads=True)
                r = _parse_prices(df, t)
                if r:
                    rows[t] = r
                break
            except Exception:
                time.sleep(1)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame.from_dict(rows, orient="index")


def cached_prices(tickers, refresh):
    key = hashlib.md5(",".join(sorted(tickers)).encode()).hexdigest()[:10]
    f = CACHE_DIR / f"prices_{CACHE_VERSION}_{key}.pkl"
    if not refresh and _fresh(f, PRICE_TTL_HOURS):
        try:
            px = pd.read_pickle(f)
            print("  using cached prices")
            return px
        except Exception:
            pass
    px = price_stage(tickers)
    if px.empty:
        return px
    for c in NUMERIC_PX:
        if c in px.columns:
            px[c] = pd.to_numeric(px[c])
    CACHE_DIR.mkdir(exist_ok=True)
    px.to_pickle(f)
    return px


# -------------------------- stage 2: fundamentals & IV -------------------------
def ttm(df, names, n=4):
    """Sum of the latest n quarters for the first matching row name."""
    if df is None or df.empty:
        return None
    for name in names:
        if name in df.index:
            s = df.loc[name].dropna().iloc[:n]
            if len(s) == n:
                return float(s.sum())
    return None


def _get_df(tk, attr, tries=3):
    for i in range(tries):
        try:
            df = getattr(tk, attr)
            if df is not None and not df.empty:
                return df
        except Exception:
            pass
        time.sleep(1.2 * (i + 1))
    return None


def _get_mcap(tk, info, price):
    try:
        fi = tk.fast_info
        for k in ("market_cap", "marketCap"):
            try:
                v = fi[k]
                if v:
                    return float(v)
            except Exception:
                pass
    except Exception:
        pass
    if _num(info.get("marketCap")):
        return float(info["marketCap"])
    if _num(info.get("sharesOutstanding")):
        return float(info["sharesOutstanding"]) * float(price)
    return None


_FX = {}


def fx_rate(src, dst):
    if src == dst:
        return 1.0
    if (src, dst) in _FX:
        return _FX[(src, dst)]
    rate = None
    try:
        h = yf.Ticker(f"{src}{dst}=X").history(period="5d")
        if not h.empty:
            rate = _num(h["Close"].dropna().iloc[-1])
    except Exception:
        pass
    _FX[(src, dst)] = rate
    return rate


def _next_earnings(tk, info):
    """Return YYYY-MM-DD of next upcoming earnings if available."""
    ts = _num(info.get("earningsTimestampStart")) or _num(info.get("earningsTimestamp"))
    if ts and ts > datetime.datetime.now().timestamp() - 86400:
        return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
    try:
        cal = tk.calendar
        if isinstance(cal, dict) and "Earnings Date" in cal:
            dates = cal["Earnings Date"]
            if dates:
                d0 = dates[0]
                return d0.strftime("%Y-%m-%d") if hasattr(d0, "strftime") else str(d0)[:10]
    except Exception:
        pass
    return ""


def _atm_iv(tk, price):
    """Fetch ~30-day ATM Implied Volatility from the option chain."""
    try:
        exps = tk.options
        if not exps:
            return None
        today = datetime.date.today()
        best_exp = None
        best_diff = 9999
        for e in exps:
            try:
                dt = datetime.date.fromisoformat(e)
                days = (dt - today).days
                if days >= 7:
                    diff = abs(days - 30)
                    if diff < best_diff:
                        best_diff = diff
                        best_exp = e
            except ValueError:
                continue
        if not best_exp:
            best_exp = exps[0]
        chain = tk.option_chain(best_exp)
        ivs = []
        for side in (chain.calls, chain.puts):
            if side is not None and not side.empty and "impliedVolatility" in side.columns:
                valid = side[side["impliedVolatility"] > 0.005].copy()
                if not valid.empty:
                    valid["dist"] = (valid["strike"] - price).abs()
                    atm_row = valid.sort_values("dist").iloc[0]
                    iv = _num(atm_row["impliedVolatility"])
                    if iv and 0.01 < iv < 5.0:
                        ivs.append(iv)
        return float(sum(ivs) / len(ivs)) if ivs else None
    except Exception:
        return None


def fundamentals(t, price):
    tk = yf.Ticker(t)
    info = {}
    try:
        info = tk.info or {}
    except Exception:
        pass
    qinc = _get_df(tk, "quarterly_income_stmt")
    qcf = _get_df(tk, "quarterly_cashflow")
    acf = _get_df(tk, "cashflow")

    fcf = ttm(qcf, ["Free Cash Flow"])
    if fcf is None:
        ocf = ttm(qcf, ["Operating Cash Flow",
                        "Cash Flow From Continuing Operating Activities"])
        capex = ttm(qcf, ["Capital Expenditure"])
        if ocf is not None and capex is not None:
            fcf = ocf + capex
    ni = ttm(qinc, ["Net Income", "Net Income Common Stockholders",
                    "Net Income Continuous Operations"])
    opinc = ttm(qinc, ["Operating Income"])
    sbc = ttm(qcf, ["Stock Based Compensation"])
    rev = ttm(qinc, ["Total Revenue", "Operating Revenue"])

    repurch = ttm(qcf, ["Repurchase Of Capital Stock", "Common Stock Repurchased"])
    issuance = ttm(qcf, ["Issuance Of Capital Stock", "Common Stock Issued"])
    divs_paid = ttm(qcf, ["Cash Dividends Paid", "Common Stock Dividend Paid"])
    net_buybacks = (-repurch if repurch is not None else 0.0) - (issuance if issuance is not None else 0.0)
    cash_divs = (-divs_paid if divs_paid is not None else 0.0)
    sh_payout = (net_buybacks + cash_divs) if (repurch is not None or divs_paid is not None) else None

    rev_growth = None
    if qinc is not None:
        for row in ("Total Revenue", "Operating Revenue"):
            if row in qinc.index:
                s = qinc.loc[row].dropna()
                if len(s) >= 5 and s.iloc[4]:
                    rev_growth = float(s.iloc[0] / s.iloc[4] - 1)
                    break
    if rev_growth is None:
        rev_growth = _num(info.get("revenueGrowth"))
    if rev_growth is None:
        ainc = _get_df(tk, "income_stmt")
        if ainc is not None:
            for row in ("Total Revenue", "Operating Revenue"):
                if row in ainc.index:
                    s = ainc.loc[row].dropna()
                    if len(s) >= 2 and s.iloc[1]:
                        rev_growth = float(s.iloc[0] / s.iloc[1] - 1)
                        break

    fcf_years = None
    if acf is not None and "Free Cash Flow" in acf.index:
        s = acf.loc["Free Cash Flow"].dropna().iloc[:4]
        if len(s):
            fcf_years = f"{int((s > 0).sum())}/{len(s)}"

    fin_ccy, trade_ccy = info.get("financialCurrency"), info.get("currency")
    fx_note = None
    if fin_ccy and trade_ccy and fin_ccy != trade_ccy:
        rate = fx_rate(fin_ccy, trade_ccy)
        if rate:
            fcf, ni, opinc, sbc, rev, sh_payout = [
                None if v is None else v * rate
                for v in (fcf, ni, opinc, sbc, rev, sh_payout)
            ]
            fx_note = f"reports in {fin_ccy}, converted"
        else:
            fcf = ni = opinc = sbc = rev = sh_payout = None
            fx_note = f"reports in {fin_ccy}, no FX rate"

    d2e = _num(info.get("debtToEquity"))
    trailing_eps = _num(info.get("trailingEps"))
    fwd_eps = _num(info.get("forwardEps"))
    eps_growth = _num(info.get("earningsGrowth"))
    if eps_growth is None and trailing_eps and trailing_eps > 0 and fwd_eps:
        eps_growth = fwd_eps / trailing_eps - 1

    peg = _num(info.get("pegRatio"))
    short_pct = _num(info.get("shortPercentOfFloat"))
    beta = _num(info.get("beta"))
    atm_iv = _atm_iv(tk, price)

    return dict(
        name=info.get("shortName") or info.get("longName") or "",
        mcap=_get_mcap(tk, info, price),
        ttm_fcf=fcf,
        ttm_ni=ni,
        ttm_opinc=opinc,
        ttm_sbc=sbc,
        ttm_rev=rev,
        sh_payout=sh_payout,
        rev_growth=rev_growth,
        eps_growth=eps_growth,
        trailing_eps=trailing_eps,
        fwd_eps=fwd_eps,
        peg_raw=peg if peg and peg > 0 else None,
        fcf_pos_years=fcf_years,
        sector=info.get("sector") or "",
        industry=info.get("industry") or "",
        fwd_pe_raw=_num(info.get("forwardPE")),
        target_mean=_num(info.get("targetMeanPrice")),
        d2e=d2e / 100 if d2e is not None else None,
        short_pct=short_pct,
        beta=beta,
        atm_iv=atm_iv,
        next_earnings=_next_earnings(tk, info),
        fx_note=fx_note,
    )


def cached_fundamentals(t, price, refresh):
    f = CACHE_DIR / f"fund_{CACHE_VERSION}" / f"{t}.json"
    if not refresh and _fresh(f, FUND_TTL_DAYS * 24):
        try:
            d = json.loads(f.read_text())
            shares = d.pop("shares", None)
            d["mcap"] = shares * price if shares else None
            return d, True
        except Exception:
            pass
    d = fundamentals(t, price)
    if all(d[k] is not None for k in ("mcap", "ttm_fcf", "ttm_ni", "rev_growth")):
        f.parent.mkdir(parents=True, exist_ok=True)
        save = dict(d)
        save["shares"] = d["mcap"] / price
        save.pop("mcap")
        f.write_text(json.dumps(save))
    return d, False


def add_derived(r, sp500_ret_1y, sector_dd_map):
    mcap, fcf, ni, rev = r["mcap"], r["ttm_fcf"], r["ttm_ni"], r.get("ttm_rev")
    sbc, opinc = r.get("ttm_sbc"), r.get("ttm_opinc")
    price = r["price"]

    r["pe"] = mcap / ni
    r["fcf_yield"] = fcf / mcap
    r["sh_yield"] = r["sh_payout"] / mcap if r.get("sh_payout") is not None else None
    r["fcf_margin"] = fcf / rev if rev else None
    r["sbc_pct_rev"] = sbc / rev if (rev and sbc is not None) else None
    r["op_margin"] = opinc / rev if (rev and opinc is not None) else None

    fwd_eps = r.get("fwd_eps")
    if fwd_eps and fwd_eps > 0:
        r["fwd_pe"] = price / fwd_eps
    else:
        raw_fpe = r.get("fwd_pe_raw")
        r["fwd_pe"] = raw_fpe if (raw_fpe and raw_fpe > 0) else None

    if r.get("peg_raw"):
        r["fwd_peg"] = r["peg_raw"]
    elif r["fwd_pe"] and r.get("eps_growth") and r["eps_growth"] > 0.01:
        r["fwd_peg"] = r["fwd_pe"] / (r["eps_growth"] * 100.0)
    else:
        r["fwd_peg"] = None

    tm = r.get("target_mean")
    r["target_upside"] = tm / price - 1 if tm else None

    r["vs_sp500"] = (r["ret_1y"] - sp500_ret_1y) if (r.get("ret_1y") is not None and sp500_ret_1y is not None) else None
    r["sector_dd"] = sector_dd_map.get(r.get("sector"))

    iv, hv = r.get("atm_iv"), r.get("hv30")
    r["iv_hv"] = (iv / hv) if (iv and hv and hv > 0.01) else None


def flags(r):
    f = []
    opinc, ni = r["ttm_opinc"], r["ttm_ni"]
    if opinc is not None and opinc <= 0:
        f.append("op income <= 0")
    if opinc and opinc > 0 and ni > 1.5 * opinc:
        f.append("NI >> op income (one-offs?)")
    if r["ttm_sbc"] is not None and r["ttm_fcf"] - r["ttm_sbc"] <= 0:
        f.append("FCF - SBC <= 0")
    elif r["sbc_pct_rev"] is not None and r["sbc_pct_rev"] > MAX_SBC_PCT_REV:
        f.append(f"SBC {r['sbc_pct_rev']:.0%} of rev")
    if r["fcf_pos_years"]:
        pos, tot = map(int, r["fcf_pos_years"].split("/"))
        if pos < min(MIN_FCF_YEARS, tot):
            f.append(f"FCF+ only {r['fcf_pos_years']} yrs")
    if r["d2e"] is not None and r["d2e"] > MAX_DEBT_TO_EQUITY:
        f.append(f"D/E {r['d2e']:.1f}x")
    if r.get("fx_note"):
        f.append(r["fx_note"])
    return "; ".join(f)


# ------------------------------- webpage output --------------------------------
HTML_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>S&amp;P 500 Correction Screener</title>
<style>
:root{
  --bg:#f8fafc;--card:#ffffff;--fg:#0f172a;--muted:#64748b;--line:#e2e8f0;
  --head:#f1f5f9;--hover:#f8fafc;--accent:#2563eb;--accent-soft:#eff6ff;
  --good:#059669;--good-bg:#ecfdf5;--bad:#dc2626;--bad-bg:#fef2f2;
  --warn:#fffbeb;--warn-border:#fde68a;--warnfg:#92400e;
  --new-bg:#dbeafe;--new-fg:#1d4ed8;--shadow:0 1px 3px rgba(15,23,42,.06),0 1px 2px rgba(15,23,42,.04);
  --tip-bg:#0f172a;--tip-fg:#f8fafc;--tip-border:#334155;
}
@media (prefers-color-scheme:dark){
  :root{
    --bg:#0b1120;--card:#111827;--fg:#f1f5f9;--muted:#94a3b8;--line:#1e293b;
    --head:#1e293b;--hover:#172033;--accent:#3b82f6;--accent-soft:#172554;
    --good:#34d399;--good-bg:#064e3b;--bad:#f87171;--bad-bg:#450a0a;
    --warn:#292111;--warn-border:#78350f;--warnfg:#fbbf24;
    --new-bg:#1e3a8a;--new-fg:#93c5fd;--shadow:0 1px 3px rgba(0,0,0,.4);
    --tip-bg:#f8fafc;--tip-fg:#0f172a;--tip-border:#cbd5e1;
  }
}
*{box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Inter,sans-serif;background:var(--bg);color:var(--fg);margin:0;padding:24px 28px;line-height:1.45}
.header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:12px;margin-bottom:18px}
h1{font-size:22px;font-weight:700;letter-spacing:-0.02em;margin:0}
.sub{color:var(--muted);font-size:13px;margin-top:3px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin-bottom:18px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;box-shadow:var(--shadow);cursor:help;transition:border-color .15s}
.kpi:hover{border-color:var(--accent)}
.kpi-lbl{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
.kpi-val{font-size:20px;font-weight:700;margin-top:4px;font-variant-numeric:tabular-nums}
.kpi-sub{font-size:11.5px;color:var(--muted);margin-top:2px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;box-shadow:var(--shadow);margin-bottom:16px}
.bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.bar+.bar{margin-top:10px;padding-top:10px;border-top:1px solid var(--line)}
.chip{background:var(--accent-soft);border:1px solid transparent;border-radius:999px;padding:4px 11px;font-size:12px;font-weight:500;cursor:pointer;color:var(--accent);transition:all .15s}
.chip:hover,.chip.active{background:var(--accent);color:#fff}
.chip.clear{background:transparent;border-color:var(--line);color:var(--muted)}
.chip.clear:hover{color:var(--fg);border-color:var(--muted)}
.col-btn{background:var(--head);border:1px solid var(--line);border-radius:7px;padding:4px 10px;font-size:12px;font-weight:600;color:var(--fg);cursor:pointer;transition:all .15s}
.col-btn.on{background:var(--accent-soft);border-color:var(--accent);color:var(--accent)}
.col-btn.off{opacity:0.55}
.slider-box{display:inline-flex;align-items:center;gap:8px;font-size:12.5px;background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:5px 10px}
.slider-box input[type=range]{accent-color:var(--accent);cursor:pointer;width:110px}
.slider-val{font-weight:700;color:var(--accent);min-width:42px;font-variant-numeric:tabular-nums}
input[type=text]{padding:7px 12px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--fg);font-size:13px;min-width:240px;outline:none}
input[type=text]:focus{border-color:var(--accent)}
button.act{padding:7px 12px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg);font-size:13px;font-weight:500;cursor:pointer}
button.act:hover{background:var(--head)}
label.toggle{display:inline-flex;align-items:center;gap:6px;font-size:13px;color:var(--fg);cursor:pointer;user-select:none;padding:4px 6px;border-radius:6px}
label.toggle:hover{background:var(--head)}
.group-lbl{font-size:11.5px;font-weight:700;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);margin-right:2px}
.table-card{background:var(--card);border:1px solid var(--line);border-radius:12px;box-shadow:var(--shadow);overflow:hidden}
.wrap{overflow-x:auto;max-height:74vh}
table{border-collapse:separate;border-spacing:0;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
th,td{padding:9px 11px;border-bottom:1px solid var(--line);white-space:nowrap;text-align:left}
td.num,th.num{text-align:right}
th{background:var(--head);color:var(--muted);font-weight:600;font-size:11.5px;text-transform:uppercase;letter-spacing:.03em;cursor:pointer;position:sticky;top:0;z-index:2;user-select:none;border-bottom:1px solid var(--line)}
th:hover{color:var(--fg)}
th[data-hint] .th-lbl{border-bottom:1px dotted var(--muted);padding-bottom:1px}
th[data-hint]:hover .th-lbl{border-bottom-color:var(--accent)}
th.sticky-1,td.sticky-1{position:sticky;left:0;z-index:1;background:inherit}
th.sticky-2,td.sticky-2{position:sticky;left:86px;z-index:1;background:inherit;border-right:1px solid var(--line)}
th.sticky-1,th.sticky-2{z-index:3;background:var(--head)}
tbody tr{background:var(--card);transition:background .1s}
tbody tr:hover{background:var(--hover)}
tbody tr.warn{background:var(--warn)}
tbody tr.warn:hover{filter:brightness(0.98)}
td.company{max-width:170px;overflow:hidden;text-overflow:ellipsis;font-weight:500}
td.subind{max-width:165px;overflow:hidden;text-overflow:ellipsis;color:var(--muted);font-size:12px}
td.flag{white-space:normal;min-width:210px;color:var(--warnfg);font-size:12px;font-weight:500}
td svg{vertical-align:middle;display:block}
a.tk{color:var(--accent);font-weight:700;text-decoration:none;font-size:13px}
a.tk:hover{text-decoration:underline}
.badge{display:inline-block;padding:1px 6px;border-radius:5px;font-size:10.5px;font-weight:700;letter-spacing:.02em;margin-left:5px;vertical-align:middle}
.badge-new{background:var(--new-bg);color:var(--new-fg)}
.badge-star{color:#f59e0b;font-size:13px;margin-left:3px}
.pill{display:inline-block;padding:2px 7px;border-radius:6px;font-weight:600;font-size:12px}
.pill-good{background:var(--good-bg);color:var(--good)}
.pill-bad{background:var(--bad-bg);color:var(--bad)}
details{margin-top:20px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 16px;box-shadow:var(--shadow)}
summary{cursor:pointer;font-weight:600;font-size:13.5px;color:var(--fg)}
.dropped{margin-top:12px;font-size:12.5px;color:var(--muted)}
.note{color:var(--muted);font-size:12px;margin-top:16px}

/* Floating Bubble Tooltip */
#tip{
  position:fixed;z-index:9999;max-width:290px;padding:9px 12px;border-radius:8px;
  background:var(--tip-bg);color:var(--tip-fg);border:1px solid var(--tip-border);
  font-size:12px;line-height:1.45;font-weight:400;text-transform:none;letter-spacing:normal;
  box-shadow:0 10px 25px -5px rgba(0,0,0,.35);pointer-events:none;
  opacity:0;transform:translateY(4px);transition:opacity .14s ease,transform .14s ease;
}
#tip.show{opacity:1;transform:translateY(0)}
#tip strong{display:block;font-size:12px;font-weight:700;margin-bottom:2px;color:var(--accent)}
@media (prefers-color-scheme:light){#tip strong{color:#60a5fa}}
#tip::after{
  content:"";position:absolute;left:var(--arrow-x,50%);transform:translateX(-50%);
  border:6px solid transparent;
}
#tip.below::after{bottom:100%;border-bottom-color:var(--tip-bg)}
#tip.above::after{top:100%;border-top-color:var(--tip-bg)}
</style></head><body>
<div class="header">
  <div>
    <h1>S&amp;P 500 Correction Screener</h1>
    <div class="sub">__SUB__</div>
  </div>
</div>
<div class="kpis">__KPIS__</div>
<div class="panel">
  <div class="bar" data-hint="Sector Filter|Click a GICS sector pill to show only stocks in that sector. Click Reset to view all.">__CHIPS__</div>
  <div class="bar">
    <input type="text" id="q" placeholder="Filter by ticker, company, sector, sub-industry or flag..." oninput="filt()" data-hint="Quick Search|Type any ticker, company name, industry, or flag keyword to filter rows instantly.">
    <div class="slider-box" data-hint="Drawdown Depth Slider|Shows only stocks down at least this far from their 52-week high (e.g., 50% filters to -50.0% or deeper).">
      <span>Min drop:</span>
      <input type="range" id="ddSlider" min="__SLIDER_MIN__" max="85" step="1" value="__SLIDER_MIN__" oninput="onSlide()" onchange="onSlide()">
      <span class="slider-val" id="ddVal">__SLIDER_MIN__%</span>
    </div>
    <label class="toggle" data-hint="Rich Option Premiums|Shows only stocks where IV/HV &ge; 1.15x, meaning implied option volatility is elevated relative to recent 30-day realized movement."><input type="checkbox" id="richIv" onchange="filt()"> Rich IV (IV/HV &ge; 1.15x)</label>
    <label class="toggle" data-hint="Clean Filter|Hides rows that triggered accounting, stock-based comp, or leverage warning flags."><input type="checkbox" id="clean" onchange="filt()"> Clean only (hide flagged)</label>
    <label class="toggle" data-hint="New Additions|Shows only stocks that entered the screen since your previous run."><input type="checkbox" id="onlyNew" onchange="filt()"> New since last run</label>
    <button class="act" id="cp" onclick="copyT()" data-hint="Export Tickers|Copies all currently visible ticker symbols as a comma-separated list for TradingView or your broker.">Copy visible tickers</button>
  </div>
  <div class="bar">
    <span class="group-lbl" data-hint="Column Visibility|Show or hide groups of columns to reduce horizontal scrolling and focus on one analysis angle. Your selection is saved automatically in this browser.">Columns:</span>
    <button type="button" class="col-btn on" data-grp="val" onclick="toggleGrp('val',this)" data-hint="Valuation &amp; Growth Group|EPS, Fwd EPS, P/E, Fwd P/E, Fwd PEG, Rev Gr, EPS Gr.">Valuation &amp; Growth</button>
    <button type="button" class="col-btn on" data-grp="cf" onclick="toggleGrp('cf',this)" data-hint="Cash Flow &amp; Risk Group|FCF Yield, Shldr Yield, SBC/Rev, Short %, Target, D/E, FCF+ Yrs, Flags.">Cash &amp; Risk</button>
    <button type="button" class="col-btn on" data-grp="opt" onclick="toggleGrp('opt',this)" data-hint="Options &amp; Volatility Group|Volume, Vol Ratio, Beta, HV30, ATM IV, IV/HV, Earnings.">Options &amp; Vol</button>
    <button type="button" class="col-btn" onclick="resetCols()" data-hint="Show All Columns|Restores every column group in the table and saves that view.">Show all</button>
  </div>
</div>
<div class="table-card">
  <div class="wrap"><table id="t"><thead><tr>__HEAD__</tr></thead><tbody>__BODY__</tbody></table></div>
</div>
__DROPPED__
__FAILED__
<div class="note">Hover over any column header, summary card, or setting for a plain-English explanation. Click any column header to sort. Highlighted rows carry soft accounting/leverage flags (warnings, not exclusions). &#9733; = in your holdings.txt. Data from Yahoo Finance &amp; Wikipedia: verify before trading.</div>
<div id="tip" role="tooltip"></div>
<script>
var COL_STORAGE_KEY="sp500_screener_cols_v2";
var dir={};
document.querySelectorAll("#t th").forEach(function(th,i){th.onclick=function(){
  var tb=document.querySelector("#t tbody"),rows=Array.from(tb.rows);
  dir[i]=!dir[i];
  rows.sort(function(a,b){
    var x=a.cells[i].dataset.v,y=b.cells[i].dataset.v,nx=parseFloat(x),ny=parseFloat(y),r;
    if(x===""&&y==="")r=0;else if(x==="")return 1;else if(y==="")return -1;
    else if(!isNaN(nx)&&!isNaN(ny))r=nx-ny;else r=x.localeCompare(y);
    return dir[i]?r:-r;});
  rows.forEach(function(r){tb.appendChild(r)});};});
function onSlide(){
  var v=document.getElementById("ddSlider").value;
  document.getElementById("ddVal").textContent=v+"%";
  filt();}
function filt(){
  var q=document.getElementById("q").value.toLowerCase(),
      c=document.getElementById("clean").checked,
      n=document.getElementById("onlyNew").checked,
      rich=document.getElementById("richIv").checked,
      minDropPct=parseFloat(document.getElementById("ddSlider").value)/100.0;
  document.querySelectorAll("#t tbody tr").forEach(function(r){
    var dd=parseFloat(r.dataset.dd);
    var ivhv=parseFloat(r.dataset.ivhv);
    var dropOk=isNaN(dd)||(dd<=-minDropPct);
    var richOk=!rich||(!isNaN(ivhv)&&ivhv>=1.15);
    var ok=r.textContent.toLowerCase().indexOf(q)>-1
           &&dropOk
           &&richOk
           &&!(c&&r.dataset.warn==="1")
           &&!(n&&r.dataset.isnew!=="1");
    r.style.display=ok?"":"none";});}
function setq(s,el){
  document.getElementById("q").value=s;
  document.querySelectorAll(".chip").forEach(function(c){c.classList.remove("active")});
  if(el&&s)el.classList.add("active");
  filt();}
function saveColState(){
  var state={};
  document.querySelectorAll(".col-btn[data-grp]").forEach(function(btn){
    state[btn.dataset.grp]=btn.classList.contains("on");});
  try{localStorage.setItem(COL_STORAGE_KEY,JSON.stringify(state));}catch(e){}
}
function applyGrpVisibility(grp,visible){
  var btn=document.querySelector(".col-btn[data-grp='"+grp+"']");
  if(btn){
    btn.classList.toggle("on",visible);
    btn.classList.toggle("off",!visible);
  }
  document.querySelectorAll("#t [data-grp='"+grp+"']").forEach(function(cell){
    cell.style.display=visible?"":"none";});
}
function toggleGrp(grp,btn){
  var show=btn.classList.contains("off");
  applyGrpVisibility(grp,show);
  saveColState();
}
function resetCols(){
  document.querySelectorAll(".col-btn[data-grp]").forEach(function(btn){
    applyGrpVisibility(btn.dataset.grp,true);});
  saveColState();
}
(function loadColState(){
  try{
    var raw=localStorage.getItem(COL_STORAGE_KEY);
    if(!raw)return;
    var state=JSON.parse(raw);
    ["val","cf","opt"].forEach(function(grp){
      if(typeof state[grp]==="boolean")applyGrpVisibility(grp,state[grp]);
    });
  }catch(e){}
})();
function copyT(){
  var t=[];document.querySelectorAll("#t tbody tr").forEach(function(r){
    if(r.style.display!=="none")t.push(r.cells[0].dataset.v);});
  var txt=t.join(",");
  if(navigator.clipboard&&navigator.clipboard.writeText){
    navigator.clipboard.writeText(txt).then(function(){
      document.getElementById("cp").textContent="Copied "+t.length+" tickers";});
  }else{
    var ta=document.createElement("textarea");ta.value=txt;document.body.appendChild(ta);
    ta.select();document.execCommand("copy");document.body.removeChild(ta);
    document.getElementById("cp").textContent="Copied "+t.length+" tickers";}}

/* Bubble Hint Engine */
(function(){
  var tip=document.getElementById("tip"),timer;
  function showTip(el){
    var raw=el.getAttribute("data-hint");
    if(!raw)return;
    var parts=raw.split("|");
    tip.innerHTML=parts.length>1?"<strong>"+parts[0]+"</strong>"+parts[1]:raw;
    tip.classList.remove("above","below");
    tip.style.left="0px";tip.style.top="0px";
    tip.classList.add("show");
    var r=el.getBoundingClientRect(),tr=tip.getBoundingClientRect();
    var center=r.left+r.width/2;
    var left=Math.max(10,Math.min(window.innerWidth-tr.width-10,center-tr.width/2));
    var top,cls;
    if(r.bottom+tr.height+12<window.innerHeight){
      top=r.bottom+9;cls="below";
    }else{
      top=Math.max(10,r.top-tr.height-9);cls="above";
    }
    var arrowX=Math.max(14,Math.min(tr.width-14,center-left));
    tip.style.setProperty("--arrow-x",arrowX+"px");
    tip.style.left=left+"px";
    tip.style.top=top+"px";
    tip.classList.add(cls);
  }
  function hideTip(){clearTimeout(timer);tip.classList.remove("show");}
  document.querySelectorAll("[data-hint]").forEach(function(el){
    el.addEventListener("mouseenter",function(){
      clearTimeout(timer);
      timer=setTimeout(function(){showTip(el);},140);
    });
    el.addEventListener("mouseleave",hideTip);
    el.addEventListener("mousedown",hideTip);
  });
  window.addEventListener("scroll",hideTip,true);
})();
</script></body></html>
"""


def spark_svg(vals, w=88, h=24):
    if not isinstance(vals, list) or len(vals) < 2:
        return ""
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1
    n = len(vals) - 1
    coords = [(i * w / n, h - 3 - (v - lo) / rng * (h - 6)) for i, v in enumerate(vals)]
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    area = f"0,{h} " + pts + f" {w:.1f},{h}"
    stroke = "#ef4444" if vals[-1] < vals[0] else "#10b981"
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<polygon points="{area}" fill="{stroke}" fill-opacity="0.12"/>'
            f'<polyline points="{pts}" fill="none" stroke="{stroke}" stroke-width="1.6" stroke-linecap="round"/></svg>')


def _pct(x):
    return f"{x:.1%}"


def _spct(x):
    return f"{x:+.1%}"


# key, label, numeric?, formatter, extra_class, col_group, tooltip_hint
HTML_COLS = [
    ("ticker", "Ticker", False, str, "sticky-1", "",
     "Stock Ticker|S&P 500 symbol. Click to open Yahoo Finance. ★ = in holdings.txt, NEW = added since your last run."),
    ("name", "Company", False, str, "sticky-2 company", "",
     "Company Name|Official S&P 500 constituent name from Wikipedia."),
    ("sector", "Sector", False, str, "", "",
     "GICS Sector|Broad economic sector classification (e.g., Technology, Health Care)."),
    ("sub_industry", "Sub-Industry", False, str, "subind", "",
     "GICS Sub-Industry|Specific business niche—helps spot whether multiple peers in one niche are selling off together."),
    ("spark", "1Y Trend", False, str, "", "",
     "1-Year Price Trend|52-week weekly closing trajectory. Green = higher than 1 year ago; red = lower."),
    ("price", "Price", True, lambda x: f"${x:,.2f}", "", "",
     "Latest Close Price|Most recent split-adjusted closing share price in USD."),
    ("below_high", "Drawdown", True, _pct, "", "",
     "Drawdown from 52-Wk High|How far the stock has fallen from its highest intraday price over the past year (must be -35% or deeper)."),
    ("sector_dd", "Sector Med DD", True, _pct, "", "",
     "Sector Median Drawdown|Median 52-week drawdown across ALL S&P 500 stocks in this sector. Shows if the whole sector is down or if this stock is falling alone."),
    ("vs_sp500", "1Y vs S&P", True, _spct, "", "",
     "1-Year Return vs S&P 500|Stock's 1-year total price return minus the S&P 500 (^GSPC) 1-year return."),
    ("days_since_peak", "Peak Age", True, lambda x: f"{int(x)}d", "", "",
     "Days Since 52-Week Peak|Calendar days elapsed since the stock hit its 52-week high."),
    ("mcap", "Mkt Cap", True, money, "", "",
     "Market Capitalization|Total company equity value (share price × shares outstanding)."),
    ("volume", "Volume", True, shares_fmt, "", "opt",
     "Latest Session Volume|Number of shares traded in the most recent trading session."),
    ("vol_ratio", "Vol Ratio", True, lambda x: f"{x:.2f}x", "", "opt",
     "Relative Volume (vs 63D Avg)|Latest session share volume divided by the 63-day average daily volume. >1.5x signals elevated participation."),
    ("trailing_eps", "EPS", True, lambda x: f"${x:.2f}", "", "val",
     "Trailing EPS (TTM)|Diluted Earnings Per Share over the last 12 months."),
    ("fwd_eps", "Fwd EPS", True, lambda x: f"${x:.2f}", "", "val",
     "Forward EPS|Wall Street consensus earnings per share estimate for the next 12 months."),
    ("pe", "P/E", True, lambda x: f"{x:.1f}x", "", "val",
     "Trailing P/E Ratio|Current share price divided by trailing 12-month earnings per share."),
    ("fwd_pe", "Fwd P/E", True, lambda x: f"{x:.1f}x", "", "val",
     "Forward P/E Ratio|Current share price divided by consensus Forward EPS. Lower suggests cheaper valuation."),
    ("fwd_peg", "Fwd PEG", True, lambda x: f"{x:.2f}", "", "val",
     "Forward PEG Ratio|Forward P/E divided by expected EPS growth rate (%). Under 1.0–1.2 generally indicates growth at a reasonable price."),
    ("rev_growth", "Rev Gr", True, _spct, "", "val",
     "Revenue Growth (YoY)|Latest quarter revenue compared to the same quarter last year."),
    ("eps_growth", "EPS Gr", True, _spct, "", "val",
     "EPS Growth|Quarterly YoY earnings growth (or implied Forward EPS vs Trailing EPS growth)."),
    ("fcf_yield", "FCF Yield", True, _pct, "", "cf",
     "Free Cash Flow Yield|Trailing 12-month Free Cash Flow divided by Market Cap. Higher means more cash generated per dollar invested."),
    ("sh_yield", "Shldr Yield", True, _pct, "", "cf",
     "Shareholder Yield|Net stock buybacks plus cash dividends over the last 12 months, divided by Market Cap."),
    ("sbc_pct_rev", "SBC/Rev", True, _pct, "", "cf",
     "Stock-Based Comp % of Revenue|Share-based employee compensation as a percentage of revenue. High values dilute shareholders."),
    ("short_pct", "Short %", True, _pct, "", "cf",
     "Short Interest (% of Float)|Percentage of tradable shares currently sold short by bears betting on further declines."),
    ("beta", "Beta", True, lambda x: f"{x:.2f}", "", "opt",
     "Beta (5Y Monthly)|Sensitivity to S&P 500 swings. 1.0 = moves with market; >1.5 = high-beta mover."),
    ("hv30", "HV30", True, _pct, "", "opt",
     "30-Day Historical Volatility|Annualized realized volatility of daily returns over the past 30 trading days (actual recent movement)."),
    ("atm_iv", "ATM IV", True, _pct, "", "opt",
     "At-The-Money Implied Volatility|Option market's forecast of annualized volatility (~30 days out). Higher IV means richer option premiums."),
    ("iv_hv", "IV/HV", True, lambda x: f"{x:.2f}x", "", "opt",
     "IV / HV30 Ratio|Implied Volatility divided by 30-day Historical Volatility. >1.15x (green) = options are priced rich vs recent movement (good for selling premium)."),
    ("next_earnings", "Earnings", False, str, "", "opt",
     "Next Earnings Date|Estimated upcoming quarterly earnings release date—a major volatility catalyst."),
    ("target_upside", "Target", True, lambda x: f"{x:+.0%}", "", "cf",
     "Analyst Price Target Upside|Percentage difference between Wall Street's mean target price and the current price."),
    ("d2e", "D/E", True, lambda x: f"{x:.2f}", "", "cf",
     "Debt-to-Equity Ratio|Total debt divided by shareholder equity. Above 2.0x triggers a leverage flag."),
    ("fcf_pos_years", "FCF+ Yrs", False, str, "", "cf",
     "Free Cash Flow Consistency|Number of the last 4 fiscal years with positive Free Cash Flow (e.g., 4/4)."),
    ("flags", "Flags", False, str, "flag", "cf",
     "Quality & Risk Flags|Soft warnings (operating losses, heavy stock-based comp, inconsistent FCF, or high debt) to check before buying."),
]


def _blank(v):
    if isinstance(v, (str, list)):
        return v == "" or v == []
    return v is None or pd.isna(v)


def _td(r, key, num, fmt, extra_cls, grp, held):
    v = r.get(key)
    cls_parts = []
    if num:
        cls_parts.append("num")
    if extra_cls:
        cls_parts.append(extra_cls)
    cls_attr = f' class="{" ".join(cls_parts)}"' if cls_parts else ""
    grp_attr = f' data-grp="{grp}"' if grp else ""

    if key == "spark":
        return f'<td{cls_attr}{grp_attr} data-v="">{spark_svg(v)}</td>'

    if key == "ticker":
        star = '<span class="badge-star" title="In holdings.txt">&#9733;</span>' if v in held else ""
        new_badge = '<span class="badge badge-new">NEW</span>' if r.get("is_new") else ""
        link = (f'<a class="tk" href="https://finance.yahoo.com/quote/{html.escape(v)}" '
                f'target="_blank" rel="noopener">{html.escape(v)}</a>{star}{new_badge}')
        return f'<td{cls_attr}{grp_attr} data-v="{html.escape(v)}">{link}</td>'

    if key in ("name", "sub_industry"):
        disp = html.escape(str(v or ""))
        return f'<td{cls_attr}{grp_attr} title="{disp}" data-v="{disp}">{disp}</td>'

    empty = _blank(v)
    shown = "" if empty else fmt(v)
    raw = "" if empty else (str(float(v)) if num else str(v))

    inner = html.escape(shown)
    if not empty and key == "iv_hv":
        if v >= 1.15:
            inner = f'<span class="pill pill-good">{inner}</span>'
        elif v <= 0.85:
            inner = f'<span class="pill pill-bad">{inner}</span>'
    elif not empty and key == "fcf_yield" and v >= 0.08:
        inner = f'<span class="pill pill-good">{inner}</span>'
    elif not empty and key == "fwd_peg" and v <= 1.2:
        inner = f'<span class="pill pill-good">{inner}</span>'

    return f'<td{cls_attr}{grp_attr} data-v="{html.escape(raw)}">{inner}</td>'


def write_html(out, failed, held, dropped, sp500_ret_1y, vix_val, vix_ret_1m, path="screener_results.html"):
    head_cells = []
    for _, lbl, num, _, extra, grp, hint in HTML_COLS:
        c = []
        if num:
            c.append("num")
        if extra in ("sticky-1", "sticky-2 company"):
            c.append(extra.split()[0])
        ca = f' class="{" ".join(c)}"' if c else ""
        ga = f' data-grp="{grp}"' if grp else ""
        ha = f' data-hint="{html.escape(hint, quote=True)}"' if hint else ""
        head_cells.append(f'<th{ca}{ga}{ha}><span class="th-lbl">{html.escape(lbl)}</span></th>')
    head = "".join(head_cells)

    body = []
    for _, r in out.iterrows():
        tds = "".join(_td(r, k, n, f, ex, grp, held) for k, _, n, f, ex, grp, _ in HTML_COLS)
        warn = bool(r["flags"])
        is_new = bool(r.get("is_new"))
        dd_val = r.get("below_high")
        dd_attr = f"{float(dd_val):.6f}" if (dd_val is not None and pd.notna(dd_val)) else ""
        ivhv_val = r.get("iv_hv")
        ivhv_attr = f"{float(ivhv_val):.6f}" if (ivhv_val is not None and pd.notna(ivhv_val)) else ""
        body.append(
            f'<tr data-warn="{1 if warn else 0}" data-isnew="{1 if is_new else 0}" '
            f'data-dd="{dd_attr}" data-ivhv="{ivhv_attr}"'
            f'{" class=warn" if warn else ""}>{tds}</tr>'
        )

    sectors = out["sector"].replace("", "Unknown").value_counts()
    chips = "".join(
        f'<span class="chip" onclick="setq(\'{html.escape(s, quote=True)}\', this)">{html.escape(s)} &middot; {n}</span>'
        for s, n in sectors.items()
    )
    chips += '<span class="chip clear" onclick="setq(\'\', this)">Reset</span>'

    clean = int((out["flags"] == "").sum())
    new_cnt = int(out["is_new"].sum()) if "is_new" in out.columns else 0
    med_dd = out["below_high"].median()
    vix_regime = (
        "Calm (&lt;15)" if (vix_val and vix_val < 15) else
        "Normal (15-20)" if (vix_val and vix_val < 20) else
        "Elevated (20-30)" if (vix_val and vix_val < 30) else
        "High Fear (&gt;30)" if vix_val else "N/A"
    )
    vix_disp = f"{vix_val:.2f}" if vix_val else "N/A"
    vix_sub = f"{vix_regime}" + (f" &middot; 1M {vix_ret_1m:+.1%}" if vix_ret_1m is not None else "")
    sp_disp = f"{sp500_ret_1y:+.1%}" if sp500_ret_1y is not None else "N/A"
    slider_min = max(10, min(80, int(round(MIN_DROP * 100))))

    kpis = f"""
    <div class="kpi" data-hint="Passed Screen|S&P 500 stocks down {MIN_DROP:.0%}+ from their 52-week high with positive FCF, positive net income, and growing revenue."><div class="kpi-lbl">Passed Screen</div><div class="kpi-val">{len(out)}</div><div class="kpi-sub">{clean} clean &middot; {new_cnt} new vs last run</div></div>
    <div class="kpi" data-hint="Median Drawdown|The middle 52-week drawdown among all passing stocks in the table below."><div class="kpi-lbl">Median Drawdown</div><div class="kpi-val">{med_dd:.1%}</div><div class="kpi-sub">Gate: {MIN_DROP:.0%}+ off 52w high</div></div>
    <div class="kpi" data-hint="S&P 500 Benchmark|1-year price performance of the S&P 500 Index (^GSPC) used to compute relative performance."><div class="kpi-lbl">S&amp;P 500 (1Y)</div><div class="kpi-val">{sp_disp}</div><div class="kpi-sub">Benchmark (^GSPC)</div></div>
    <div class="kpi" data-hint="CBOE Volatility Index (VIX)|Market's 30-day implied volatility expectation. Higher VIX means wider market swings and richer option premiums overall."><div class="kpi-lbl">CBOE VIX</div><div class="kpi-val">{vix_disp}</div><div class="kpi-sub">{vix_sub}</div></div>
    """

    dropped_html = ""
    if dropped:
        dropped_html = (
            f'<div class="dropped"><strong>Dropped since last run ({len(dropped)}):</strong> '
            f'{html.escape(", ".join(sorted(dropped)))}</div>'
        )

    failed_html = ""
    if failed:
        rows = "".join(
            f"<tr><td><strong>{html.escape(f['ticker'])}</strong></td>"
            f"<td>{html.escape(f.get('name', ''))}</td>"
            f"<td>{html.escape(f.get('sector', ''))}</td>"
            f"<td class='num'>{money(f['mcap'])}</td>"
            f"<td class='num'>{f['below_high']:.1%}</td>"
            f"<td>{html.escape(f['why'])}</td></tr>"
            for f in sorted(failed, key=lambda x: -(x["mcap"] or 0))
        )
        failed_html = (
            f"<details><summary>Fell {MIN_DROP:.0%}+ in S&amp;P 500 but failed fundamental gate ({len(failed)})</summary>"
            "<div class='wrap' style='margin-top:10px'><table><thead><tr>"
            "<th>Ticker</th><th>Company</th><th>Sector</th><th class='num'>Mkt Cap</th>"
            "<th class='num'>Drawdown</th><th>Why it failed</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div></details>"
        )

    sub = (
        f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M} &bull; "
        f"S&amp;P 500 constituents &bull; {MIN_DROP:.0%}+ below 52-wk high, FCF &gt; 0, Net Income &gt; 0, Revenue Growing"
    )
    page = (
        HTML_TEMPLATE.replace("__SUB__", sub)
        .replace("__KPIS__", kpis)
        .replace("__CHIPS__", chips)
        .replace("__SLIDER_MIN__", str(slider_min))
        .replace("__HEAD__", head)
        .replace("__BODY__", "".join(body))
        .replace("__DROPPED__", dropped_html)
        .replace("__FAILED__", failed_html)
    )
    Path(path).write_text(page, encoding="utf-8")
    return Path(path).resolve()


# ----------------------------------- main --------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", help="optional text file with one ticker per line")
    ap.add_argument("--no-open", action="store_true", help="don't open the webpage automatically")
    ap.add_argument("--refresh", action="store_true", help="ignore saved data and download everything again")
    args = ap.parse_args()
    held = load_holdings()

    print("Loading S&P 500 constituents...")
    try:
        sp500_meta = cached_sp500_meta(args.refresh)
    except Exception as e:
        sys.exit(f"Could not load S&P 500 list ({e}). Check internet or install lxml/requests.")

    if args.tickers:
        raw_tickers = [l.strip().upper().replace(".", "-") for l in open(args.tickers) if l.strip()]
        tickers = [t for t in raw_tickers if t in sp500_meta]
        print(f"{len(tickers)} of {len(raw_tickers)} custom tickers are in the S&P 500")
    else:
        tickers = sorted(sp500_meta.keys())
        print(f"{len(tickers)} S&P 500 tickers loaded")

    print("Stage 1: price drawdown, volatility & benchmarks...")
    px = cached_prices(tickers, args.refresh)
    if px.empty:
        sys.exit("No price data came back. Check your internet connection or update yfinance.")

    sp500_ret_1y = float(px.loc["^GSPC", "ret_1y"]) if "^GSPC" in px.index and pd.notna(px.loc["^GSPC", "ret_1y"]) else None
    vix_val = float(px.loc["^VIX", "price"]) if "^VIX" in px.index and pd.notna(px.loc["^VIX", "price"]) else None
    vix_ret_1m = float(px.loc["^VIX", "ret_1m"]) if "^VIX" in px.index and pd.notna(px.loc["^VIX", "ret_1m"]) else None

    stock_px = px[px.index.isin(sp500_meta)].copy()
    stock_px["sector"] = [sp500_meta[t]["sector"] for t in stock_px.index]
    sector_dd_map = stock_px.groupby("sector")["below_high"].median().to_dict()

    cand = stock_px[(stock_px["below_high"] <= -MIN_DROP) & (stock_px["adv"] >= MIN_ADV)]
    print(f"{len(cand)} pass the {MIN_DROP:.0%}+ drawdown filter")

    print("Stage 2: fundamentals, valuation & ATM implied volatility...")
    rows, failed, skipped = [], [], 0
    for n, t in enumerate(cand.index, 1):
        print(f"  fundamentals {n}/{len(cand)}  {t}      ", end="\r")
        try:
            d, hit = cached_fundamentals(t, cand.loc[t, "price"], args.refresh)
            meta = sp500_meta.get(t, {})
            r = {**cand.loc[t].to_dict(), **d, "ticker": t}
            if meta.get("name"):
                r["name"] = meta["name"]
            if meta.get("sector"):
                r["sector"] = meta["sector"]
            r["sub_industry"] = meta.get("sub_industry") or r.get("industry") or ""
        except Exception as e:
            print(f"\n  {t}: error ({e})")
            skipped += 1
            continue

        need = ["mcap", "ttm_fcf", "ttm_ni", "rev_growth"]
        miss = [k for k in need if r[k] is None]
        if miss:
            print(f"\n  {t}: missing {', '.join(miss)}")
            skipped += 1
            continue

        why = []
        if r["mcap"] < MIN_MCAP:
            why.append(f"mkt cap {money(r['mcap'])} < {money(MIN_MCAP)}")
        if r["ttm_fcf"] <= 0:
            why.append(f"FCF {money(r['ttm_fcf'])}")
        if r["ttm_ni"] <= 0:
            why.append(f"net income {money(r['ttm_ni'])}")
        if r["rev_growth"] <= 0:
            why.append(f"revenue {r['rev_growth']:.1%}")

        if why:
            failed.append(dict(
                ticker=t,
                name=r.get("name", ""),
                sector=r.get("sector", ""),
                mcap=r["mcap"],
                below_high=r["below_high"],
                why="; ".join(why),
            ))
        else:
            add_derived(r, sp500_ret_1y, sector_dd_map)
            r["flags"] = flags(r)
            r["held"] = t in held
            rows.append(r)

        if not hit:
            time.sleep(0.35)
    print()

    prev_tickers = load_last_run()
    curr_tickers = {r["ticker"] for r in rows}
    for r in rows:
        r["is_new"] = (prev_tickers is not None) and (r["ticker"] not in prev_tickers)
    dropped = (prev_tickers - curr_tickers) if prev_tickers is not None else set()
    save_last_run(curr_tickers)

    if not rows:
        print("No S&P 500 stocks pass the gate right now.")
        if failed:
            empty_df = pd.DataFrame(columns=[c[0] for c in HTML_COLS] + ["is_new"])
            page = write_html(empty_df, failed, held, dropped, sp500_ret_1y, vix_val, vix_ret_1m)
            if not args.no_open:
                webbrowser.open(page.as_uri())
        return

    out = pd.DataFrame(rows).sort_values("mcap", ascending=False)
    csv_cols = [
        "ticker", "name", "held", "is_new", "sector", "sub_industry", "price",
        "below_high", "sector_dd", "vs_sp500", "days_since_peak", "above_low",
        "ret_1m", "ret_3m", "ret_1y", "mcap", "volume", "avg_vol_63d", "vol_ratio",
        "trailing_eps", "fwd_eps", "pe", "fwd_pe", "fwd_peg", "rev_growth",
        "eps_growth", "ttm_fcf", "ttm_ni", "ttm_rev", "fcf_yield", "sh_yield",
        "fcf_margin", "sbc_pct_rev", "op_margin", "short_pct", "beta", "hv30",
        "vol_1y", "atm_iv", "iv_hv", "next_earnings", "target_upside", "d2e",
        "fcf_pos_years", "adv", "flags"
    ]
    out[csv_cols].to_csv("screener_results.csv", index=False)

    page = write_html(out, failed, held, dropped, sp500_ret_1y, vix_val, vix_ret_1m)
    print(f"{len(out)} passed the gate ({int((out['flags'] == '').sum())} with no flags).")
    print(f"{len(failed)} fell {MIN_DROP:.0%}+ in S&P 500 but failed the gate.")
    print(f"Saved: screener_results.csv and {page}")
    if not args.no_open:
        webbrowser.open(page.as_uri())


if __name__ == "__main__":
    main()
