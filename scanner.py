"""Daily swing-signal scanner: BTC + S&P 500 + Nasdaq 100, long and short."""
import io, json, os, datetime as dt
import pandas as pd, requests

FEE = 0.0011      # round-trip taker fees
SLIP = 0.001      # round-trip slippage
FUNDING = 0.0003  # per day, BTC futures (assumed, charged both ways)

def indicators(df):
    d = df.copy(); c = d.Close
    for n in (9, 20, 50, 200):
        d[f"ema{n}"] = c.ewm(span=n, adjust=False).mean()
    tr = pd.concat([d.High-d.Low, (d.High-c.shift()).abs(), (d.Low-c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    up = c.diff().clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    dn = (-c.diff().clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    d["rsi"] = 100 - 100/(1 + up/dn)
    d["hi20"] = d.High.rolling(20).max().shift()
    d["lo20"] = d.Low.rolling(20).min().shift()
    d["vol20"] = d.Volume.rolling(20).mean().shift()
    d["mom"] = c.pct_change(60)
    regime = pd.Series(0, index=d.index)
    regime[(c > d.ema200) & (d.ema50 > d.ema200)] = 1
    regime[(c < d.ema200) & (d.ema50 < d.ema200)] = -1
    regime.iloc[:200] = 0
    d["regime"] = regime
    return d

def signals(d, market):
    """side: 1 long, -1 short, 0 none. Needs stock trend and market trend to agree."""
    side = pd.Series(0, index=d.index); kind = pd.Series("", index=d.index)
    m = market.reindex(d.index).ffill().fillna(0)
    vol = d.Volume > 1.2*d.vol20
    rules = {
        1: ((d.Low.rolling(3).min() <= d.ema20) & (d.Close > d.ema20) & (d.Close > d.High.shift()) & d.rsi.between(40, 65),
            (d.Close > d.hi20) & vol),
        -1: ((d.High.rolling(3).max() >= d.ema20) & (d.Close < d.ema20) & (d.Close < d.Low.shift()) & d.rsi.between(35, 60),
             (d.Close < d.lo20) & vol),
    }
    for s, (pullback, breakout) in rules.items():
        ok = (d.regime == s) & (m == s)
        for name, cond in (("pullback", pullback), ("breakout" if s == 1 else "breakdown", breakout)):
            hit = ok & cond
            side[hit] = s; kind[hit] = name
    return side, kind

def simulate(d, side, kind, daily_cost=0.0):
    """Stop 2.5 ATR, trail 3 ATR, breakeven at +2R, sell 75% at +4R, rest exits on EMA9."""
    trades, pos = [], None
    rows = list(d.itertuples())
    for i in range(1, len(rows)):
        r, p = rows[i], rows[i-1]
        if pos is None and side.iloc[i-1] != 0:
            s = int(side.iloc[i-1]); risk = 2.5*p.atr
            pos = dict(side=s, entry=r.Open, stop=r.Open-s*risk, risk=risk, best=r.Open,
                       kind=kind.iloc[i-1], date=str(r.Index.date()), days=0, partial=False)
        if not pos:
            continue
        s = pos["side"]; e = pos["entry"]; pos["days"] += 1
        hit = (r.Low <= pos["stop"]) if s == 1 else (r.High >= pos["stop"])
        px = None
        if hit:
            px = min(r.Open, pos["stop"]) if s == 1 else max(r.Open, pos["stop"])
        else:
            target = e + s*4*pos["risk"]
            if not pos["partial"] and ((r.High >= target) if s == 1 else (r.Low <= target)):
                pos["partial"] = True
            pos["best"] = max(pos["best"], r.Close) if s == 1 else min(pos["best"], r.Close)
            stops = [pos["stop"], pos["best"] - s*3*r.atr]
            if s*(pos["best"]-e) >= 2*pos["risk"]: stops.append(e)
            pos["stop"] = max(stops) if s == 1 else min(stops)
            if pos["partial"] and s*(r.Close-r.ema9) < 0:
                px = r.Close
        if px is not None:
            move = s*(px-e)
            if pos["partial"]: move = 0.75*4*pos["risk"] + 0.25*move
            cost = (FEE+SLIP+daily_cost*pos["days"])*e
            trades.append({**pos, "exit": px, "exit_date": str(r.Index.date()), "R": (move-cost)/pos["risk"]})
            pos = None
    return trades, pos

def stats(trades, compound=False):
    out = {}
    for name, s in (("long", 1), ("short", -1), ("all", 0)):
        t = sorted([x for x in trades if s in (0, x["side"])], key=lambda x: x["exit_date"])
        if not t:
            out[name] = {"trades": 0}; continue
        streak = worst = 0; eq = peak = 1.0; dd = 0.0
        for x in t:
            streak = streak+1 if x["R"] <= 0 else 0; worst = max(worst, streak)
            eq *= 1 + 0.01*x["R"]; peak = max(peak, eq); dd = max(dd, 1-eq/peak)
        out[name] = dict(trades=len(t), win=round(100*sum(x["R"] > 0 for x in t)/len(t)),
                         avgR=round(sum(x["R"] for x in t)/len(t), 2), streak=worst,
                         days=round(sum(x["days"] for x in t)/len(t)))
        if compound:
            out[name].update(ret=round(100*(eq-1)), dd=round(100*dd))
    return out

def clean(df):
    today = pd.Timestamp(dt.datetime.now(dt.timezone.utc).date())
    df = df.dropna()
    return df[df.index < today]   # only finished candles

def fetch(tickers, period):
    import yfinance as yf
    raw = yf.download(tickers, period=period, group_by="ticker", auto_adjust=True, progress=False)
    have = set(raw.columns.get_level_values(0))
    return {t: clean(raw[t]) for t in tickers if t in have}

def universe():
    names = set()
    for url in ("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                "https://en.wikipedia.org/wiki/Nasdaq-100"):
        html = requests.get(url, headers={"User-Agent": "swing-scanner/1.0"}, timeout=30).text
        for t in pd.read_html(io.StringIO(html)):
            col = next((c for c in ("Symbol", "Ticker") if c in t.columns), None)
            if col and len(t) > 80:
                names |= {str(x).replace(".", "-") for x in t[col]}
    if len(names) < 400:
        raise RuntimeError("Ticker list looks incomplete")
    return sorted(names)

def analyse(sym, df, market, cost=0.0):
    d = indicators(df); side, kind = signals(d, market)
    trades, pos = simulate(d, side, kind, cost)
    last = d.iloc[-1]; sig = None
    if side.iloc[-1] != 0 and pos is None:
        s = int(side.iloc[-1])
        sig = dict(symbol=sym, side=s, kind=kind.iloc[-1], price=round(float(last.Close), 2),
                   stop=round(float(last.Close - s*2.5*last.atr), 2), mom=float(last.mom),
                   atr_pct=round(float(100*last.atr/last.Close), 1),
                   crowded=bool(last.Volume > 3*last.vol20 or abs(d.Close.pct_change(20).iloc[-1]) > .3))
    if pos:
        pos = dict(symbol=sym, side=pos["side"], date=pos["date"],
                   partial=pos["partial"], entry=round(float(pos["entry"]), 2), stop=round(float(pos["stop"]), 2))
    return trades, pos, sig, d

def earnings_soon(sym):
    """True/False, or None if unknown."""
    import yfinance as yf
    try:
        dates = yf.Ticker(sym).calendar.get("Earnings Date") or []
        today = dt.date.today()
        return any(0 <= (x-today).days <= 7 for x in dates) if dates else None
    except Exception:
        return None

def telegram(text):
    token, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if token and chat:
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      json={"chat_id": chat, "text": text[:4000]}, timeout=30).raise_for_status()

def main():
    btc = fetch(["BTC-USD"], "10y")["BTC-USD"]
    own = indicators(btc).regime
    bt, bpos, bsig, bd = analyse("BTC", btc, own, FUNDING)
    spy = fetch(["SPY"], "6y")["SPY"]; market = indicators(spy).regime
    st, sigs, opens, prices = [], [], [], {"BTC": round(float(btc.Close.iloc[-1]), 2)}
    for sym, df in fetch(universe(), "6y").items():
        if len(df) < 260 or df.index[-1] != spy.index[-1]:
            continue
        prices[sym] = round(float(df.Close.iloc[-1]), 2)
        t, p, s, _ = analyse(sym, df, market)
        st += t
        if p: opens.append(p)
        if s: sigs.append(s)
    sigs.sort(key=lambda s: -s["side"]*s["mom"])   # strongest longs / weakest shorts
    for s in sigs[:25]:
        s["earnings"] = earnings_soon(s["symbol"])
    data = dict(prices=prices, updated=str(btc.index[-1].date()), stock_date=str(spy.index[-1].date()),
                btc=dict(price=round(float(bd.Close.iloc[-1])), regime=int(own.iloc[-1]), signal=bsig, position=bpos),
                market=int(market.iloc[-1]), stocks=sigs[:25], positions=opens,
                backtest=dict(btc=stats(bt, True), stocks=stats(st)))
    with open("docs/data.json", "w") as f:
        json.dump(data, f)
    word = {1: "LONG", -1: "SHORT"}
    msg = [f"Daily scan {data['updated']}"]
    if bsig: msg.append(f"BTC {word[bsig['side']]} ({bsig['kind']}) ~{bsig['price']}, stop {bsig['stop']}")
    elif bpos: msg.append(f"BTC model {word[bpos['side']]} open, move stop to {bpos['stop']}")
    elif bt and bt[-1]["exit_date"] == data["updated"]: msg.append("BTC: stop hit, model position closed")
    else: msg.append("BTC: no signal")
    fresh = spy.index[-1].date() == btc.index[-1].date()   # skip repeats on weekends
    if fresh:
        msg += [f"{s['symbol']} {word[s['side']]} ({s['kind']}) ~{s['price']}, stop {s['stop']}" + (" EARNINGS SOON: skip" if s["earnings"] else "") + (" crowded" if s["crowded"] else "") for s in sigs[:10]]
    telegram("\n".join(msg))

if __name__ == "__main__":
    main()
