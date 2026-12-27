"""Daily BTC swing scanner. Long only: breakout in a rising trend."""
import json, os, datetime as dt
import pandas as pd, requests

FEE, SLIP, FUNDING = 0.0011, 0.001, 0.0003   # round trip, round trip, per day (assumed)
STOP_ATR, TRAIL_ATR, TARGET_R, MAX_DAYS = 2.0, 2.5, 2, 10

def indicators(df):
    d = df.copy(); c = d.Close
    d["ema50"] = c.ewm(span=50, adjust=False).mean()
    d["ema200"] = c.ewm(span=200, adjust=False).mean()
    tr = pd.concat([d.High-d.Low, (d.High-c.shift()).abs(), (d.Low-c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["hi20"] = d.High.rolling(20).max().shift()
    d["vol20"] = d.Volume.rolling(20).mean().shift()
    d["up"] = (c > d.ema200) & (d.ema50 > d.ema200) & (d.ema200.diff(20) > 0)
    d.iloc[:200, d.columns.get_loc("up")] = False
    return d

def signals(d):
    return d.up & (d.Close > d.hi20) & (d.Volume > 1.2*d.vol20)

def simulate(d):
    trades, pos = [], None
    rows, sig = list(d.itertuples()), signals(d).tolist()
    for i in range(1, len(rows)):
        r, p = rows[i], rows[i-1]
        if pos is None and sig[i-1]:
            risk = STOP_ATR*p.atr
            pos = dict(entry=r.Open, stop=r.Open-risk, risk=risk, target=r.Open+TARGET_R*risk,
                       best=r.Open, date=str(r.Index.date()), days=0)
        if not pos:
            continue
        pos["days"] += 1; px = why = None
        if r.Low <= pos["stop"]:
            px, why = min(r.Open, pos["stop"]), "stop hit"
        elif r.High >= pos["target"]:
            px, why = pos["target"], "target reached"
        elif pos["days"] >= MAX_DAYS:
            px, why = r.Close, "10-day limit"
        else:
            pos["best"] = max(pos["best"], r.Close)
            pos["stop"] = max(pos["stop"], pos["best"] - TRAIL_ATR*r.atr)
        if px is not None:
            cost = (FEE+SLIP+FUNDING*pos["days"])*pos["entry"]
            trades.append({**pos, "R": (px-pos["entry"]-cost)/pos["risk"], "why": why,
                           "exit_date": str(r.Index.date())})
            pos = None
    return trades, pos

def stats(t):
    if not t:
        return {"trades": 0}
    eq = peak = 1.0; dd = streak = worst = 0
    for x in t:
        streak = streak+1 if x["R"] <= 0 else 0; worst = max(worst, streak)
        eq *= 1 + 0.01*x["R"]; peak = max(peak, eq); dd = max(dd, 1-eq/peak)
    return dict(trades=len(t), win=round(100*sum(x["R"] > 0 for x in t)/len(t)),
                avgR=round(sum(x["R"] for x in t)/len(t), 2), streak=worst,
                days=round(sum(x["days"] for x in t)/len(t)), ret=round(100*(eq-1)), dd=round(100*dd))

def fetch():
    import yfinance as yf
    df = yf.download("BTC-USD", period="10y", auto_adjust=True, progress=False, multi_level_index=False).dropna()
    return df[df.index < pd.Timestamp(dt.datetime.now(dt.timezone.utc).date())]   # finished candles only

def message(day, sig, pos, closed):
    m = [f"BTC daily scan: {day}", ""]
    if sig:
        m += ["ACTION: OPEN A LONG (demo)", f"Entry: around {sig['price']}",
              f"Stop loss: {sig['stop']}", f"Take profit: {sig['target']}",
              "Close after 10 days at the latest.", "Size: see the web page."]
    elif pos:
        m += ["ACTION: DO NOT OPEN ANYTHING NEW",
              f"The model's long is on day {pos['days']} of 10.",
              f"Only if you hold it: stop {pos['stop']}, take profit {pos['target']}."]
    elif closed:
        m += ["ACTION: CLOSE the long if you still hold it", f"Reason: {closed}."]
    else:
        m += ["ACTION: DO NOTHING", "No signal."]
    return "\n".join(m)

def telegram(text):
    token, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if token and chat:
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      json={"chat_id": chat, "text": text}, timeout=30).raise_for_status()

def build(df):
    d = indicators(df); trades, pos = simulate(d); last = d.iloc[-1]
    day = str(d.index[-1].date()); price = round(float(last.Close))
    sig = None
    if pos is None and signals(d).iloc[-1]:
        risk = STOP_ATR*float(last.atr)
        sig = dict(price=price, stop=round(price-risk), target=round(price+TARGET_R*risk))
    if pos:
        pos = dict(date=pos["date"], days=pos["days"], entry=round(float(pos["entry"])),
                   stop=round(float(pos["stop"])), target=round(float(pos["target"])))
    closed = trades[-1]["why"] if trades and trades[-1]["exit_date"] == day else None
    return dict(updated=day, price=price, up=bool(last.up), signal=sig, position=pos, closed=closed,
                backtest={"all data": stats(trades),
                          "since 2023": stats([t for t in trades if t["date"] >= "2023-01-01"])})

def main():
    data = build(fetch())
    with open("docs/data.json", "w") as f:
        json.dump(data, f)
    telegram(message(data["updated"], data["signal"], data["position"], data["closed"]))

if __name__ == "__main__":
    main()
