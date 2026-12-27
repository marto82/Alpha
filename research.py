"""One-off test of trend-following swing variants. Does not change the app."""
import os
import pandas as pd
import scanner as s

def run(d, side, exit_name, cost_long=0.0):
    if exit_name == "current":
        return s.simulate(d, side, pd.Series("", index=d.index), 0)[0] if not cost_long else \
               s.simulate(d, side.clip(lower=0), pd.Series("", index=d.index), cost_long)[0] + \
               s.simulate(d, side.clip(upper=0), pd.Series("", index=d.index), 0)[0]
    stop_atr, trail_atr, target, max_days = {"trend": (2.5, 3, None, None),
                                             "swing": (2.0, 2.5, 2, 10)}[exit_name]
    trades, pos = [], None
    rows, sd = list(d.itertuples()), side.tolist()
    for i in range(1, len(rows)):
        r, p = rows[i], rows[i-1]
        if pos is None and sd[i-1]:
            sg = sd[i-1]; risk = stop_atr*p.atr
            pos = dict(side=sg, entry=r.Open, stop=r.Open-sg*risk, risk=risk, best=r.Open, date=str(r.Index.date()), days=0)
        if not pos:
            continue
        sg, e = pos["side"], pos["entry"]; pos["days"] += 1; px = None
        goal = e + sg*target*pos["risk"] if target else None
        if (r.Low <= pos["stop"]) if sg == 1 else (r.High >= pos["stop"]):
            px = min(r.Open, pos["stop"]) if sg == 1 else max(r.Open, pos["stop"])
        elif target and ((r.High >= goal) if sg == 1 else (r.Low <= goal)):
            px = goal
        elif max_days and pos["days"] >= max_days:
            px = r.Close
        else:
            pos["best"] = max(pos["best"], r.Close) if sg == 1 else min(pos["best"], r.Close)
            t = pos["best"] - sg*trail_atr*r.atr
            pos["stop"] = max(pos["stop"], t) if sg == 1 else min(pos["stop"], t)
        if px is not None:
            cost = (s.FEE+s.SLIP+(cost_long if sg == 1 else 0)*pos["days"])*e
            trades.append({**pos, "R": (sg*(px-e)-cost)/pos["risk"]}); pos = None
    return trades

def table(title, data, market, split, cost=0.0):
    ind = {k: s.indicators(v) for k, v in data.items()}
    sig = {k: s.signals(d, market) for k, d in ind.items()}
    filters = ["base", "strict trend"]
    if len(ind) > 20:
        rank = pd.DataFrame({k: d.mom for k, d in ind.items()}).rank(axis=1, pct=True)
        filters.append("strongest 20%")
    res = {}
    for entry in ("pullback", "break"):
        for flt in filters:
            sides = {}
            for k, d in ind.items():
                side, kind = sig[k]
                x = side.where(kind.str.startswith(entry), 0)
                if flt != "base":
                    x = x.where(d.ema200.diff(20)*x > 0, 0)
                if flt == "strongest 20%":
                    r = rank[k].reindex(d.index)
                    x = x.where(((x == 1) & (r >= .8)) | ((x == -1) & (r <= .2)), 0)
                sides[k] = x
            for ex in ("current", "trend", "swing"):
                t = [tr for k, d in ind.items() for tr in run(d, sides[k], ex, cost)]
                for sg, name in ((1, "long"), (-1, "short")):
                    res[(name, f"{entry} / {flt} / {ex}")] = [
                        [x for x in t if x["side"] == sg and (x["date"] >= split) == late] for late in (False, True)]
    avg = lambda t: sum(x["R"] for x in t)/len(t) if t else 0
    fmt = lambda t: f"{len(t)} | {avg(t):+.2f} | {sum(x['days'] for x in t)/len(t):.0f}" if t else "0 | - | -"
    out = [f"## {title} (split {split})"]
    for side in ("long", "short"):
        rows = {n: v for (sd, n), v in res.items() if sd == side}
        out += [f"### {side}", "| variant | old trades | old avg R | days | new trades | new avg R | days |", "|---|---|---|---|---|---|---|"]
        out += [f"| {n} | {fmt(a)} | {fmt(b)} |" for n, (a, b) in rows.items()]
        ok = [n for n, (a, b) in rows.items() if len(a) >= 30]
        best = max(ok, key=lambda n: avg(rows[n][0]), default=None)
        a, b = rows.get(best, ([], []))
        passed = best and avg(a) > .1 and len(b) >= 20 and avg(b) > .1
        out.append(f"**Best on old data: {best}. Verdict: {'PASS' if passed else 'FAIL, do not trade it'}**")
    return "\n".join(out)

def main():
    btc = s.fetch(["BTC-USD"], "10y")
    out = [table("Bitcoin", btc, s.indicators(btc["BTC-USD"]).regime, "2023-01-01", s.FUNDING)]
    market = s.indicators(s.fetch(["SPY"], "6y")["SPY"]).regime
    stocks = {k: v for k, v in s.fetch(s.universe(), "6y").items() if len(v) >= 260}
    out.append(table("Stocks", stocks, market, "2024-07-01"))
    text = "\n\n".join(out)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text)

if __name__ == "__main__":
    main()
