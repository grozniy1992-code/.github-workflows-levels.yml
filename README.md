name: levels
on:
  workflow_dispatch:
jobs:
  run:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: pip install pandas numpy yfinance
      - name: Create script
        run: |
          cat > levels.py <<'PYEOF'
          #!/usr/bin/env python3
          """v3: рівні (зняття ліквідності) та ордер-блоки. Без трендових індикаторів і без оптимізації параметрів.
          6 варіантів (2 сетапи x 3 таймфрейми) -> вибір ЛИШЕ на in-sample -> одна перевірка out-of-sample.
          ATR використовується тільки як міра волатильності (буфер стопу, фільтри).
          """
          import json, sys
          from dataclasses import dataclass
          import numpy as np
          import pandas as pd
 
          STOCKS = ["AAPL","MSFT","NVDA","AMD","TSLA","AMZN","META","GOOGL",
                    "AVGO","NFLX","JPM","XOM","UNH","CRM","COST"]
          ETFS = ["SPY","QQQ","IWM","DIA","XLF","XLE","XLK","XLV","XLI","XLP","XLY","XLU"]
 
          @dataclass(frozen=True)
          class C:
              k: int = 3              # півот: k барів з кожного боку
              level_age: int = 60     # рівень живе стільки барів
              impulse_atr: float = 1.5
              impulse_vol: float = 1.5
              ob_search: int = 5      # де шукати останню протилежну свічку
              ob_life: int = 20
              buf_atr: float = 0.25
              min_risk_atr: float = 0.5
              max_risk_atr: float = 3.0
              rr: float = 2.0
              time_stop: int = 20
              slip_bps: float = 5.0   # на кожну сторону (спред + ковзання)
              comm: float = 0.005     # $ за акцію на кожну сторону
              risk_pct: float = 0.005
              max_notional: float = 0.20
              max_open: int = 8
 
          def atr(d, n=14):
              pc = d.close.shift()
              tr = pd.concat([d.high-d.low, (d.high-pc).abs(), (d.low-pc).abs()], axis=1).max(axis=1)
              return tr.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
 
          def pivots(h, l, k):
              """Індекси півотів. Півот p стає ВІДОМИМ лише після закриття бару p+k."""
              ph = np.zeros(len(h), bool); pl = np.zeros(len(h), bool)
              for p in range(k, len(h)-k):
                  ph[p] = h[p] > h[p-k:p].max() and h[p] >= h[p+1:p+k+1].max()
                  pl[p] = l[p] < l[p-k:p].min() and l[p] <= l[p+1:p+k+1].min()
              return ph, pl
 
          def structure(d, k=2):
              """+1 після закриття вище останнього swing high, -1 після закриття нижче swing low."""
              h, l, c = d.high.values, d.low.values, d.close.values
              ph, pl = pivots(h, l, k)
              st, hi, lo, out = 0, np.nan, np.nan, np.zeros(len(d))
              for i in range(len(d)):
                  if i >= 2*k:
                      if ph[i-k]: hi = h[i-k]
                      if pl[i-k]: lo = l[i-k]
                  if c[i] > hi: st = 1
                  elif c[i] < lo: st = -1
                  out[i] = st
              return pd.Series(out, index=d.index)
 
          def daily_of(d):
              return d.groupby(d.index.normalize()).agg(
                  {"open":"first","high":"max","low":"min","close":"last","volume":"sum"})
 
          def to_4h(d):
              key = [d.index.normalize(), (d.index.hour*60 + d.index.minute >= 13*60+30)]
              return d.assign(ts=d.index).groupby(key).agg(ts=("ts","first"), open=("open","first"),
                  high=("high","max"), low=("low","min"), close=("close","last"),
                  volume=("volume","sum")).set_index("ts")
 
          def prepare(d, tf):
              """Тренд старшого ТФ (тиждень для 1D, день для 4H/1H) і скринер - тільки з ЗАВЕРШЕНИХ періодів."""
              x = d.copy()
              x["atr"] = atr(x)
              x["volr"] = x.volume / x.volume.rolling(20).mean().shift()
              dd = daily_of(d)
              if tf == "1d":
                  wk = dd.index.to_period("W-FRI")
                  htf = dd.groupby(wk).agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"})
                  x["trend"] = structure(htf).shift().reindex(x.index.to_period("W-FRI")).values
              else:
                  x["trend"] = structure(dd).shift().reindex(x.index.normalize()).values
              ok = ((dd.close > 10) & ((dd.close*dd.volume).rolling(20).mean() > 100e6)
                    & (atr(dd)/dd.close).between(0.01, 0.08))
              x["liquid"] = ok.astype(float).shift().reindex(x.index.normalize()).values == 1
              x["trend"] = x.trend.fillna(0)
              return x
 
          def arrays(x):
              return {c: x[c].values for c in ["open","high","low","close","atr","volr","trend","liquid"]}
 
          def exit_trade(a, i0, side, entry, stop, c, entry_is_limit):
              """Веде угоду з бару i0. Стоп і тейк в одному барі = стоп. Для лімітного входу
              тейк у барі входу не зараховується (порядок руху всередині бару невідомий)."""
              n = len(a["close"]); tgt = entry + side*c.rr*abs(entry-stop)
              for i in range(i0, min(i0+c.time_stop, n)):
                  o, h, l = a["open"][i], a["high"][i], a["low"][i]
                  if i > i0:
                      if side*(o-stop) <= 0: return i, o, "gap_stop"
                      if side*(o-tgt) >= 0:  return i, o, "gap_target"
                  if side*((l if side == 1 else h) - stop) <= 0: return i, stop, "stop"
                  if side*((h if side == 1 else l) - tgt) >= 0 and not (entry_is_limit and i == i0):
                      return i, tgt, "target"
              last = min(i0+c.time_stop, n)-1
              return last, a["close"][last], "time" if i0+c.time_stop <= n else "end"
 
          def record(a, t_idx, ticker, i0, side, raw_entry, stop, c, limit):
              i1, raw_exit, why = exit_trade(a, i0, side, raw_entry, stop, c, limit)
              risk = abs(raw_entry-stop); s = c.slip_bps/1e4
              gross = side*(raw_exit-raw_entry)/risk
              cost = (s*(raw_entry+raw_exit) + 2*c.comm)/risk
              marks = side*(a["close"][i0:i1]-raw_entry)/risk
              return dict(ticker=ticker, side=side, i0=i0, i1=i1, entry_time=t_idx[i0], exit_time=t_idx[i1],
                  entry=raw_entry, stop=stop, exit=raw_exit, reason=why, gross_R=gross, R=gross-cost,
                  risk_pct=risk/raw_entry, risk_atr=risk/a["atr"][max(i0-1,0)],
                  path=np.r_[marks, gross-cost], times=t_idx[i0:i1+1])
 
          def fit_stop(side, entry, stop, a_, c):
              risk = side*(entry-stop)
              if not np.isfinite(a_) or risk <= 0 or risk > c.max_risk_atr*a_: return None
              return entry - side*max(risk, c.min_risk_atr*a_)
 
          def scan(x, ticker, setup, c):
              """Один прохід зліва направо. У барі i спочатку виконуються ордери, створені ДО нього,
              і лише після закриття бару i оновлюються рівні та зони."""
              a, t = arrays(x), x.index
              o, h, l, cl, at = a["open"], a["high"], a["low"], a["close"], a["atr"]
              ph, pl = pivots(h, l, c.k)
              levels, zones, trades = [], [], []   # level=(side, price, pivot_i)
              pending, busy_until = None, -1
              last_hi = last_lo = np.nan
              for i in range(len(x)):
                  free = i > busy_until
                  # ---- виконання ----
                  if setup == "SWEEP" and pending and free:
                      side, stop0 = pending
                      if side*(o[i]-cl[i-1]) <= at[i-1]:
                          stop = fit_stop(side, o[i], stop0, at[i-1], c)
                          if stop is not None:
                              tr = record(a, t, ticker, i, side, o[i], stop, c, False)
                              trades.append(tr); busy_until = tr["i1"]
                  pending = None
                  if setup == "OB":
                      keep = []
                      for z in zones:
                          side, top, bot, born, stop0 = z      # top - ближній край (вхід), bot - дальній
                          touched = (l[i] < top) if side == 1 else (h[i] > top)
                          if not touched:
                              keep.append(z); continue
                          if i <= busy_until or a["trend"][i] != side or not a["liquid"][i]:
                              continue                          # перший дотик використано
                          price = min(o[i], top) if side == 1 else max(o[i], top)
                          stop = fit_stop(side, price, stop0, at[born], c)
                          if stop is not None:
                              tr = record(a, t, ticker, i, side, price, stop, c, True)
                              trades.append(tr); busy_until = tr["i1"]
                      zones = keep
                  if i < 25 or not np.isfinite(at[i]): continue
                  # ---- після закриття бару i ----
                  p = i-c.k
                  if p >= c.k:
                      if ph[p]: last_hi = h[p]; levels.append((-1, h[p], p))
                      if pl[p]: last_lo = l[p]; levels.append((1, l[p], p))
                  if setup == "SWEEP":
                      keep, hits = [], []
                      for side, price, born in levels:
                          if i-born > c.level_age: continue
                          pierced = l[i] < price if side == 1 else h[i] > price
                          if not pierced: keep.append((side, price, born)); continue
                          back = cl[i] > price if side == 1 else cl[i] < price
                          clv = (cl[i]-l[i])/max(h[i]-l[i], 1e-9)
                          good = clv >= 0.5 if side == 1 else clv <= 0.5
                          if back and good and a["trend"][i] == side and a["liquid"][i]: hits.append(side)
                      levels = keep                              # проколотий рівень більше не діє
                      if hits and i >= busy_until:
                          side = hits[0]
                          extreme = l[i] if side == 1 else h[i]
                          pending = (side, extreme - side*c.buf_atr*at[i])
                  else:
                      zones = [z for z in zones if i-z[3] < c.ob_life and z[0]*(cl[i]-z[2]) >= 0]
                      for side in (1, -1):
                          ref = last_hi if side == 1 else last_lo
                          broke = side*(cl[i]-ref) > 0 and side*(cl[i-1]-ref) <= 0   # злам структури
                          if not (broke and side*(cl[i]-o[i]) >= c.impulse_atr*at[i-1]
                                  and a["volr"][i] >= c.impulse_vol): continue
                          for j in range(i-1, i-1-c.ob_search, -1):
                              if side*(cl[j]-o[j]) < 0:          # остання протилежна свічка
                                  top, bot = (h[j], l[j]) if side == 1 else (l[j], h[j])
                                  zones.append((side, top, bot, i, bot - side*c.buf_atr*at[i]))
                                  break
              return trades
 
          def portfolio(trades, c):
              """Не більше max_open позицій; ризик risk_pct, позиція <= max_notional капіталу."""
              open_, taken = [], []
              for tr in sorted(trades, key=lambda r: (r["entry_time"], r["ticker"])):
                  open_ = [e for e in open_ if e > tr["entry_time"]]
                  if len(open_) < c.max_open:
                      open_.append(tr["exit_time"]); taken.append(tr)
              return taken
 
          def equity(taken, c):
              inc = {}
              for tr in taken:
                  w = min(c.risk_pct, c.max_notional*tr["risk_pct"])
                  prev = 0.0
                  for ts, v in zip(tr["times"], tr["path"]):
                      inc[ts] = inc.get(ts, 0.0) + w*(v-prev); prev = v
              return 1 + pd.Series(inc).sort_index().cumsum()
 
          def month_ci(tr, n=3000):
              g = pd.DataFrame(dict(m=[r["entry_time"].to_period("M") for r in tr], R=[r["R"] for r in tr]))
              g = g.groupby("m").R.agg(["sum","count"]).values
              pick = np.random.default_rng(1).integers(0, len(g), (n, len(g)))
              v = g[pick,0].sum(1)/g[pick,1].sum(1)
              return [round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])]
 
          def stats(trades, c):
              taken = portfolio(trades, c)
              if len(taken) < 2: return dict(trades=len(taken))
              R = np.array([r["R"] for r in taken]); G = np.array([r["gross_R"] for r in taken])
              pf = lambda v: round(float(v[v > 0].sum()/max(-v[v < 0].sum(), 1e-9)), 2)
              eq = np.r_[1.0, equity(taken, c).values]
              wins, losses = R[R > 0], R[R < 0]
              out = dict(trades=len(R), win_rate=round(100*float((R > 0).mean()), 1),
                  profit_factor=pf(R), pf_gross=pf(G), avg_R=round(float(R.mean()), 3),
                  avg_R_gross=round(float(G.mean()), 3), cost_R=round(float((G-R).mean()), 3),
                  payoff=round(float(wins.mean()/-losses.mean()), 2) if len(wins) and len(losses) else None,
                  max_dd_pct=round(100*float((eq/np.maximum.accumulate(eq)-1).min()), 1),
                  total_return_pct=round(100*float(eq[-1]-1), 1),
                  t_stat=round(float(R.mean()/R.std()*np.sqrt(len(R))), 2), ci95=month_ci(taken))
              for name, s in (("long", 1), ("short", -1)):
                  v = np.array([r["R"] for r in taken if r["side"] == s])
                  out[name] = dict(n=len(v), win=round(100*float((v > 0).mean()), 1) if len(v) else None,
                                   avg_R=round(float(v.mean()), 3) if len(v) else None, pf=pf(v) if len(v) else None)
              out["exits"] = {w: dict(n=int(sum(r["reason"] == w for r in taken)),
                                      sum_R=round(float(sum(r["R"] for r in taken if r["reason"] == w)), 1))
                              for w in sorted({r["reason"] for r in taken})}
              return out
 
          def placebo(prep, taken, c, start, end, runs):
              """Той самий тікер, напрямок, тренд і ширина стопу в ATR - але випадковий бар замість рівня."""
              rng = np.random.default_rng(7)
              cache, pools = {}, {}
              for t, x in prep.items():
                  cache[t] = (arrays(x), x.index)
                  w = (x.index >= start) & (x.index < end) & x.liquid.values & np.isfinite(x.atr.values)
                  for s in (1, -1):
                      pool = np.flatnonzero(w & (x.trend.values == s)) + 1
                      pools[t, s] = pool[pool < len(x)]
              real = np.mean([r["R"] for r in taken]); res = []
              for _ in range(runs):
                  v = []
                  for r in taken:
                      pool = pools[r["ticker"], r["side"]]
                      if not len(pool): continue
                      a, idx = cache[r["ticker"]]
                      i = int(pool[rng.integers(len(pool))])
                      stop = a["open"][i] - r["side"]*r["risk_atr"]*a["atr"][i-1]
                      v.append(record(a, idx, r["ticker"], i, r["side"], a["open"][i], stop, c, False)["R"])
                  res.append(np.mean(v))
              return dict(random_avg_R=round(float(np.mean(res)), 3),
                          beats_random_pct=round(100*float(np.mean(np.array(res) < real)), 1))
 
          def run_all(prep, setup, c):
              return [tr for t, x in prep.items() for tr in scan(x, t, setup, c)]
 
          def window(trades, a, b):
              return [r for r in trades if a <= r["entry_time"] < b]
 
          def bounds(prep, tf):
              first = min(x.index[0] for x in prep.values())
              end = max(x.index[-1] for x in prep.values()) + pd.Timedelta(days=1)
              if tf == "1d": return pd.Timestamp("2010-01-01"), pd.Timestamp("2020-01-01"), end
              start = first + pd.Timedelta(days=60)
              return start, start + (end-start)*0.6, end
 
          def save(trades, path):
              pd.DataFrame([{k: v for k, v in r.items() if k not in ("path","times","i0","i1")}
                            for r in trades]).to_csv(path, index=False)
 
          def study(frames, etf_daily, outdir, runs=200, c=C()):
              table, store = [], {}
              for tf, data in frames.items():
                  prep = {t: prepare(d, tf) for t, d in data.items()}
                  start, split, end = bounds(prep, tf)
                  for setup in ("SWEEP", "OB"):
                      trades = run_all(prep, setup, c)
                      ins = stats(window(trades, start, split), c)
                      oos = stats(window(trades, split, end), c)
                      store[setup, tf] = (prep, trades, start, split, end)
                      table.append(dict(setup=setup, tf=tf, period=f"{start.date()} | {split.date()} | {end.date()}",
                                        in_sample=ins, out_of_sample=oos))
                      save(portfolio(window(trades, start, end), c), f"{outdir}/trades_{setup}_{tf}.csv")
                      print(setup, tf, "готово", flush=True)
              # ---- вибір лише за in-sample ----
              ok = [r for r in table if r["in_sample"]["trades"] >= 100]
              rep = dict(variants=table)
              if not ok:
                  rep["verdict"] = "НЕДОСТАТНЬО УГОД"; return rep
              best = max(ok, key=lambda r: r["in_sample"]["t_stat"])
              setup, tf = best["setup"], best["tf"]
              prep, trades, start, split, end = store[setup, tf]
              taken = portfolio(window(trades, split, end), c)
              oos = best["out_of_sample"]
              sel = dict(setup=setup, tf=tf, in_sample=best["in_sample"], out_of_sample=oos)
              if len(taken) > 1:
                  sel.update(placebo(prep, taken, c, split, end, runs))
                  from dataclasses import replace
                  c2 = replace(c, slip_bps=2*c.slip_bps, comm=2*c.comm)
                  sel["double_costs_avg_R"] = stats(window(run_all(prep, setup, c2), split, end), c2).get("avg_R")
                  checks = {"PF>1.5": oos["profit_factor"] > 1.5, "угод>=100": oos["trades"] >= 100,
                            "CI_нижня>0": oos["ci95"][0] > 0, "краще_за_95%_випадкових": sel["beats_random_pct"] >= 95,
                            "плюс_при_подвійних_витратах": (sel["double_costs_avg_R"] or 0) > 0,
                            "плюс_in_sample": best["in_sample"]["avg_R"] > 0}
                  sel["checks"] = {k: bool(v) for k, v in checks.items()}
                  rep["verdict"] = ("ПРОЙДЕНО (далі paper trading)" if all(checks.values())
                                    else "НЕ ПРОЙДЕНО - не торгувати")
              else:
                  rep["verdict"] = "НЕДОСТАТНЬО УГОД поза вибіркою"
              if etf_daily:   # контроль без відбору переможців, на вибір не впливає
                  ep = {t: prepare(d, "1d") for t, d in etf_daily.items()}
                  et = run_all(ep, setup, c)
                  a, s, e = bounds(ep, "1d")
                  rep["etf_control_1d"] = dict(setup=setup, in_sample=stats(window(et, a, s), c),
                                               out_of_sample=stats(window(et, s, e), c))
              rep["selected"] = sel
              return rep
 
          def markdown(rep):
              md = [f"## Рівні та ордер-блоки: {rep['verdict']}", "",
                    "| Сетап | ТФ | Вибірка | Угод | WR % | PF | PF без витрат | Сер. R | MaxDD % | Long R | Short R |",
                    "|" + "---|"*11]
              for r in rep["variants"]:
                  for label, key in (("IS","in_sample"), ("OOS","out_of_sample")):
                      s = r[key]
                      md.append(f"| {r['setup']} | {r['tf']} | {label} | {s['trades']} | {s.get('win_rate')} | "
                          f"{s.get('profit_factor')} | {s.get('pf_gross')} | {s.get('avg_R')} | {s.get('max_dd_pct')} | "
                          f"{s.get('long',{}).get('avg_R')} | {s.get('short',{}).get('avg_R')} |")
              sel = rep.get("selected")
              if sel:
                  o = sel["out_of_sample"]
                  md += ["", f"### Обрано за IS: {sel['setup']} {sel['tf']}",
                      f"- OOS: PF {o.get('profit_factor')}, сер. R {o.get('avg_R')}, CI95 {o.get('ci95')}, "
                      f"середній виграш/програш {o.get('payoff')}",
                      f"- Випадкові входи: сер. R {sel.get('random_avg_R')}; система краща за {sel.get('beats_random_pct')}% прогонів",
                      f"- Подвійні витрати: сер. R {sel.get('double_costs_avg_R')}",
                      "- Перевірки: " + ", ".join(f"{k}: {'так' if v else 'ні'}" for k, v in sel.get("checks", {}).items())]
              if "etf_control_1d" in rep:
                  e = rep["etf_control_1d"]
                  md.append(f"- Контроль ETF 1D: IS PF {e['in_sample'].get('profit_factor')}, "
                            f"OOS PF {e['out_of_sample'].get('profit_factor')}")
              return "\n".join(md) + "\n"
 
          # ---------------- самоперевірка ----------------
          def synthetic(n, seed, tickers, freq="1d"):
              rng = np.random.default_rng(seed); out = {}
              if freq == "1d": idx = pd.bdate_range("2008-01-01", periods=n)
              else:
                  days = pd.bdate_range("2024-01-02", periods=n//7)
                  idx = pd.DatetimeIndex([d+pd.Timedelta(hours=9.5+j) for d in days for j in range(7)])
              sd = 0.018 if freq == "1d" else 0.007
              for t in tickers:
                  c = 100*np.exp(np.cumsum(rng.normal(0, sd, len(idx))))
                  o = np.r_[c[0], c[:-1]]*np.exp(rng.normal(0, sd/5, len(idx)))
                  out[t] = pd.DataFrame(dict(open=o,
                      high=np.maximum(o,c)*(1+np.abs(rng.normal(0, sd/2, len(idx)))),
                      low=np.minimum(o,c)*(1-np.abs(rng.normal(0, sd/2, len(idx)))),
                      close=c, volume=rng.lognormal(15.8, 0.5, len(idx))), index=idx)
              return out
 
          def selftest():
              c = C()
              for tf, n, cuts in (("1d", 2500, (700, 1500, 2200)), ("1h", 3500, (1001, 2003, 3001))):
                  d = synthetic(n, 5, ["A","B","C","D"], tf)
                  for setup in ("SWEEP","OB"):
                      full = run_all({t: prepare(x, tf) for t, x in d.items()}, setup, c)
                      assert len(full) > 5, (tf, setup, len(full))
                      for cut in cuts:
                          short = run_all({t: prepare(x.iloc[:cut], tf) for t, x in d.items()}, setup, c)
                          end = d["A"].index[cut-1]
                          sig = lambda ts: [(r["ticker"], r["entry_time"], r["side"], round(r["entry"], 8),
                                             round(r["stop"], 8)) for r in ts if r["entry_time"] <= end]
                          assert sig(full) == sig(short), f"look-ahead {tf} {setup} {cut}"
              print("OK  look-ahead: входи та стопи не залежать від майбутніх барів")
              idx = pd.bdate_range("2024-01-01", periods=3)
              def ar(rows):
                  return arrays(pd.DataFrame(rows, columns=["open","high","low","close"], index=idx[:len(rows)])
                                .assign(atr=2.0, volr=1.0, trend=1.0, liquid=True))
              a = ar([(100,110,95,100)])
              assert exit_trade(a, 0, 1, 100, 98, c, False)[2] == "stop"
              a = ar([(100,105,99,104), (104,105,103,104)])
              assert exit_trade(a, 0, 1, 100, 98, c, True)[2] != "target"
              a = ar([(100,101,99,100), (90,91,89,90)])
              i, px, why = exit_trade(a, 0, 1, 100, 98, c, False)
              assert why == "gap_stop" and px == 90
              print("OK  виконання: стоп має пріоритет, ліміт без тейку в барі входу, геп за open")
              g = {"SWEEP": [], "OB": []}
              for seed in range(8):
                  p = {t: prepare(x, "1d") for t, x in synthetic(2500, 100+seed, STOCKS[:8]).items()}
                  for s in g: g[s] += [r["gross_R"] for r in run_all(p, s, c)]
              for s, v in g.items():
                  m = float(np.mean(v)); print(f"OK  випадкові дані {s}: угод {len(v)}, R без витрат {m:+.3f}")
                  assert m < 0.07, "підозра на look-ahead"
 
          def main():
              if "--selftest" in sys.argv: return selftest()
              import os, yfinance as yf
              os.makedirs("results", exist_ok=True)
              def get(tickers, interval, **kw):
                  raw = yf.download(tickers, interval=interval, auto_adjust=True, group_by="ticker",
                                    progress=False, threads=False, **kw)
                  out = {}
                  for t in tickers:
                      try: d = raw[t].dropna().rename(columns=str.lower)[["open","high","low","close","volume"]]
                      except KeyError: continue
                      if d.index.tz is not None: d.index = d.index.tz_convert("America/New_York").tz_localize(None)
                      now = pd.Timestamp.now(tz="America/New_York")
                      if now.hour < 17: d = d[d.index < now.tz_localize(None).normalize()]
                      if len(d) > 500: out[t] = d
                  missing = [t for t in tickers if t not in out]
                  if missing: sys.exit(f"Не завантажились ({interval}): {missing}. Повторіть пізніше.")
                  return out
              daily = get(STOCKS, "1d", start="2008-01-01")
              hourly = get(STOCKS, "1h", period="730d")
              etf = get(ETFS, "1d", start="2008-01-01")
              rep = study({"1d": daily, "4h": {t: to_4h(d) for t, d in hourly.items()}, "1h": hourly},
                          etf, "results")
              json.dump(rep, open("results/report_levels.json","w"), indent=2, ensure_ascii=False, default=str)
              md = markdown(rep); open("results/summary.md","w").write(md); print(md)
 
          if __name__ == "__main__":
              main()
          PYEOF
      - name: Selftest
        run: python levels.py --selftest
      - name: Backtest
        run: |
          python levels.py
          cat results/summary.md >> "$GITHUB_STEP_SUMMARY"
      - uses: actions/upload-artifact@v4
        with: { name: results-levels, path: results }
 
