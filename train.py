import json, joblib, numpy as np, pandas as pd, lightgbm as lgb
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data_generator import generate
from features import build

df = generate(); df.to_csv("orders.csv", index=False)
tr, cal, te = df.iloc[:15000], df.iloc[15000:20000], df.iloc[20000:]   # time-ordered

def fit(**kw):
    return lgb.LGBMRegressor(n_estimators=250, learning_rate=.04, num_leaves=31,
        min_child_samples=50, verbose=-1, random_state=1, **kw).fit(build(tr), tr.delivery_min)

point = fit(objective="regression")
lo, mid, hi = [fit(objective="quantile", alpha=a) for a in (.05, .5, .95)]

def conformal_q(d):
    s = np.maximum(lo.predict(build(d)) - d.delivery_min, d.delivery_min - hi.predict(build(d)))
    k = min(int(np.ceil((len(s)+1)*.9)), len(s))
    return float(np.sort(s)[k-1])

# separate correction per rain level, so heavy rain is calibrated on its own
q = {int(k): conformal_q(g) for k, g in cal.groupby("rain")}
corr = te.rain.map(q).to_numpy()
low, high = lo.predict(build(te)) - corr, hi.predict(build(te)) + corr
y = te.delivery_min.to_numpy()
res = te.assign(covered=(y >= low) & (y <= high), width=high-low)

m = dict(
    point_mae=float(np.abs(point.predict(build(te)) - y).mean()),
    coverage=float(res.covered.mean()),
    raw_coverage=float(((y >= lo.predict(build(te))) & (y <= hi.predict(build(te)))).mean()),
    late_naive=float((y > point.predict(build(te))).mean()),
    late_honest=float((y > high).mean()),
    avg_width=float(res.width.mean()),
    by_platform=res.groupby("platform").covered.mean().to_dict(),
    by_rain={["No rain", "Light", "Heavy"][k]: v for k, v in res.groupby("rain").covered.mean().items()})
json.dump(m, open("metrics.json", "w"), indent=2)
joblib.dump(dict(lo=lo, mid=mid, hi=hi, point=point, q=q), "model.joblib")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for a, key, t in zip(ax, ["by_platform", "by_rain"], ["By app type", "By rain"]):
    a.barh(list(m[key]), list(m[key].values()), color="#1f6f78")
    a.axvline(.9, color="#c0392b", ls="--"); a.set_xlim(0, 1); a.set_title(f"Range coverage: {t}")
plt.tight_layout(); plt.savefig("coverage.png", dpi=130)
print(json.dumps(m, indent=2))
