import json, joblib, altair as alt, pandas as pd, streamlit as st
from data_generator import PLATFORMS, CITIES
from features import build, REASONS, COLS

st.set_page_config(page_title="Honest ETA Engine", layout="wide")

@st.cache_resource
def load():
    return joblib.load("model.joblib"), json.load(open("metrics.json"))
M, metrics = load()

with st.sidebar:
    st.header("Order details")
    platform = st.selectbox("App type", list(PLATFORMS))
    city = st.selectbox("City", list(CITIES))
    dist = st.slider("Distance (km)", .3, 18.0, float(PLATFORMS[platform][3]))
    hour = st.slider("Hour of day", 7, 23, 19)
    rain = ["No rain", "Light", "Heavy"].index(st.radio("Rain", ["No rain", "Light", "Heavy"]))
    traffic = st.slider("Traffic (0-10)", 0.0, 10.0, 5.0)
    batch = st.slider("Orders in the rider's batch", 1, 3, 1)
    items = st.slider("Items", 1, 25, 3)
    festival = int(st.checkbox("Festival day"))

row = build(pd.DataFrame([dict(platform=platform, city=city, hour=hour, rain=rain, traffic=traffic,
    festival=festival, batch=batch, items=items, distance_km=dist)]))
a = max(5, M["lo"].predict(row)[0] - M["q"][rain])
b = M["hi"].predict(row)[0] + M["q"][rain]
mid = min(max(M["mid"].predict(row)[0], a), b)

single = M["point"].predict(row)[0]
top = max(90, b + 10)
pos = lambda v: 100 * v / top
st.markdown(f"""<style>
.block-container{{padding-top:3rem;max-width:1100px}}
.hero{{background:linear-gradient(135deg,#123c46,#1f6f78);color:#fff;border-radius:20px;padding:28px 32px}}
.hero .big{{font-size:clamp(44px,8vw,76px);font-weight:800;line-height:1.1;color:#ffd166}}
.track{{position:relative;height:14px;background:#ffffff33;border-radius:7px;margin:18px 0 6px}}
.band{{position:absolute;height:14px;background:#ffd166;border-radius:7px}}
.dot{{position:absolute;top:-4px;width:6px;height:22px;background:#fff;border-radius:3px}}
.ends{{display:flex;justify-content:space-between;font-size:13px;opacity:.75}}
[data-testid="stMetric"]{{background:#eef6f6;border-radius:14px;padding:14px 18px}}
</style>
<div class="hero"><div>Honest ETA Engine: your {platform} order in {city} arrives in</div>
<div class="big">{a:.0f}–{b:.0f} min</div>
<div class="track"><div class="band" style="left:{pos(a)}%;width:{pos(b-a)}%"></div>
<div class="dot" style="left:{pos(mid)}%"></div></div>
<div class="ends"><span>0 min</span><span>{top:.0f} min</span></div></div>""", unsafe_allow_html=True)
st.write("")
c1, c2, c3 = st.columns(3)
c1.metric("Most likely", f"{mid:.0f} min")
c2.metric("Single-number model", f"{single:.0f} min")
c3.metric("Range width", f"{b-a:.0f} min")

left, right = st.columns(2, gap="large")
with left:
    st.subheader("What moves this ETA")
    contrib = M["mid"].predict(row, pred_contrib=True)[0]
    by_col = dict(zip(COLS, contrib[:-1]))
    why = pd.DataFrame([(k, sum(by_col[c] for c in v)) for k, v in REASONS.items()], columns=["Reason", "Minutes"])
    st.altair_chart(alt.Chart(why).mark_bar(cornerRadius=4).encode(
        x="Minutes:Q", y=alt.Y("Reason:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
        color=alt.condition("datum.Minutes > 0", alt.value("#e4572e"), alt.value("#2a9d5c")),
        tooltip=["Reason", alt.Tooltip("Minutes:Q", format="+.1f")]), width="stretch")
    st.caption(f"Red adds time, green saves it, compared with a typical order of {contrib[-1]:.0f} min.")
with right:
    st.subheader("Possible savings (your assumptions)")
    orders = st.number_input("Orders per day", 1000, 10_000_000, 100_000, step=1000)
    coupon = st.number_input("Compensation per late order (₹)", 0, 200, 30)
    share = st.slider("Late orders that get compensation (%)", 0, 100, 20) / 100
    saved = (metrics["late_naive"] - metrics["late_honest"]) * orders * share * coupon
    st.metric("Estimated saving per day", f"₹{saved:,.0f}")
    st.caption("Late means later than the promised time. A longer promise can cost orders; not modelled.")

st.subheader("How trustworthy is the range?")
st.write(f"On unseen test orders the range held {metrics['coverage']:.1%} of the time (target 90%). "
         "Data is synthetic.")
st.image("coverage.png")
