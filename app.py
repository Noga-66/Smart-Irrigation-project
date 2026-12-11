"""SmartIrrigate AI - Streamlit dashboard.
Run from the folder that contains this file:  streamlit run app.py
Optional inputs next to app.py: POWER_Point_Daily_*.csv and the results_300/ and results_3000/ folders from the notebook."""
import statistics

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

import core

st.set_page_config(page_title="SmartIrrigate AI", page_icon="🌿", layout="wide")
FOREST, EMERALD, LIGHT, BLUE, ORANGE = "#14532d", "#10b981", "#a7f3d0", "#2563eb", "#f59e0b"
PAL = [EMERALD, BLUE, ORANGE, FOREST, "#8b5cf6", "#ef4444"]
PAGES = ["Dashboard", "Weather & NASA Data", "Crop Management", "Fuzzy Logic", "Optimization",
         "Results & Comparison", "Irrigation Schedule", "Settings"]

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp {{ font-family:'Inter',sans-serif; }}
.stApp {{ background:#f4f6f5; }}
.block-container {{ padding-top:4.5rem; max-width:1250px; }}
h1,h2,h3 {{ color:{FOREST}; }}
[data-testid="stSidebar"] {{ background:{FOREST}; }}
[data-testid="stSidebar"] * {{ color:#e7f5ec !important; }}

/* page navigation: a row of pills in the main area, so it works on phones too */
div[role="radiogroup"] {{ gap:6px; flex-wrap:wrap; }}
div[role="radiogroup"] label {{ background:#fff; border:1px solid #d1ddd6; border-radius:99px; padding:6px 14px;
                              transition:background .2s ease, border-color .2s ease; }}
div[role="radiogroup"] label:hover {{ border-color:{EMERALD}; }}
div[role="radiogroup"] label:has(input:checked) {{ background:{FOREST}; border-color:{FOREST}; }}
div[role="radiogroup"] label:has(input:checked) p {{ color:#fff !important; }}
div[role="radiogroup"] label > div:first-child, div[role="radiogroup"] label [data-baseweb="radio"] {{ display:none; }}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {{ color:#1f2937 !important; }}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{ background:#ffffff; }}

.card {{ background:#fff; border-radius:14px; padding:18px 20px; box-shadow:0 1px 6px #0000000f; margin-bottom:14px;
        animation:rise .5s ease both; }}
.kpi {{ background:#fff; border-radius:14px; padding:16px 18px; box-shadow:0 1px 6px #0000000f;
       border-left:5px solid {EMERALD}; margin-bottom:10px; animation:rise .5s ease both;
       transition:transform .2s ease, box-shadow .2s ease; }}
.kpi:hover {{ transform:translateY(-2px); box-shadow:0 8px 18px #0000001a; }}
.kpi b {{ display:block; font-size:1.7rem; color:{FOREST}; animation:pop .6s ease both; }}
.kpi span {{ color:#64748b; font-size:.82rem; display:block; }}
.pill {{ background:{LIGHT}; color:{FOREST}; padding:3px 12px; border-radius:99px; font-size:.8rem; font-weight:600;
        display:inline-flex; align-items:center; gap:6px; }}
.dot {{ width:8px; height:8px; border-radius:50%; background:{EMERALD}; display:inline-block;
       animation:pulse 1.8s infinite; }}

@keyframes rise {{ from {{ opacity:0; transform:translateY(12px); }} to {{ opacity:1; transform:none; }} }}
@keyframes pop {{ from {{ opacity:0; transform:scale(.9); }} to {{ opacity:1; transform:none; }} }}
@keyframes pulse {{ 0% {{ box-shadow:0 0 0 0 {EMERALD}aa; }} 70% {{ box-shadow:0 0 0 8px {EMERALD}00; }}
                    100% {{ box-shadow:0 0 0 0 {EMERALD}00; }} }}

@media (max-width:640px) {{
  .block-container {{ padding:4rem 16px 2rem !important; }}
  .kpi b {{ font-size:1.35rem; }}
  .kpi span {{ font-size:.78rem; }}
  h2 {{ font-size:1.35rem !important; }}
}}
@media (prefers-reduced-motion:reduce) {{
  *, *::before, *::after {{ animation:none !important; transition:none !important; }}
}}
</style>""", unsafe_allow_html=True)


# ---------------- helpers ----------------
@st.cache_data(show_spinner="Computing ETo, soil water and fuzzy priorities...")
def load_model(text):
    return core.build_model(text)

@st.cache_data(show_spinner=False)
def solve(alg, params, demands, weights, budget, evals, seed, imm=False):
    return core.run_one(alg, dict(params), list(demands), list(weights), budget, evals, seed, imm)

@st.cache_data(show_spinner=False)
def run_batch(alg, params, demands, weights, budget, evals, seeds, imm):
    return [solve(alg, params, demands, weights, budget, evals, s, imm) for s in seeds]

def find_power_csv():
    for folder in [core.APP_DIR, core.APP_DIR / "data"]:
        hits = sorted(folder.glob("POWER_Point_Daily*.csv"))
        if hits:
            return hits[0]
    return None

def to_num(rows):
    df = pd.DataFrame(rows)
    for c in df.columns:
        try:
            df[c] = pd.to_numeric(df[c])
        except (ValueError, TypeError):
            pass
    return df

def plot(fig, h=340):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="white", plot_bgcolor="white",
                      font_family="Inter", legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(gridcolor="#eef2f0"); fig.update_yaxes(gridcolor="#eef2f0")
    st.plotly_chart(fig, width="stretch")

def kpi(col, value, label, i=0):
    col.markdown(f'<div class="kpi" style="animation-delay:{i * 0.08:.2f}s"><b>{value}</b><span>{label}</span></div>',
                 unsafe_allow_html=True)

def header(title, sub):
    st.markdown(f"## {title}")
    st.caption(sub)

def week_picker(key):
    labels = [f"{w['start']} → {w['end']}" for w in usable]
    i = st.selectbox("Week", range(len(usable)), index=len(usable) // 2, format_func=lambda i: labels[i], key=key)
    return usable[i]

def params_ui(alg, key, base):
    """Parameter inputs, starting from `base` (default or notebook-tuned). The key changes with the base,
    so switching between default and tuned values refreshes the inputs."""
    p = {}
    cols = st.columns(len(core.GRID[alg]))
    for c, (name, opts) in zip(cols, core.GRID[alg].items()):
        d = base[name]
        wkey = f"{key}{alg}{name}{d}"
        if isinstance(d, int):
            p[name] = int(c.number_input(name, 4, 200, d, step=2, key=wkey))
        else:
            p[name] = float(c.number_input(name, float(min(opts)) / 2, float(max(opts)) * 2, float(d),
                                           step=float(min(opts)) / 2, key=wkey, format="%.4g"))
    return p


# ---------------- sidebar: data source ----------------
with st.sidebar:
    st.markdown("### 🌿 SmartIrrigate AI\nIntelligent Water Management")
    up = st.file_uploader("NASA POWER daily CSV", type="csv")

if up is not None:
    text, source = up.getvalue().decode("utf-8", "ignore"), up.name
else:
    path = find_power_csv()
    if path is None:
        st.title("SmartIrrigate AI")
        st.info("Upload the NASA POWER CSV from the sidebar (or place `POWER_Point_Daily_*.csv` next to `app.py`). "
                "Nothing is shown until real data is loaded: the dashboard never displays placeholder numbers.")
        st.stop()
    text, source = path.read_text(encoding="utf-8", errors="ignore"), path.name

try:
    rows, meta, checks, weeks = load_model(text)
except core.DataError as e:
    st.title("SmartIrrigate AI")
    st.error(str(e))
    if e.checks:
        st.dataframe(pd.DataFrame({"Check": list(e.checks), "Issues": list(e.checks.values())}),
                     hide_index=True, width="stretch")
    st.stop()
except Exception as e:  # anything else unexpected in the file
    st.title("SmartIrrigate AI")
    st.error(f"Could not read this file: {e}")
    st.stop()

usable = [w for w in weeks if sum(w["need_L"]) >= 1.0]
df = pd.DataFrame(rows); df["date"] = pd.to_datetime(df["date"])
CROPS = [z["crop"] for z in core.ZONES]
S = st.session_state; S.setdefault("evals", 3000); S.setdefault("runs", 30)

# notebook study results next to app.py
studies = {}
for p in sorted(core.APP_DIR.glob("results_*")):
    s = core.load_study(p)
    if s and core.budget_of(s) is not None:
        studies[core.budget_of(s)] = s
TUNED = studies[300]["best"] if 300 in studies else None  # budget 300 is what the notebook uses for the schedule

def settings_for(alg, tuned):
    return TUNED[alg] if (tuned and TUNED) else core.DEFAULT[alg]

def notebook_best_algorithm():
    return core.best_tuned_algorithm(studies[300]) if 300 in studies else None

with st.sidebar:
    st.caption(f"Data: {source}")
    st.caption(f"{len(rows):,} days · {len(weeks)} weeks · latitude {meta['latitude']}°N, {meta['elevation_m']:.0f} m")
    st.caption(f"Notebook results: {', '.join(f'budget {b}' for b in sorted(studies)) or 'none found'}")


# ---------------- navigation ----------------
page = st.radio("Section", PAGES, horizontal=True, label_visibility="collapsed", key="nav")


# ---------------- pages ----------------
def page_dashboard():
    header("Smart Irrigation Dashboard", f"Farm overview · Qalyubia, Egypt ({meta['latitude']}°N) · NASA POWER daily data")
    st.markdown('<span class="pill"><span class="dot"></span>System active</span>', unsafe_allow_html=True)
    last, lw = rows[-1], usable[-1]
    c = st.columns(5)
    kpi(c[0], f"{last['t_mean']:.1f} °C", f"Temperature · {last['date']}", 0)
    kpi(c[1], f"{statistics.mean(lw['theta']) * 100:.1f} %", f"Soil moisture (θ, zone mean) · week of {lw['start']}", 1)
    kpi(c[2], f"{last['eto']:.2f}", f"Daily ETo (mm/day) · {last['date']}", 2)
    kpi(c[3], len(core.ZONES), "Crop zones", 3)
    kpi(c[4], f"{len(rows):,}", f"Weather records · {rows[0]['date'].year}–{rows[-1]['date'].year}", 4)
    a, b = st.columns([3, 2])
    with a:
        st.markdown("#### Weather & irrigation overview (last 90 days)")
        t = df.tail(90); fig = go.Figure()
        fig.add_bar(x=t["date"], y=t["rain"], name="Rain (mm)", marker_color=BLUE)
        fig.add_scatter(x=t["date"], y=t["eto"], name="ETo (mm/day)", line=dict(color=EMERALD, width=3))
        fig.add_scatter(x=t["date"], y=t["t_mean"], name="Mean temp (°C)", line=dict(color=ORANGE), yaxis="y2")
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False)); plot(fig, 360)
    with b:
        st.markdown(f"#### Crop priority · week of {lw['start']}")
        pairs = sorted(zip(CROPS, lw["scores"]), key=lambda p: p[1])  # ascending, so the highest priority is on top
        fig = go.Figure(go.Bar(y=[p[0] for p in pairs], x=[p[1] for p in pairs], orientation="h",
                               marker_color=EMERALD, text=[f"{p[1]:.0f}" for p in pairs], textposition="outside"))
        fig.update_xaxes(range=[0, 100], title="Fuzzy priority (0-100)"); plot(fig, 360)
    st.markdown(f"#### Weekly water requirement per crop (litres) · week of {lw['start']}")
    st.dataframe(pd.DataFrame({"Zone": [z["name"] for z in core.ZONES], "Crop": CROPS,
                               "Need (L)": [round(v) for v in lw["need_L"]],
                               "Soil moisture θ": [round(v, 3) for v in lw["theta"]],
                               "Weight": [round(v, 4) for v in lw["weights"]]}), hide_index=True, width="stretch")

def page_weather():
    header("Weather & NASA Data", "NASA POWER daily records, validated and converted to FAO-56 reference evapotranspiration")
    years = sorted(df["date"].dt.year.unique())
    c = st.columns(3)
    ys = c[0].multiselect("Year", years, default=years)
    var = c[1].selectbox("Variable", {"t_mean": "Temperature (°C)", "rain": "Rainfall (mm)", "humidity": "Humidity (%)",
                                      "wind": "Wind (m/s)", "solar": "Solar (MJ/m²/day)", "eto": "ETo (mm/day)"}.keys())
    agg = c[2].selectbox("Resolution", ["Daily", "Weekly", "Monthly"], index=1)
    d = df[df["date"].dt.year.isin(ys)].set_index("date")
    if agg != "Daily":
        d = d.resample("W" if agg == "Weekly" else "MS").agg("sum" if var == "rain" else "mean", numeric_only=True)
    fig = go.Figure(go.Scatter(x=d.index, y=d[var], line=dict(color=EMERALD, width=2), fill="tozeroy", fillcolor="#10b98122"))
    plot(fig, 360)
    a, b = st.columns(2)
    with a:
        st.markdown("#### Yearly totals (FAO-56 Penman-Monteith)")
        ann = df.groupby(df["date"].dt.year).agg(total_ETo_mm=("eto", "sum"), mean_ETo=("eto", "mean"), rain_mm=("rain", "sum")).round(2)
        st.dataframe(ann, width="stretch")
    with b:
        st.markdown("#### Data quality report")
        st.dataframe(pd.DataFrame({"Check": list(checks), "Issues": list(checks.values()),
                                   "Status": ["✅ pass" if v == 0 else "❌ fail" for v in checks.values()]}),
                     hide_index=True, width="stretch")
    with st.expander("Raw data"):
        st.dataframe(df[df["date"].dt.year.isin(ys)], width="stretch")
    st.download_button("Download daily data + ETo (CSV)", df.to_csv(index=False), "daily_eto.csv")

def page_crops():
    header("Crop Management", "Five irrigation zones · FAO-56 soil-water balance, weekly time step")
    st.dataframe(pd.DataFrame(core.ZONES).rename(columns={"name": "zone", "area": "area_m2", "root_m": "root_depth_m", "p": "depletion_p"}),
                 hide_index=True, width="stretch")
    st.caption(f"θ field capacity = {core.THETA_FC}, θ wilting point = {core.THETA_WP}, application efficiency = {core.EFFICIENCY}")
    wk = [w["start"] for w in weeks]
    mode = st.radio("Show", ["Weekly water need (L)", "Soil moisture θ"], horizontal=True)
    fig = go.Figure()
    for i, z in enumerate(core.ZONES):
        y = [w["need_L"][i] if mode.startswith("Weekly") else w["theta"][i] for w in weeks]
        fig.add_scatter(x=wk, y=y, name=f"{z['name']} {z['crop']}", line=dict(color=PAL[i]))
    plot(fig, 380)

def page_fuzzy():
    header("Fuzzy Logic", "Mamdani-style priority: soil moisture × temperature → urgency, adjusted by crop sensitivity, stage and rain")
    a, b = st.columns(2)
    for col, name, sets, rng, unit in [(a, "Soil moisture", (core.MOISTURE_LOW, core.MOISTURE_MEDIUM, core.MOISTURE_HIGH), (0, .7), "θ"),
                                       (b, "Temperature", (core.TEMPERATURE_LOW, core.TEMPERATURE_MEDIUM, core.TEMPERATURE_HIGH), (5, 55), "°C")]:
        xs = np.linspace(*rng, 300); fig = go.Figure()
        for lab, tri, colr in zip(["Low", "Medium", "High"], sets, [ORANGE, EMERALD, BLUE]):
            fig.add_scatter(x=xs, y=[core.membership(v, tri) for v in xs], name=lab, line=dict(color=colr, width=3))
        fig.update_layout(title=f"{name} membership functions"); fig.update_xaxes(title=unit)
        with col: plot(fig, 280)
    st.markdown("#### Try your own inputs")
    c = st.columns(5)
    th = c[0].slider("Soil moisture θ", 0.0, 0.5, 0.20, 0.01); tp = c[1].slider("Temperature °C", 5.0, 50.0, 32.0)
    rn = c[2].slider("Rain (mm/week)", 0.0, 40.0, 0.0); se = c[3].slider("Sensitivity", 0.5, 1.0, 0.8); sg = c[4].slider("Growth stage", 0.5, 1.0, 0.9)
    rules, base, mod, score = core.fuzzy_detail(th, tp, rn, se, sg)
    st.dataframe(pd.DataFrame([{"Rule": r, "Firing strength": round(s, 3), "Output": o} for r, s, o in rules]), hide_index=True, width="stretch")
    c = st.columns(3)
    kpi(c[0], f"{base:.1f}", "Base priority (weighted average of rules)", 0)
    kpi(c[1], f"×{mod:.3f}", "Sensitivity × stage × rain modifier", 1)
    kpi(c[2], f"{score:.1f}", "Final priority (1-100)", 2)
    st.markdown("#### Priority of each crop in a selected week")
    w = week_picker("fz")
    st.dataframe(pd.DataFrame({"Crop": CROPS, "θ": np.round(w["theta"], 3), "Priority score": np.round(w["scores"], 1), "Weight": np.round(w["weights"], 4)}),
                 hide_index=True, width="stretch")

def page_optimization():
    header("Optimization", "min J(x) = Σ wᵢ (1 − xᵢ/Dᵢ)²  s.t.  0 ≤ xᵢ ≤ Dᵢ,  Σ xᵢ ≤ B   ·   constraints handled by a repair function")
    c = st.columns(4)
    alg = c[0].selectbox("Algorithm", list(core.ALG), format_func=lambda a: f"{a} · {core.FULL_NAME[a]}")
    frac = c[1].slider("Water availability (% of need)", 10, 100, 70, 5) / 100
    evals = c[2].number_input("Evaluations", 100, 20000, S["evals"], 100); seed = c[3].number_input("Random seed", 0, 10**6, 0)
    tuned = st.checkbox("Use the notebook's tuned settings (budget 300)", value=TUNED is not None, disabled=TUNED is None,
                        help="Needs results_300/best_settings.json next to app.py.")
    w = week_picker("opt")
    with st.expander("Algorithm parameters & diversity", expanded=True):
        p = params_ui(alg, "o", settings_for(alg, tuned))
        imm = st.checkbox("Diversity preservation (random immigrants)", disabled=alg not in core.HAS_DIVERSITY,
                          help="Available for GA, PSO, DE, GWO. Replaces the worst 20% when diversity < 0.05.")
    D, W = w["need_L"], w["weights"]; B = frac * sum(D)
    if st.button("▶ Run optimisation", type="primary"):
        S["opt_result"] = (alg, solve(alg, tuple(p.items()), tuple(D), tuple(W), B, int(evals), int(seed), imm), D, B)
    if "opt_result" in S:
        alg_r, o, D, B = S["opt_result"]
        c = st.columns(5)
        kpi(c[0], f"{o['J']:.5f}", "Best J", 0); kpi(c[1], f"{o['qp']:.5f}", "Convex optimum J* (KKT)", 1)
        kpi(c[2], f"{o['gap']:.4f} %", "Gap to optimum", 2); kpi(c[3], f"{o['time']:.2f} s", "Execution time", 3)
        kpi(c[4], o["violations"], "Constraint violations", 4)
        a, b = st.columns(2)
        with a:
            fig = go.Figure(go.Scatter(y=o["history"], line=dict(color=EMERALD, width=3))); fig.update_layout(title="Convergence curve")
            fig.update_yaxes(type="log", title="best J"); fig.update_xaxes(title="generation / iteration"); plot(fig)
        with b:
            fig = go.Figure(go.Scatter(y=o["diversity"], line=dict(color=BLUE, width=3))); fig.update_layout(title="Population diversity")
            fig.update_xaxes(title="generation / iteration"); plot(fig)
        fig = go.Figure(); fig.add_bar(x=CROPS, y=D, name="Need", marker_color=LIGHT); fig.add_bar(x=CROPS, y=o["x"], name="Allocated", marker_color=EMERALD)
        fig.update_layout(barmode="overlay", title=f"Allocation of {B:,.0f} L ({alg_r})"); plot(fig, 300)

def notebook_study_view():
    if not studies:
        st.info("No results_* folders found next to app.py. Copy results_300 and/or results_3000 from the notebook.")
        return
    budget = st.selectbox("Evaluation budget", sorted(studies), format_func=lambda b: f"{b} evaluations", key="nb_budget")
    s = studies[budget]
    if not s["test_summary"]:
        st.warning("test_summary.csv is missing from this folder.")
        return
    ts = to_num(s["test_summary"]).sort_values("mean_gap_pct").reset_index(drop=True)
    c = st.columns(3)
    kpi(c[0], ts.loc[0, "setting"], "Best mean gap on the test weeks", 0)
    kpi(c[1], f"{ts.loc[0, 'mean_gap_pct']:.4f} %", "Its mean gap to the optimum", 1)
    kpi(c[2], f"{int(ts.loc[0, 'runs'])}", "Runs per setting", 2)
    st.markdown("#### Mean gap to the optimum, test weeks (lower is better)")
    colours = [BLUE if "default" in x else (EMERALD if "tuned" in x and "diversity" not in x else ORANGE) for x in ts["setting"]]
    fig = go.Figure(go.Bar(y=ts["setting"], x=ts["mean_gap_pct"], orientation="h", marker_color=colours,
                           text=[f"{v:.3f}" for v in ts["mean_gap_pct"]], textposition="outside"))
    fig.update_yaxes(autorange="reversed"); fig.update_xaxes(title="mean gap (%)"); plot(fig, 440)
    st.dataframe(ts, hide_index=True, width="stretch")
    a, b = st.columns(2)
    with a:
        st.markdown("#### Statistics (notebook)")
        if s["statistics"]:
            st.markdown("\n".join(f"- {line}" for line in s["statistics"].strip().splitlines()))
        if s["pairwise"]:
            st.dataframe(to_num(s["pairwise"]), hide_index=True, width="stretch")
    with b:
        st.markdown("#### Tuned settings")
        if s["best"]:
            st.json(s["best"])
        else:
            st.warning("best_settings.json is missing. Run the helper cell in the notebook.")
        if s["instances"]:
            with st.expander("Weeks used for tuning and testing"):
                st.write("**Tuning (2023–2024):**", ", ".join(s["instances"]["tune"]))
                st.write("**Test (2025):**", ", ".join(s["instances"]["test"]))

def live_comparison_view():
    st.caption("Runs all six algorithms on any week you pick. The notebook study numbers are in the other tab.")
    c = st.columns(4)
    frac = c[0].slider("Water availability (% of need)", 10, 100, 35, 5) / 100
    evals = c[1].number_input("Evaluations per run", 100, 20000, S["evals"], 100)
    runs = c[2].number_input("Independent runs", 5, 100, S["runs"])
    tuned = c[3].checkbox("Tuned settings (budget 300)", value=TUNED is not None, disabled=TUNED is None)
    w = week_picker("cmp"); imm = st.checkbox("Enable diversity preservation (GA, PSO, DE, GWO)")
    D, W = w["need_L"], w["weights"]; B = frac * sum(D); seeds = tuple(range(int(runs)))
    if st.button("▶ Run comparison", type="primary"):
        res = {}
        bar = st.progress(0.0)
        for k, a in enumerate(core.ALG):
            res[a] = run_batch(a, tuple(settings_for(a, tuned).items()), tuple(D), tuple(W), B, int(evals), seeds, imm)
            bar.progress((k + 1) / 6)
        S["cmp_result"] = (res, D, W, B, seeds, tuned); bar.empty()
    if "cmp_result" in S:
        res, D, W, B, seeds, tuned_used = S["cmp_result"]
        st.caption("Settings: " + ("notebook-tuned" if tuned_used else "defaults"))
        base = core.objective(core.priority_first(D, W, B), D, W)
        tab = []
        for a, rs in res.items():
            J = [r["J"] for r in rs]
            tab.append({"Algorithm": a, "Best J": min(J), "Mean J": np.mean(J), "Std": np.std(J, ddof=1), "Median": np.median(J), "Worst J": max(J),
                        "Mean gap %": np.mean([r["gap"] for r in rs]), "Mean time (s)": np.mean([r["time"] for r in rs])})
        t = pd.DataFrame(tab).round({"Best J": 6, "Mean J": 6, "Std": 6, "Median": 6, "Worst J": 6, "Mean gap %": 4, "Mean time (s)": 4})
        st.dataframe(t, hide_index=True, width="stretch")
        st.caption(f"Priority-first baseline J = {base:.5f} · convex optimum J* = {list(res.values())[0][0]['qp']:.5f} · {len(seeds)} runs per algorithm, seeds {seeds[0]}…{seeds[-1]}")
        a, b = st.columns(2)
        with a:
            fig = go.Figure()
            for i, (k, rs) in enumerate(res.items()): fig.add_box(y=[r["gap"] for r in rs], name=k, marker_color=PAL[i])
            fig.update_layout(title="Gap to optimum (%) over runs", showlegend=False); plot(fig)
        with b:
            fig = go.Figure()
            for i, (k, rs) in enumerate(res.items()):
                m = np.mean([np.interp(np.linspace(0, 1, 100), np.linspace(0, 1, len(r["history"])), r["history"]) for r in rs], axis=0)
                fig.add_scatter(x=np.linspace(0, 100, 100), y=m, name=k, line=dict(color=PAL[i]))
            fig.update_layout(title="Mean convergence (log scale)"); fig.update_yaxes(type="log"); fig.update_xaxes(title="% of run"); plot(fig)
        best = t.loc[t["Mean J"].idxmin(), "Algorithm"]
        st.markdown(f"#### Statistical test · best mean = **{best}**, paired Wilcoxon signed-rank on final J, Holm-corrected")
        ps = []
        for a in res:
            if a == best: continue
            x, y = [r["J"] for r in res[best]], [r["J"] for r in res[a]]
            try: p = stats.wilcoxon(x, y).pvalue
            except ValueError: p = 1.0
            ps.append((a, p))
        order = sorted(range(len(ps)), key=lambda i: ps[i][1]); adj = {}; run = 0
        for rank, i in enumerate(order): run = max(run, min(1.0, ps[i][1] * (len(ps) - rank))); adj[ps[i][0]] = run
        st.dataframe(pd.DataFrame([{"vs": a, "p (raw)": p, "p (Holm)": adj[a], "Significant (α=0.05)": "yes" if adj[a] < .05 else "no"} for a, p in ps]),
                     hide_index=True, width="stretch")
        runs_df = pd.DataFrame([{"algorithm": a, "seed": s, "J": r["J"], "gap_pct": r["gap"], "time_s": r["time"]} for a, rs in res.items() for s, r in zip(seeds, rs)])
        st.download_button("Download all runs with seeds (CSV)", runs_df.to_csv(index=False), "comparison_runs.csv")

def page_results():
    header("Results & Comparison", "Notebook study on the 2025 test weeks (30 seeds), and a live comparison on any week")
    t1, t2 = st.tabs(["Notebook study", "Live comparison"])
    with t1:
        notebook_study_view()
    with t2:
        live_comparison_view()

def page_schedule():
    header("Irrigation Schedule", "Recommended weekly water per crop · same method as the notebook's final schedule (5 seeds, 3000 evaluations)")
    names = list(core.ALG)
    best_alg = notebook_best_algorithm()
    c = st.columns(4)
    alg = c[0].selectbox("Algorithm", names, index=names.index(best_alg) if best_alg else names.index("DE"),
                         format_func=lambda a: f"{a} · {core.FULL_NAME[a]}" + (" (best in notebook)" if a == best_alg else ""))
    frac = c[1].slider("Water availability (% of need)", 10, 100, 70, 5) / 100
    evals = c[2].number_input("Evaluations", 100, 20000, 3000, 100)
    tuned = c[3].checkbox("Tuned settings (budget 300)", value=TUNED is not None, disabled=TUNED is None)
    params = settings_for(alg, tuned)

    def best_of(w, n=5):
        D, W = w["need_L"], w["weights"]; B = frac * sum(D)
        runs = [solve(alg, tuple(params.items()), tuple(D), tuple(W), B, int(evals), s) for s in range(n)]
        return min(runs, key=lambda r: r["J"]), B

    w = week_picker("sch"); o, B = best_of(w)
    out = pd.DataFrame({"week_start": str(w["start"]), "zone": [z["name"] for z in core.ZONES], "crop": CROPS, "priority": np.round(w["scores"], 1),
                        "need_L": np.round(w["need_L"]), "recommended_L": np.round(o["x"]),
                        "coverage_pct": np.round([100 * x / d if d > 0 else 100 for x, d in zip(o["x"], w["need_L"])], 1)})
    c = st.columns(3)
    kpi(c[0], f"{sum(w['need_L']):,.0f} L", "Water required", 0)
    kpi(c[1], f"{B:,.0f} L", "Water available", 1)
    kpi(c[2], f"{sum(o['x']):,.0f} L", "Water allocated", 2)
    st.dataframe(out, hide_index=True, width="stretch")
    fig = go.Figure(); fig.add_bar(x=CROPS, y=out["need_L"], name="Required", marker_color=LIGHT); fig.add_bar(x=CROPS, y=out["recommended_L"], name="Recommended", marker_color=EMERALD)
    fig.update_layout(barmode="group"); plot(fig, 300)
    st.download_button("Export this week (CSV)", out.to_csv(index=False), "irrigation_week.csv")
    if st.button("Generate the full schedule for all weeks"):
        bar, allr = st.progress(0.0), []
        for k, wk in enumerate(usable):
            oo, _ = best_of(wk)
            allr += [[str(wk["start"]), z["name"], z["crop"], round(d), round(x), round(100 * x / d, 1) if d > 0 else 100.0]
                     for z, d, x in zip(core.ZONES, wk["need_L"], oo["x"])]
            bar.progress((k + 1) / len(usable))
        full = pd.DataFrame(allr, columns=["week_start", "zone", "crop", "need_L", "recommended_L", "coverage_pct"])
        st.download_button("Download full schedule (CSV)", full.to_csv(index=False), "final_irrigation_schedule.csv")

def page_settings():
    header("Settings", "Defaults and the data this dashboard is using")
    S["evals"] = st.number_input("Default evaluation budget", 100, 20000, S["evals"], 100)
    S["runs"] = st.number_input("Default number of independent runs", 5, 100, S["runs"])
    st.markdown("#### Site")
    st.json({"latitude": meta["latitude"], "elevation_m": meta["elevation_m"], "records": len(rows), "weeks": len(weeks), "usable weeks": len(usable)})
    st.markdown("#### Notebook results found next to app.py")
    st.dataframe(pd.DataFrame([{"folder": s["folder"], "best_settings.json": s["best"] is not None,
                                "instances.json": s["instances"] is not None, "test_summary.csv": s["test_summary"] is not None,
                                "statistics.txt": s["statistics"] is not None} for s in studies.values()]),
                 hide_index=True, width="stretch")

PAGE_FUNCS = {"Dashboard": page_dashboard, "Weather & NASA Data": page_weather, "Crop Management": page_crops,
              "Fuzzy Logic": page_fuzzy, "Optimization": page_optimization, "Results & Comparison": page_results,
              "Irrigation Schedule": page_schedule, "Settings": page_settings}
PAGE_FUNCS[page]()
