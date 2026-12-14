"""Conjugate Beam Method Solver — Streamlit + Plotly + SymPy.
Units: kN, m, kN·m.  Loads: downward positive.  Point moment M0: clockwise positive.
Sign convention for results: M sagging +, θ counter-clockwise +, Δ upward + (negative = downward).
"""
import numpy as np, pandas as pd, sympy as sp, streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Conjugate Beam Solver", page_icon="🏗️", layout="wide")
x, s = sp.symbols("x s")
EI = sp.Symbol("EI", positive=True)
R = lambda v: sp.nsimplify(v, rational=True)
T = lambda e: sp.latex(e).replace("Rc", "R^{*}").replace("Mc", "M^{*}")
TOL = 1e-9
SUP_R = {"Pin": 2, "Roller": 1, "Fixed": 3, "Guided": 2, "Internal Hinge": 0, "Free Overhang": 0}
LP, LU, LT_, LM = "Point Load P", "UDL w", "Triangular/Trapezoidal w1→w2", "Point Moment M0"
MK = {"Pin": "triangle-up", "Roller": "circle", "Fixed": "square", "Guided": "diamond",
      "Internal Hinge": "circle", "Free": "x"}


# ───────────────────────── statics + conjugate engine ─────────────────────────
class Unstable(Exception): pass


def sect(F, Mo, D, xm, X):
    """Bending moment at X from everything located left of xm.
    F: (x, upward force) · Mo: (x, CCW moment) · D: (a, b, upward intensity f(s))."""
    e = sp.Integer(0)
    for xi, f in F:
        if xi < xm: e += f * (X - R(xi))
    for xi, m in Mo:
        if xi < xm: e -= m
    for a, b, f in D:
        if a < xm: e += sp.integrate(f * (X - s), (s, R(a), R(b) if xm >= b else X))
    return e


def lin_solve(eqs, unk):
    if not unk or len(unk) != len(eqs): raise Unstable()
    sol = sp.solve(eqs, unk, dict=True)
    if not sol or any(u not in sol[0] or sol[0][u].free_symbols & set(unk) for u in unk): raise Unstable()
    return sol[0]


def fy(F, D): return sum(f for _, f in F) + sum(sp.integrate(f, (s, R(a), R(b))) for a, b, f in D)


def solve_real(P):
    L = P["L"]; F, Mo, unk, H, D = [], [], [], [], []
    for t, xs in P["sup"]:
        n = f"{xs:g}"
        if t in ("Pin", "Roller", "Fixed"): u = sp.Symbol(f"R_{n}"); unk.append(u); F.append((xs, u))
        if t in ("Fixed", "Guided"): u = sp.Symbol(f"M_{n}"); unk.append(u); Mo.append((xs, u))
        if t == "Internal Hinge": H.append(xs)
    for l in P["loads"]:
        if l["t"] == "P": F.append((l["x"], -R(l["v"])))
        elif l["t"] == "M": Mo.append((l["x"], -R(l["v"])))
        else:
            a, b, w1, w2 = R(l["a"]), R(l["b"]), R(l["w1"]), R(l["w2"])
            D.append((l["a"], l["b"], -(w1 + (w2 - w1) * (s - a) / (b - a))))
    eqs = [(r"\sum F_y=0", fy(F, D)), (r"\sum M_{x=L}=0\ (\circlearrowleft +)", sect(F, Mo, D, L + 1, R(L)))]
    eqs += [(rf"M(x={h:g})=0\ \text{{(hinge)}}", sect(F, Mo, D, h - 1e-9, R(h))) for h in H]
    sol = lin_solve([e for _, e in eqs], unk)
    F = [(a, f.subs(sol)) for a, f in F]; Mo = [(a, m.subs(sol)) for a, m in Mo]
    pcs = []
    for a, b in zip(P["bp"][:-1], P["bp"][1:]):
        M = sp.expand(sect(F, Mo, D, (a + b) / 2, x)); k = zk(P, (a + b) / 2)
        pcs.append(dict(a=a, b=b, k=k, M=M, V=sp.diff(M, x), w=M / (R(k) * EI)))
    return dict(unk=unk, sol=sol, eqs=eqs, pieces=pcs)


def solve_conj(P, real):
    L = P["L"]; D = [(p["a"], p["b"], p["w"].subs(x, s)) for p in real["pieces"]]
    F, Mo, unk, H, tab, mk = [], [], [], [], [], []
    for e in (0.0, L):
        ts = [t for t, xs in P["sup"] if abs(xs - e) < TOL and t in ("Pin", "Roller", "Fixed", "Guided")]
        t = ts[0] if ts else None; n = f"{e:g}"
        if t in ("Pin", "Roller"):
            u = sp.Symbol(f"Rc_{n}"); unk.append(u); F.append((e, u)); mk.append((e, "Pin"))
            c, why = "Pin / roller (end)", "Δ = 0 ⇒ M* = 0;  θ ≠ 0 ⇒ V* ≠ 0"
        elif t == "Fixed":
            mk.append((e, "Free")); c, why = "Free end", "θ = 0, Δ = 0 ⇒ V* = 0, M* = 0"
        elif t == "Guided":
            u = sp.Symbol(f"Mc_{n}"); unk.append(u); Mo.append((e, u)); mk.append((e, "Guided"))
            c, why = "Guided (slider) end", "θ = 0 ⇒ V* = 0;  Δ ≠ 0 ⇒ M* ≠ 0"
        else:
            ur, um = sp.Symbol(f"Rc_{n}"), sp.Symbol(f"Mc_{n}"); unk += [ur, um]
            F.append((e, ur)); Mo.append((e, um)); mk.append((e, "Fixed"))
            c, why = "Fixed end", "free end: θ ≠ 0, Δ ≠ 0 ⇒ V* ≠ 0, M* ≠ 0"
        tab.append((t or "Free end", f"{e:g}", c, why))
    for t, xs in P["sup"]:
        if TOL < xs < L - TOL:
            n = f"{xs:g}"
            if t in ("Pin", "Roller"):
                H.append(xs); mk.append((xs, "Internal Hinge"))
                tab.append((t, n, "Internal hinge", "Δ = 0 ⇒ M* = 0;  θ continuous ⇒ V* continuous"))
            elif t == "Internal Hinge":
                u = sp.Symbol(f"Rc_{n}"); unk.append(u); F.append((xs, u)); mk.append((xs, "Roller"))
                tab.append((t, n, "Interior roller", "θ jumps ⇒ V* jumps;  Δ continuous ⇒ M* continuous"))
    eqs = [(r"\sum F_y^{*}=0", fy(F, D)), (r"\sum M^{*}_{x=L}=0\ (\circlearrowleft +)", sect(F, Mo, D, L + 1, R(L)))]
    eqs += [(rf"M^{{*}}(x={h:g})=0", sect(F, Mo, D, h - 1e-9, R(h))) for h in H]
    sol = lin_solve([e for _, e in eqs], unk)
    F = [(a, f.subs(sol)) for a, f in F]; Mo = [(a, m.subs(sol)) for a, m in Mo]
    pcs = []
    for p in real["pieces"]:
        Ms = sp.expand(sect(F, Mo, D, (p["a"] + p["b"]) / 2, x))
        pcs.append(dict(a=p["a"], b=p["b"], w=p["w"], de=Ms, th=sp.diff(Ms, x)))
    return dict(unk=unk, sol=sol, eqs=eqs, pieces=pcs, tab=tab, marks=mk)


# ───────────────────────── plotting ─────────────────────────
def curve(pcs, key, EIv, n=50):
    X, Y = [], []
    for p in pcs:
        xs = np.linspace(p["a"], p["b"], n)
        f = sp.lambdify(x, sp.sympify(p[key]).subs(EI, EIv), "numpy")
        X += list(xs); Y += list(np.broadcast_to(np.asarray(f(xs), dtype=float), xs.shape))
    return X, Y


def val(pcs, key, xe, EIv):
    for p in pcs:
        if p["a"] - 1e-9 <= xe <= p["b"] + 1e-9: return float(sp.N(sp.sympify(p[key]).subs({x: xe, EI: EIv})))


def draw_real(fig, row, P):
    A = dict(row=row, col=1); L = P["L"]
    fig.add_trace(go.Scatter(x=[0, L], y=[0, 0], mode="lines", line=dict(width=7, color="#444"),
                             hoverinfo="skip", showlegend=False), **A)
    if len(P["zones"]) > 1:
        for a, b, k in P["zones"]:
            fig.add_annotation(x=(a + b) / 2, y=-0.8, text=f"EI × {k:g}", showarrow=False, **A)
            if b < L - TOL: fig.add_vline(x=b, line_dash="dot", line_color="#999", **A)
    for t, xs in P["sup"]:
        if t == "Free Overhang": continue
        hinge = t == "Internal Hinge"
        fig.add_trace(go.Scatter(x=[xs], y=[0 if t in ("Fixed", "Internal Hinge") else -0.12], mode="markers+text",
                                 marker=dict(symbol=MK[t], size=12 if hinge else 20, color="white" if hinge else "#1f77b4",
                                             line=dict(width=2, color="#1f77b4")),
                                 text=[t], textposition="bottom center", hoverinfo="skip", showlegend=False), **A)
    wm = max([abs(l[k]) for l in P["loads"] if l["t"] in "UT" for k in ("w1", "w2")] + [1e-9])
    for l in P["loads"]:
        if l["t"] == "P":
            g = 1 if l["v"] >= 0 else -1
            fig.add_annotation(x=l["x"], y=0.05 * g, ax=0, ay=-55 * g, axref="pixel", ayref="pixel", showarrow=True,
                               arrowhead=2, arrowwidth=2, arrowcolor="crimson", text=f"{abs(l['v']):g} kN",
                               font=dict(color="crimson"), **A)
        elif l["t"] == "M":
            fig.add_annotation(x=l["x"], y=0.55, text=("↻ " if l["v"] > 0 else "↺ ") + f"{abs(l['v']):g} kN·m",
                               showarrow=False, font=dict(color="purple", size=14), **A)
        else:
            h1, h2 = l["w1"] / wm, l["w2"] / wm
            fig.add_trace(go.Scatter(x=[l["a"], l["a"], l["b"], l["b"]], y=[0, h1, h2, 0], fill="toself", mode="lines",
                                     line=dict(color="crimson", width=1), fillcolor="rgba(220,20,60,0.2)",
                                     hoverinfo="skip", showlegend=False), **A)
            txt = f"{l['w1']:g} kN/m" if l["t"] == "U" else f"{l['w1']:g} → {l['w2']:g} kN/m"
            fig.add_annotation(x=(l["a"] + l["b"]) / 2, y=max(h1, h2, 0) + 0.18, text=txt, showarrow=False,
                               font=dict(color="crimson"), **A)
    fig.update_yaxes(visible=False, range=[-1.4, 2.1], **A)


def beam_fig(P):
    fig = make_subplots(rows=1, cols=1); draw_real(fig, 1, P)
    fig.update_layout(height=320, margin=dict(t=30, b=10, l=10, r=10), title="Real beam")
    fig.update_xaxes(title="x (m)", range=[-0.05 * P["L"], 1.05 * P["L"]])
    return fig


def line(fig, row, X, Y, name, color, fill=True):
    fig.add_trace(go.Scatter(x=X, y=Y, name=name, line=dict(color=color), fill="tozeroy" if fill else None,
                             showlegend=False), row=row, col=1)


def aligned(P, real, conj, EIv, xs):
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.045, row_heights=[.2, .27, .27, .26],
                        subplot_titles=("Real beam", "Conjugate beam loaded with M/EI", "Slope  θ(x) = V*(x)  [rad]",
                                        "Deflection  Δ(x) = M*(x)  [m, + up]"))
    draw_real(fig, 1, P)
    X, Y = curve(real["pieces"], "w", EIv); line(fig, 2, X, Y, "M/EI", "teal")
    fig.add_trace(go.Scatter(x=[0, P["L"]], y=[0, 0], mode="lines", line=dict(width=4, color="#444"),
                             showlegend=False, hoverinfo="skip"), row=2, col=1)
    for xm_, nm in conj["marks"]:
        fig.add_trace(go.Scatter(x=[xm_], y=[0], mode="markers+text", text=[nm], textposition="top center",
                                 marker=dict(symbol=MK[nm], size=14, color="white" if nm == "Internal Hinge" else "#1f77b4",
                                             line=dict(width=2, color="#1f77b4")), showlegend=False,
                                 hoverinfo="skip"), row=2, col=1)
    X, Y = curve(conj["pieces"], "th", EIv); line(fig, 3, X, Y, "θ", "darkorange")
    X, Y = curve(conj["pieces"], "de", EIv); line(fig, 4, X, Y, "Δ", "royalblue")
    for r, k in ((3, "th"), (4, "de")):
        fig.add_trace(go.Scatter(x=[xs], y=[val(conj["pieces"], k, xs, EIv)], mode="markers",
                                 marker=dict(color="red", size=10), showlegend=False), row=r, col=1)
    for r in range(1, 5): fig.add_vline(x=xs, line_dash="dash", line_color="red", row=r, col=1)
    fig.update_xaxes(title="x (m)", row=4, col=1)
    fig.update_layout(height=980, hovermode="x unified", margin=dict(t=40, b=30))
    return fig


def sm_fig(P, real):
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[.25, .375, .375],
                        subplot_titles=("Real beam", "Shear force V(x) [kN]", "Bending moment M(x) [kN·m] (sagging +)"))
    draw_real(fig, 1, P)
    X, Y = curve(real["pieces"], "V", 1); line(fig, 2, X, Y, "V", "seagreen")
    X, Y = curve(real["pieces"], "M", 1); line(fig, 3, X, Y, "M", "firebrick")
    fig.update_xaxes(title="x (m)", row=3, col=1)
    fig.update_layout(height=820, hovermode="x unified", margin=dict(t=40, b=30))
    return fig


# ───────────────────────── solution write-up ─────────────────────────
def pieces_latex(pcs, key, name):
    for p in pcs: st.latex(rf"{name}(x)={T(p[key])},\qquad {p['a']:g}\le x\le {p['b']:g}")


def eqs_latex(eqs, sol, unk):
    for lab, e in eqs: st.latex(rf"{lab}:\quad {T(sp.Eq(sp.expand(e), 0))}")
    st.markdown("**Solving the equations:**")
    for u in unk: st.latex(rf"{T(u)}={T(sp.simplify(sol[u]))}")


def solution(P, real, conj):
    L = P["L"]
    st.header("Step-by-Step Solution")
    st.subheader("Step 1 — Given data")
    st.latex(rf"L={L:g}\ \text{{m}}")
    for a, b, k in P["zones"]: st.latex(rf"EI_{{[{a:g},{b:g}]}}={k:g}\,EI")
    for t, xs in P["sup"]: st.latex(rf"\text{{{t}}}\ \text{{at}}\ x={xs:g}\ \text{{m}}")
    for l in P["loads"]:
        if l["t"] == "P": st.latex(rf"P={l['v']:g}\,\text{{kN at }}x={l['x']:g}\,\text{{m}}")
        elif l["t"] == "M": st.latex(rf"M_0={l['v']:g}\,\text{{kN·m (clockwise +) at }}x={l['x']:g}\,\text{{m}}")
        else: st.latex(rf"w:\ {l['w1']:g}\to{l['w2']:g}\,\text{{kN/m on }}[{l['a']:g},{l['b']:g}]")

    st.subheader("Step 2 — Real-beam reactions (statics)")
    st.latex(r"r=\sum(\text{reaction components}),\quad \text{equations}=3+c")
    eqs_latex(real["eqs"], real["sol"], real["unk"])

    st.subheader("Step 3 — Bending moment M(x) of the real beam")
    st.latex(r"M(x)=\sum R_i\,(x-x_i)-\sum P_j\,(x-x_j)-\int_0^x w(s)(x-s)\,ds+\sum M_{0}-\sum M_{r}")
    pieces_latex(real["pieces"], "M", "M")

    st.subheader("Step 4 — Real supports → conjugate supports")
    st.table(pd.DataFrame(conj["tab"], columns=["Real support", "x (m)", "Conjugate support", "Reason"]))
    st.latex(r"\theta(x)=V^{*}(x),\qquad \Delta(x)=M^{*}(x),\qquad w^{*}(x)=\frac{M(x)}{EI}\ (\text{upward if }M>0)")

    st.subheader("Step 5 — Conjugate (M/EI) loading")
    for p in real["pieces"]:
        st.latex(rf"w^{{*}}(x)=\frac{{M(x)}}{{{p['k']:g}\,EI}}={T(p['w'])},\qquad {p['a']:g}\le x\le {p['b']:g}")

    st.subheader("Step 6 — Conjugate-beam equilibrium")
    eqs_latex(conj["eqs"], conj["sol"], conj["unk"])

    st.subheader("Step 7 — Integration: θ(x) = V*(x) and Δ(x) = M*(x)")
    st.latex(r"V^{*}(x)=V^{*}(a)+\int_a^x w^{*}(s)\,ds,\qquad M^{*}(x)=M^{*}(a)+\int_a^x V^{*}(s)\,ds")
    for p in conj["pieces"]:
        a, b = p["a"], p["b"]; st.markdown(f"**Segment {a:g} ≤ x ≤ {b:g} m**")
        th0, de0 = p["th"].subs(x, a), p["de"].subs(x, a)
        st.latex(rf"\theta(x)=\underbrace{{{T(th0)}}}_{{\theta({a:g})}}+\int_{{{a:g}}}^{{x}}\left({T(p['w'].subs(x, s))}\right)ds={T(p['th'])}")
        st.latex(rf"\Delta(x)=\underbrace{{{T(de0)}}}_{{\Delta({a:g})}}+\int_{{{a:g}}}^{{x}}\left({T(p['th'].subs(x, s))}\right)ds={T(p['de'])}")

    st.subheader("Step 8 — Slope and deflection at key points")
    pcs = conj["pieces"]
    for i, bp in enumerate(P["bp"]):
        p = pcs[max(i - 1, 0)] if i == len(P["bp"]) - 1 or i > 0 else pcs[0]
        st.latex(rf"x={bp:g}:\quad \theta={T(sp.simplify(p['th'].subs(x, bp)))},\qquad \Delta={T(sp.simplify(p['de'].subs(x, bp)))}")
    st.caption("Values at a hinge are the left-hand limit (θ jumps at a real internal hinge). Δ < 0 means downward.")


# ───────────────────────── units / state / presets ─────────────────────────
_k, _ft = 4.4482216, 0.3048
UNITS = {
    "SI Metric (kN, m)": dict(L="m", F="kN", w="kN/m", M="kN·m", EI="kN·m²", E="GPa", I="mm⁴", fL=1, fF=1, fw=1, fM=1,
                              fEI=1, fE=1e6, fI=1e-12, d1="mm", d1f=1e3, d2="m", d2f=1),
    "SI Small (N, mm)": dict(L="mm", F="N", w="N/mm", M="N·mm", EI="N·mm²", E="MPa", I="mm⁴", fL=1e-3, fF=1e-3, fw=1,
                             fM=1e-6, fEI=1e-9, fE=1e3, fI=1e-12, d1="mm", d1f=1e3, d2="m", d2f=1),
    "US Customary (kips, ft)": dict(L="ft", F="kips", w="kips/ft", M="kip·ft", EI="kip·ft²", E="ksi", I="in⁴", fL=_ft,
                                    fF=_k, fw=_k / _ft, fM=_k * _ft, fEI=_k * _ft ** 2, fE=6894.757, fI=.0254 ** 4,
                                    d1="in", d1f=1 / .0254, d2="ft", d2f=1 / _ft),
}
BAN = ("We cannot proceed to calculation: This beam is statically indeterminate (or unstable). "
       "The Conjugate Beam Method only applies to statically determinate beams.")
ss = st.session_state
zk = lambda sp_, xm: next(k for a, b, k in sp_["zones"] if a - 1e-9 <= xm <= b + 1e-9)


def nid(): ss.uid += 1; return ss.uid
def goto(n): ss.step = n; ss.show_sm = None


PRESETS = {
    "Simply Supported UDL": dict(L=6.0, z=[(0, 6, 1)], s=[("Pin", 0.0), ("Roller", 6.0)],
                                 l=[dict(t="U", a=0.0, b=6.0, w1=10.0, w2=10.0)]),
    "Overhanging + Triangular Load": dict(L=8.0, z=[(0, 8, 1)], s=[("Pin", 0.0), ("Roller", 5.0)],
                                          l=[dict(t="T", a=0.0, b=5.0, w1=0.0, w2=12.0), dict(t="P", x=8.0, v=10.0)]),
    "Stepped 2EI/EI + Hinge + Trapezoid": dict(L=10.0, z=[(0, 5, 2), (5, 10, 1)],
                                               s=[("Fixed", 0.0), ("Internal Hinge", 5.0), ("Roller", 10.0)],
                                               l=[dict(t="T", a=0.0, b=10.0, w1=6.0, w2=10.0)]),
    "Indeterminate 3-Support Beam": dict(L=9.0, z=[(0, 9, 1)], s=[("Pin", 0.0), ("Roller", 4.5), ("Roller", 9.0)],
                                         l=[dict(t="U", a=0.0, b=9.0, w1=10.0, w2=10.0)]),
}


def set_preset(name):
    P = PRESETS[name]; ss.ver += 1
    ss.cfg = dict(L=P["L"], sym=False, sepEI=False, EI=50000.0, E=2e8, I=2.5e-4, var=len(P["z"]) > 1,
                  zones=[dict(id=nid(), a=float(a), b=float(b), k=float(k)) for a, b, k in P["z"]],
                  sup=[dict(id=nid(), t=t, x=xx) for t, xx in P["s"]],
                  loads=[dict(id=nid(), **l) for l in P["l"]])


if "cfg" not in ss:
    ss.step, ss.uid, ss.ver, ss.show_sm, ss.unit = 1, 0, 0, None, list(UNITS)[0]
    set_preset("Simply Supported UDL")
U = UNITS[ss.unit]


def build_spec():
    c = ss.cfg; L = float(c["L"])
    if L <= 0: raise ValueError("Beam length must be positive.")
    sup = []
    for q in c["sup"]:
        t, xs = q["t"], min(max(q["x"], 0.0), L)
        if t in ("Fixed", "Guided") and TOL < xs < L - TOL: raise ValueError("Fixed / Guided supports are only allowed at the beam ends.")
        if t == "Internal Hinge" and not TOL < xs < L - TOL: raise ValueError("An internal hinge must be strictly inside the span.")
        sup.append((t, xs))
    sup.sort(key=lambda q: q[1]); loads = []
    for l in c["loads"]:
        t = l["t"]
        if t in "PM":
            if l["x"] > L + TOL: raise ValueError("A load is placed beyond the beam length.")
            loads.append(dict(t=t, x=l["x"], v=l["v"]))
        else:
            if not 0 <= l["a"] < l["b"] <= L + TOL: raise ValueError("Distributed loads need 0 ≤ x₁ < x₂ ≤ L.")
            loads.append(dict(t=t, a=l["a"], b=min(l["b"], L), w1=l["w1"], w2=l["w1"] if t == "U" else l["w2"]))
    zones = [(0.0, L, 1.0)]
    if c["var"]:
        zones = [(q["a"], q["b"], q["k"]) for q in sorted(c["zones"], key=lambda q: q["a"])]
        if not zones or abs(zones[0][0]) > 1e-6 or abs(zones[-1][1] - L) > 1e-6 or any(abs(zones[i][1] - zones[i + 1][0]) > 1e-6 for i in range(len(zones) - 1)) or any(k <= 0 for *_, k in zones):
            raise ValueError("EI zones must be contiguous from 0 to L, with multiplier k > 0.")
    pts = {0.0, L} | {xs for _, xs in sup} | {e for a, b, _ in zones for e in (a, b)}
    for l in loads: pts |= {l["x"]} if l["t"] in "PM" else {l["a"], l["b"]}
    return dict(L=L, sup=sup, loads=loads, zones=zones, bp=sorted({round(p, 9) for p in pts}))


ei_si = lambda: ss.cfg["E"] * ss.cfg["I"] if ss.cfg["sepEI"] else ss.cfg["EI"]


# ───────────────────────── drawing (unit-aware) ─────────────────────────
def xt(fig, P, row):
    tv = list(np.linspace(0, P["L"], 7))
    fig.update_xaxes(tickvals=tv, ticktext=[f"{v / U['fL']:.4g}" for v in tv], range=[-.03 * P["L"], 1.03 * P["L"]])
    fig.update_xaxes(title_text=f"x ({U['L']})", row=row, col=1)


def draw_real(fig, row, P):
    A = dict(row=row, col=1); L = P["L"]; fl = U["fL"]
    for a, b, k in P["zones"]:
        fig.add_trace(go.Scatter(x=[a, b], y=[0, 0], mode="lines", line=dict(width=min(4 + 4 * k, 26), color="#444"),
                                 hoverinfo="skip", showlegend=False), **A)
        if len(P["zones"]) > 1:
            fig.add_annotation(x=(a + b) / 2, y=-0.55, text=f"<b>{k:g}EI</b>", showarrow=False, font=dict(color="#555"), **A)
    for t, xs in P["sup"]:
        if t == "Free Overhang": continue
        h = t == "Internal Hinge"
        fig.add_trace(go.Scatter(x=[xs], y=[0 if t in ("Fixed", "Internal Hinge") else -0.12], mode="markers+text",
                                 marker=dict(symbol=MK[t], size=12 if h else 20, color="white" if h else "#1f77b4",
                                             line=dict(width=2, color="#1f77b4")), text=[t], textposition="bottom center",
                                 hoverinfo="skip", showlegend=False), **A)
    ps = sorted({0.0, L} | {xs for t, xs in P["sup"] if t != "Free Overhang"})
    for x1, x2 in zip(ps[:-1], ps[1:]):
        fig.add_trace(go.Scatter(x=[x1, x2], y=[-1.15, -1.15], mode="lines+markers", line=dict(color="#888", width=1),
                                 marker=dict(symbol="line-ns", size=10, color="#888"), hoverinfo="skip", showlegend=False), **A)
        fig.add_annotation(x=(x1 + x2) / 2, y=-1.15, yshift=10, text=f"{(x2 - x1) / fl:.4g} {U['L']}", showarrow=False,
                           font=dict(size=11, color="#666"), **A)
    wm = max([abs(l[k]) for l in P["loads"] if l["t"] in "UT" for k in ("w1", "w2")] + [1e-9])
    for l in P["loads"]:
        if l["t"] == "P":
            g = 1 if l["v"] >= 0 else -1
            fig.add_annotation(x=l["x"], y=0.05 * g, ax=0, ay=-55 * g, axref="pixel", ayref="pixel", showarrow=True,
                               arrowhead=2, arrowwidth=2, arrowcolor="crimson", text=f"{abs(l['v']) / U['fF']:.4g} {U['F']}",
                               font=dict(color="crimson"), **A)
        elif l["t"] == "M":
            fig.add_annotation(x=l["x"], y=0.55, text=("↻ " if l["v"] > 0 else "↺ ") + f"{abs(l['v']) / U['fM']:.4g} {U['M']}",
                               showarrow=False, font=dict(color="purple", size=14), **A)
        else:
            h1, h2 = l["w1"] / wm, l["w2"] / wm
            fig.add_trace(go.Scatter(x=[l["a"], l["a"], l["b"], l["b"]], y=[0, h1, h2, 0], fill="toself", mode="lines",
                                     line=dict(color="crimson", width=1), fillcolor="rgba(220,20,60,0.2)",
                                     hoverinfo="skip", showlegend=False), **A)
            n = len(np.arange(l["a"], l["b"], max((l["b"] - l["a"]) / 8, 1e-9)))
            for xa in np.linspace(l["a"], l["b"], max(n, 3)):
                hh = np.interp(xa, [l["a"], l["b"]], [h1, h2])
                if abs(hh) > 0.05:
                    fig.add_annotation(x=xa, y=0.04 * np.sign(hh), ax=0, ay=-abs(hh) * 40 * np.sign(hh), axref="pixel", ayref="pixel",
                                       showarrow=True, arrowhead=2, arrowwidth=1, arrowcolor="crimson", text="", **A)
            txt = f"{l['w1'] / U['fw']:.4g} {U['w']}" if l["t"] == "U" else f"{l['w1'] / U['fw']:.4g} → {l['w2'] / U['fw']:.4g} {U['w']}"
            fig.add_annotation(x=(l["a"] + l["b"]) / 2, y=max(h1, h2, 0) + 0.18, text=txt, showarrow=False, font=dict(color="crimson"), **A)
    fig.update_yaxes(visible=False, range=[-1.5, 2.1], **A)


def beam_fig(P):
    fig = make_subplots(rows=1, cols=1); draw_real(fig, 1, P); xt(fig, P, 1)
    fig.update_layout(height=340, margin=dict(t=30, b=10, l=10, r=10), title="Real beam")
    return fig


def aligned2(P, real, conj, EIv, sym, xs):
    ds, du = (1, "× 1/EI [SI]") if sym else (U["d1f"], U["d1"])
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.045, row_heights=[.2, .27, .27, .26],
                        subplot_titles=("① Real beam", "② Conjugate beam loaded with M/EI",
                                        "③ Slope θ(x) = V*(x)  " + ("[× 1/EI]" if sym else "[rad]"), f"④ Deflection Δ(x) = M*(x)  [{du}, + up]"))
    draw_real(fig, 1, P)
    X, Y = curve(real["pieces"], "w", EIv); line(fig, 2, X, Y, "M/EI", "teal")
    fig.add_trace(go.Scatter(x=[0, P["L"]], y=[0, 0], mode="lines", line=dict(width=4, color="#444"), showlegend=False, hoverinfo="skip"), row=2, col=1)
    for xm_, nm in conj["marks"]:
        fig.add_trace(go.Scatter(x=[xm_], y=[0], mode="markers+text", text=[nm], textposition="top center",
                                 marker=dict(symbol=MK[nm], size=14, color="white" if nm == "Internal Hinge" else "#1f77b4",
                                             line=dict(width=2, color="#1f77b4")), showlegend=False, hoverinfo="skip"), row=2, col=1)
    X, Y = curve(conj["pieces"], "th", EIv); line(fig, 3, X, Y, "θ", "darkorange")
    X, Y = curve(conj["pieces"], "de", EIv); line(fig, 4, X, [y * ds for y in Y], "Δ", "royalblue")
    for r, k, sc in ((3, "th", 1), (4, "de", ds)):
        fig.add_trace(go.Scatter(x=[xs], y=[val(conj["pieces"], k, xs, EIv) * sc], mode="markers", marker=dict(color="red", size=10), showlegend=False), row=r, col=1)
    for r in range(1, 5): fig.add_vline(x=xs, line_dash="dash", line_color="red", row=r, col=1)
    xt(fig, P, 4); fig.update_layout(height=1000, hovermode="x unified", margin=dict(t=40, b=30))
    return fig


def sm_fig2(P, real):
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[.25, .375, .375],
                        subplot_titles=("Real beam", f"Shear force V(x) [{U['F']}]", f"Bending moment M(x) [{U['M']}] (sagging +)"))
    draw_real(fig, 1, P)
    for r, key, fc, col, un in ((2, "V", U["fF"], "seagreen", U["F"]), (3, "M", U["fM"], "firebrick", U["M"])):
        X, Y = curve(real["pieces"], key, 1); Y = [y / fc for y in Y]; line(fig, r, X, Y, key, col); seen = set()
        for i in (int(np.argmax(Y)), int(np.argmin(Y))):
            if abs(Y[i]) > 1e-9 and (round(X[i], 6), round(Y[i], 6)) not in seen:
                seen.add((round(X[i], 6), round(Y[i], 6)))
                fig.add_trace(go.Scatter(x=[X[i]], y=[Y[i]], mode="markers+text", text=[f"{Y[i]:.4g} {un}"], textposition="top center",
                                         marker=dict(color=col, size=9), showlegend=False), row=r, col=1)
    xt(fig, P, 3); fig.update_layout(height=840, hovermode="x unified", margin=dict(t=40, b=30))
    return fig


def report(P, real, conj, ei_txt):
    rows = [("h", "Conjugate Beam Solution Summary (calculation in SI: kN, m)"), ("t", f"L = {P['L']:g} m;  {ei_txt}"), ("h", "Real-beam reactions")]
    rows += [("l", f"{T(u)}={T(real['sol'][u])}") for u in real["unk"]]
    rows.append(("h", "Real bending moment M(x)"))
    rows += [("l", rf"M(x)={T(p['M'])},\ {p['a']:g}\le x\le {p['b']:g}") for p in real["pieces"]]
    rows.append(("h", "Conjugate-beam reactions"))
    rows += [("l", f"{T(u)}={T(sp.simplify(conj['sol'][u]))}") for u in conj["unk"]]
    rows.append(("h", "Slope θ(x) = V*(x)"))
    rows += [("l", rf"\theta(x)={T(p['th'])},\ {p['a']:g}\le x\le {p['b']:g}") for p in conj["pieces"]]
    rows.append(("h", "Deflection Δ(x) = M*(x)  (+ up)"))
    rows += [("l", rf"\Delta(x)={T(p['de'])},\ {p['a']:g}\le x\le {p['b']:g}") for p in conj["pieces"]]
    txt = "\n".join(f"\n== {s} ==" if k == "h" else (s if k == "t" else "  " + s) for k, s in rows)
    body = "".join(f"<h2>{s}</h2>" if k == "h" else (f"<p>{s}</p>" if k == "t" else f"<p>$${s}$$</p>") for k, s in rows)
    html = ("<html><head><meta charset='utf-8'><script src='https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js'></script></head>"
            f"<body style='font-family:sans-serif;max-width:900px;margin:auto'>{body}</body></html>")
    return txt, html


# ───────────────────────── UI helpers ─────────────────────────
def badge(n):
    st.markdown(f"<span style='background:#1f77b4;color:#fff;padding:3px 12px;border-radius:12px;font-size:.85rem'>Step {n} of 4</span>",
                unsafe_allow_html=True)


def ni(d, fld, label, f, key, **kw):
    k = f"{key}_{ss.ver}"
    if k not in ss: ss[k] = float(d[fld] / f)
    d[fld] = st.number_input(label, key=k, format="%g", **kw) * f
    return d[fld]


def pos_row(q, cn, cs, hi):
    n, sl = f"pn{q['id']}_{ss.ver}", f"ps{q['id']}_{ss.ver}"
    if n not in ss: ss[n] = ss[sl] = float(round(q["x"] / U["fL"], 6))
    ss[n] = min(ss[n], hi); ss[sl] = min(ss[sl], hi)
    sync = lambda a, b: (lambda: ss.__setitem__(b, ss[a]))
    cn.number_input("x", 0.0, hi, key=n, format="%g", label_visibility="collapsed", on_change=sync(n, sl))
    cs.slider("x", 0.0, hi, key=sl, label_visibility="collapsed", on_change=sync(sl, n))
    q["x"] = ss[n] * U["fL"]


def rm(lst, i): ss.cfg[lst] = [q for q in ss.cfg[lst] if q["id"] != i]
def chg_unit(): ss.unit = ss.unit_w; ss.ver += 1


def add_sup():
    ss.cfg["sup"].append(dict(id=nid(), t=ss.add_s, x=0.0 if ss.add_s == "Fixed" else ss.cfg["L"] / 2))


def add_load():
    L, t = ss.cfg["L"], ss.add_l[0]
    base = {"P": dict(x=L / 2, v=10.0), "U": dict(a=0.0, b=L, w1=5.0, w2=5.0), "T": dict(a=0.0, b=L, w1=0.0, w2=10.0), "M": dict(x=L / 2, v=10.0)}[t]
    ss.cfg["loads"].append(dict(id=nid(), t=t, **base))


def add_zone():
    z = ss.cfg["zones"]; a = max([q["b"] for q in z], default=0.0)
    if a < ss.cfg["L"]: z.append(dict(id=nid(), a=a, b=ss.cfg["L"], k=1.0))


# ───────────────────────── screens ─────────────────────────
if ss.step == 1:
    badge(1)
    st.title("👋 Hello & Welcome to the Conjugate Beam Solver")
    st.markdown("""
The **Conjugate Beam Method** replaces the real beam with a fictitious *conjugate beam* of the same length, with transformed
supports, and loads it with the real beam's **M/EI diagram**. Then the conjugate **shear V\\*** equals the real **slope θ**,
and the conjugate **bending moment M\\*** equals the real **deflection Δ** — so a calculus problem becomes simple statics.
""")
    st.latex(r"\theta(x)=V^{*}(x),\qquad \Delta(x)=M^{*}(x)")
    st.button("Next → Draw Your Beam", type="primary", on_click=goto, args=(2,))

elif ss.step == 2:
    badge(2); c = ss.cfg
    st.button("← Back to Intro", on_click=goto, args=(1,))
    st.title("✏️ Draw Your Beam")
    ph = st.empty()
    with st.container(border=True):
        st.markdown("**Quick presets**")
        for col, name in zip(st.columns(4), PRESETS): col.button(name, on_click=set_preset, args=(name,), use_container_width=True)
    with st.container(border=True):
        st.subheader("1 · Units & beam length")
        st.selectbox("Unit system", list(UNITS), index=list(UNITS).index(ss.unit), key="unit_w", on_change=chg_unit)
        st.caption("Switching units converts everything you entered. Calculations run in kN, m internally.")
        ni(c, "L", f"Beam length L ({U['L']})", U["fL"], "L", min_value=0.01)
    with st.container(border=True):
        st.subheader("2 · Flexural rigidity (EI)")
        c["sym"] = st.checkbox("Symbolic EI mode — show answers in terms of 1/EI", c["sym"], key=f"sym{ss.ver}")
        if not c["sym"]:
            c["sepEI"] = st.radio("EI input", ["Direct EI value", "Separate E and I"], horizontal=True, index=int(c["sepEI"]), key=f"sep{ss.ver}") == "Separate E and I"
            if c["sepEI"]:
                a1, a2 = st.columns(2)
                with a1: ni(c, "E", f"E — modulus of elasticity ({U['E']})", U["fE"], "E")
                with a2: ni(c, "I", f"I — moment of inertia ({U['I']})", U["fI"], "I")
                st.caption(f"EI = E·I = {c['E'] * c['I'] / U['fEI']:.6g} {U['EI']}")
            else:
                ni(c, "EI", f"EI ({U['EI']})", U["fEI"], "EI")
        c["var"] = st.checkbox("Stepped / varying EI zones", c["var"], key=f"var{ss.ver}")
        if c["var"]:
            st.caption("Each zone has stiffness k × EI (e.g. 2, 1.5, 0.5). Zones must be contiguous from 0 to L.")
            for q in sorted(c["zones"], key=lambda q: q["a"]):
                z = st.columns([1, 1, 1, .5])
                with z[0]: ni(q, "a", f"x₁ ({U['L']})", U["fL"], f"za{q['id']}")
                with z[1]: ni(q, "b", f"x₂ ({U['L']})", U["fL"], f"zb{q['id']}")
                with z[2]: ni(q, "k", "k  (EI × k)", 1, f"zk{q['id']}")
                z[3].button("🗑", key=f"dz{q['id']}", on_click=rm, args=("zones", q["id"]))
            st.button("＋ Add EI zone", on_click=add_zone)
    with st.container(border=True):
        st.subheader("3 · Supports")
        st.caption("Pin r=2 · Roller r=1 · Fixed r=3 · Guided r=2 · Internal Hinge c=1 · Free Overhang r=0. Type a distance or drag the slider.")
        hi = c["L"] / U["fL"]
        for q in sorted(c["sup"], key=lambda q: q["x"]):
            a, b, s_, d = st.columns([2, 1.3, 3, .6]); k = f"st{q['id']}_{ss.ver}"
            if k not in ss: ss[k] = q["t"]
            q["t"] = a.selectbox("Type", list(SUP_R), key=k, label_visibility="collapsed",
                                 format_func=lambda t: f"{t} ({'c=1' if t == 'Internal Hinge' else 'r=' + str(SUP_R[t])})")
            pos_row(q, b, s_, hi)
            d.button("🗑", key=f"ds{q['id']}", on_click=rm, args=("sup", q["id"]))
        a, b = st.columns([2, 1])
        a.selectbox("New support type", list(SUP_R), key="add_s", label_visibility="collapsed")
        b.button("＋ Add support", on_click=add_sup)
    with st.container(border=True):
        st.subheader("4 · Loads")
        st.caption("Downward loads are positive. Point moment M₀ is positive clockwise.")
        LN = {"P": "Point load P", "U": "UDL w", "T": "Triangular / trapezoidal", "M": "Point moment M₀"}
        fl_, ff_, fw_, fm_ = U["fL"], U["fF"], U["fw"], U["fM"]
        for q in c["loads"]:
            t = q["t"]; cols = st.columns([2.2, 1, 1, 1, 1, .6]); cols[0].markdown(f"**{LN[t]}**")
            fs = {"P": [("x", "x", fl_, U["L"]), ("v", "P", ff_, U["F"])], "U": [("a", "x₁", fl_, U["L"]), ("b", "x₂", fl_, U["L"]), ("w1", "w", fw_, U["w"])],
                  "T": [("a", "x₁", fl_, U["L"]), ("b", "x₂", fl_, U["L"]), ("w1", "w₁", fw_, U["w"]), ("w2", "w₂", fw_, U["w"])],
                  "M": [("x", "x", fl_, U["L"]), ("v", "M₀", fm_, U["M"])]}[t]
            for col, (fld, nm, f, un) in zip(cols[1:], fs):
                with col: ni(q, fld, f"{nm} ({un})", f, f"{fld}{q['id']}")
            cols[5].button("🗑", key=f"dl{q['id']}", on_click=rm, args=("loads", q["id"]))
        a, b = st.columns([2, 1])
        a.selectbox("New load type", [f"{k} · {v}" for k, v in LN.items()], key="add_l", label_visibility="collapsed")
        b.button("＋ Add load", on_click=add_load)
    try:
        spec = build_spec(); err = None
        ph.plotly_chart(beam_fig(spec), use_container_width=True)
    except Exception as e:
        err = str(e); ph.warning(f"Fix the input to see the drawing: {e}")
    st.button("Check Determinacy →", type="primary", on_click=goto, args=(3,), disabled=err is not None)

elif ss.step == 3:
    badge(3)
    st.button("← Back to Edit Beam", on_click=goto, args=(2,))
    st.title("🔍 Static Determinacy & Stability Check")
    try: P = build_spec()
    except Exception as e: st.error(f"Input problem: {e}"); st.stop()
    with st.container(border=True):
        st.plotly_chart(beam_fig(P), use_container_width=True)
    st.subheader("Reaction unknowns")
    for i, (t, xs) in enumerate(P["sup"], 1):
        st.latex(rf"\text{{{t} at }}x={xs / U['fL']:.4g}\,\text{{{U['L']}}}\ \Rightarrow\ r_{{{i}}}={SUP_R[t]}")
    rs = [SUP_R[t] for t, _ in P["sup"]]; r = sum(rs); cc = sum(t == "Internal Hinge" for t, _ in P["sup"])
    st.latex(rf"r=\sum r_i={'+'.join(map(str, rs)) or 0}={r}")
    st.latex(rf"c=\text{{number of internal hinges}}={cc},\qquad \text{{equilibrium equations}}=3+c=3+{cc}={3 + cc}")
    st.latex(rf"r={r}\ \ {'=' if r == 3 + cc else ('>' if r > 3 + cc else '<')}\ \ 3+c={3 + cc}")
    st.subheader("Geometric stability checks")
    xs_ = [round(xs, 6) for t, xs in P["sup"] if t in ("Pin", "Roller", "Fixed", "Guided")]
    dup = len(xs_) != len(set(xs_)); nh = sum(t in ("Pin", "Fixed", "Guided") for t, _ in P["sup"])
    solv = True
    if r == 3 + cc and not dup and nh >= 1:
        try: solve_real(P)
        except Unstable: solv = False
    else: solv = r == 3 + cc and not dup and nh >= 1
    chk = [(not dup, "No two supports at the same x"), (nh >= 1, "At least one horizontal restraint (Pin / Fixed / Guided)"),
           (r >= 3 + cc, "Enough restraint (r ≥ 3 + c)"), (solv and r == 3 + cc, "Equilibrium equations give a unique set of reactions (no mechanism)")]
    for ok_, txt in chk: st.markdown(("✅ " if ok_ else "❌ ") + txt)
    if r == 3 + cc and not dup and nh >= 1 and solv:
        st.success("Statically Determinate & Stable ($r = 3 + c$)")
        st.button("Next → Proceed to Conjugate Beam Calculation", type="primary", on_click=goto, args=(4,))
    else:
        st.error(BAN)
        st.caption("Indeterminate (r > 3 + c)." if r > 3 + cc else "Unstable (r < 3 + c, duplicate supports, or a mechanism).")
        st.button("← Modify Beam Supports", type="primary", on_click=goto, args=(2,))

else:
    badge(4); c = ss.cfg
    b1, b2, _ = st.columns([1.3, 1, 5])
    b1.button("← Back to Determinacy Check", on_click=goto, args=(3,)); b2.button("Start New Beam", on_click=lambda: (set_preset("Simply Supported UDL"), goto(1)))
    st.title("📐 Conjugate Beam Calculation")
    try:
        P = build_spec(); real = solve_real(P); conj = solve_conj(P, real)
    except Exception as e:
        st.error(BAN if isinstance(e, Unstable) else f"Input problem: {e}"); st.stop()
    sym = c["sym"]; EIsi = ei_si(); EIv = 1.0 if sym else EIsi
    st.subheader("Interactive diagrams & position probe")
    xu = st.slider(f"Probe position x ({U['L']})", 0.0, P["L"] / U["fL"], P["L"] / U["fL"] / 2, P["L"] / U["fL"] / 200)
    xs = xu * U["fL"]; th, de = val(conj["pieces"], "th", xs, EIv), val(conj["pieces"], "de", xs, EIv)
    m1, m2, m3 = st.columns(3)
    if sym:
        m1.metric("θ  (rad)", f"{th:.5g} / EI"); m2.metric("Δ  (m)", f"{de:.5g} / EI")
        m3.caption("Symbolic mode: coefficients are in kN, m units, e.g. −125.0 / EI.")
    else:
        m1.metric("θ", f"{th:.5g} rad", f"{np.degrees(th):.5g}°", delta_color="off")
        m2.metric("Δ", f"{de * U['d1f']:.5g} {U['d1']}", f"{de * U['d2f']:.5g} {U['d2']}", delta_color="off")
        X, Y = curve(conj["pieces"], "de", EIv); i = int(np.argmax(np.abs(Y)))
        m3.metric("Max |Δ|", f"{abs(Y[i]) * U['d1f']:.5g} {U['d1']}", f"at x ≈ {X[i] / U['fL']:.4g} {U['L']}", delta_color="off")
    st.plotly_chart(aligned2(P, real, conj, EIv, sym, xs), use_container_width=True)

    st.header("Step-by-Step Solution")
    st.subheader("Step 0 — Unit conversion (inputs → kN, m)")
    st.latex(rf"L={c['L'] / U['fL']:g}\,\text{{{U['L']}}}={c['L']:g}\,\text{{m}}")
    if sym: st.latex(r"EI\ \text{is kept symbolic; the zone multipliers k scale it.}")
    elif c["sepEI"]:
        st.latex(rf"E={c['E'] / U['fE']:g}\,\text{{{U['E']}}}={c['E']:.6g}\,\text{{kN/m}}^2")
        st.latex(rf"I={c['I'] / U['fI']:g}\,\text{{{U['I']}}}={c['I']:.6g}\,\text{{m}}^4")
        st.latex(rf"EI=E\cdot I={c['E']:.6g}\times{c['I']:.6g}={c['E'] * c['I']:.6g}\,\text{{kN}}\cdot\text{{m}}^2")
    else: st.latex(rf"EI={c['EI'] / U['fEI']:g}\,\text{{{U['EI']}}}={c['EI']:.6g}\,\text{{kN}}\cdot\text{{m}}^2")
    solution(P, real, conj)
    if not sym:
        st.markdown("**Numerical results (EI substituted):**")
        for bp in P["bp"]:
            st.latex(rf"x={bp / U['fL']:.4g}\,\text{{{U['L']}}}:\ \theta={val(conj['pieces'], 'th', bp, EIv):.5g}\,\text{{rad}},\ \ \Delta={val(conj['pieces'], 'de', bp, EIv) * U['d1f']:.5g}\,\text{{{U['d1']}}}")

    txt, html = report(P, real, conj, "EI symbolic" if sym else f"EI = {EIsi:.6g} kN·m²")
    d1, d2, _ = st.columns([1.4, 1.4, 4])
    d1.download_button("⬇ Download Solution Summary (.txt)", txt, "conjugate_beam_solution.txt")
    d2.download_button("⬇ Download Solution Summary (.html)", html, "conjugate_beam_solution.html", mime="text/html")

    st.divider()
    with st.container(border=True):
        st.subheader("Would you like us to show the Shear and Moment Diagram of this beam?")
        y, n, _ = st.columns([1.5, 1, 5])
        y.button("Yes, Show V & M Diagrams", type="primary", on_click=lambda: ss.update(show_sm=True))
        n.button("No, Thanks", on_click=lambda: ss.update(show_sm=False))
    if ss.show_sm is False: st.info("No problem — use “Start New Beam” or go back to edit this one.")
    if ss.show_sm:
        st.plotly_chart(sm_fig2(P, real), use_container_width=True)
        st.markdown("**Shear force equations** (V = dM/dx, kN)"); pieces_latex(real["pieces"], "V", "V")
        st.markdown("**Bending moment equations** (kN·m)"); pieces_latex(real["pieces"], "M", "M")
