"""WeaveSight inspector UI. From the repo root: streamlit run app/weavesight_ui.py"""
import csv, html, io, json, sys, time
from datetime import datetime
from pathlib import Path
import matplotlib
import numpy as np, pandas as pd, streamlit as st
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
LOG = HERE / "feedback_log.csv"
COLS = ["time", "image", "tile", "fabric", "model", "sensitivity", "score", "limit", "verdict", "decision", "note"]
MODELS = {"Dinomaly": "dinomaly", "PatchCore": "patchcore", "Autoencoder (baseline)": "cae"}
C = {"FAIL": ("#b42318", "#fef3f2"), "REVIEW": ("#b54708", "#fffaeb"), "PASS": ("#067647", "#ecfdf3")}
TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
NOTE = "Limits come from a small set of normal images, so the system can raise false alarms or miss defects. A person makes the final call."
RULES = {"Standard": "99th percentile of normal validation images",
         "Lenient": "highest score on normal validation images",
         "Strict": "95th percentile of normal validation images (UI option, not tested on held-out images)"}
OPTIONS = {"FAIL": ["Confirmed defect", "Marked false alarm"],
           "REVIEW": ["Confirmed defect", "Passed", "Re-capture requested"],
           "PASS": ["Confirmed pass", "Reported missed defect"]}

st.set_page_config(page_title="WeaveSight", layout="wide")
st.markdown("""<style>
.stApp{background:#f2f2f0;color:#1c1f1d;font-family:system-ui,-apple-system,"Segoe UI",sans-serif}
.block-container{padding-top:4.5rem;max-width:1250px}.stButton>button{border-radius:8px;border:1px solid #cfd2cd;font-weight:600;padding:.45rem 1rem}div[data-testid=stFileUploader] section{background:#fff;border:1px dashed #b9beb8;border-radius:12px}
.brand{font-size:1.35rem;font-weight:700;color:#0b5a4c}
.card{border:1px solid #dcdcd6;border-radius:12px;padding:16px 18px;background:#fff;margin-bottom:12px;line-height:1.45}
.vt{font-size:1.9rem;font-weight:800;line-height:1.1}
.seg{display:flex;gap:4px;margin:8px 0}.seg span{flex:1;text-align:center;padding:5px;border-radius:6px;background:#e9e9e4;font-size:.85rem}
.seg span.on{background:#0b5a4c;color:#fff;font-weight:600}
.muted{color:#5d625f;font-size:.85rem}
.bar{display:flex;gap:3px;margin:6px 0}.bar div{flex:1;height:14px;border-radius:3px}
.pill{border-radius:999px;padding:2px 10px;font-weight:700;font-size:.8rem}
</style>""", unsafe_allow_html=True)



st.markdown("""<style>
[data-testid=stHeader]{background:transparent}
.block-container{padding-top:1rem;max-width:1250px}
.h1{font-size:1.7rem;font-weight:700;line-height:1.2}
[data-testid=stBaseButton-primary]{background:#0b5a4c;border-color:#0b5a4c;color:#fff}
.st-key-dec1 button{color:#b42318;border-color:#b42318;background:#fff}
[data-testid=stFileUploaderDropzone] button{background:#0b5a4c;color:#fff;border-color:#0b5a4c}
[data-testid=stFileUploaderDropzone]{background:#fff;border:1px dashed #b9beb8;border-radius:12px}
</style>""", unsafe_allow_html=True)


def fab_label(c):
    if c.startswith("aitex"):
        return f"Fabric {c[-2:]} (AITEX sample)"
    return f"{c.capitalize()} (MVTec sample)"


def gauge_html(score, lim, lo):
    lo = lim if lo is None or lo >= lim else lo
    top = max(2 * lim, score * 1.1)
    p = lambda x: 100 * x / top
    return ('<div style="height:14px;margin:10px 0 4px;border-radius:7px;overflow:hidden;display:flex">'
            f'<div style="width:{p(lo)}%;background:#12b76a"></div><div style="width:{p(lim) - p(lo)}%;background:#f79009"></div>'
            '<div style="flex:1;background:#d92d20"></div></div>'
            f'<div style="position:relative;height:0"><div style="position:absolute;top:-20px;left:calc({p(score)}% - 9px);width:12px;height:12px;border:3px solid #1c1f1d;background:#fff;border-radius:50%"></div></div>'
            '<div class="muted" style="display:flex;justify-content:space-between"><span>Pass</span><span>Review</span><span>Fail</span></div>')


def grid_html(regs, shape):
    H, W = shape
    cells = set()
    for r in regs:
        x0, y0, x1, y1 = r["box"]
        cells.add((min(2, int(3 * (y0 + y1) / 2 / H)), min(2, int(3 * (x0 + x1) / 2 / W))))
    out = '<div style="display:grid;grid-template-columns:repeat(3,14px);gap:3px">'
    for a in range(3):
        for b in range(3):
            out += f'<div style="width:14px;height:14px;border-radius:3px;background:{"#b42318" if (a, b) in cells else "#e4e4de"}"></div>'
    return out + "</div>"


def table_html(df):
    th = "".join(f"<th style='text-align:left;padding:6px 8px;color:#5d625f;font-size:.75rem;text-transform:uppercase'>{html.escape(str(c))}</th>" for c in df.columns)
    rows = ""
    for _, row in df.iterrows():
        tds = ""
        for c in df.columns:
            v = str(row[c])
            if c == "verdict" and v in C:
                v = f"<span class='pill' style='color:{C[v][0]};background:{C[v][1]}'>{v}</span>"
            else:
                v = html.escape(v)
            tds += f"<td style='padding:8px;border-top:1px solid #ecece8'>{v}</td>"
        rows += f"<tr>{tds}</tr>"
    return f"<div class='card' style='overflow-x:auto'><table style='width:100%;border-collapse:collapse'><tr>{th}</tr>{rows}</table></div>"


@st.cache_data
def load_thr():
    t = json.load(open(HERE / "thresholds.json"))
    p = HERE / "thresholds_cae.json"
    if p.exists():
        t.update(json.load(open(p)))
    return t


def fabrics(m):
    return sorted(k.split("/", 1)[1] for k in load_thr() if k.startswith(m + "/"))


@st.cache_data
def rule_info(m, cat):
    p = ROOT / "results" / f"{'manahil' if m == 'cae' else 'ayesha'}_rawthreshold_{m}_{cat}.json"
    return json.load(open(p)) if p.exists() else None


def limits(m, cat, mode):
    """Returns (image limit, review-band start, held-out test stats for this rule)."""
    lim, lo, test = load_thr()[f"{m}/{cat}"]["image_threshold"], None, None
    r = rule_info(m, cat)
    if r:
        v = np.array(r["val_scores"])
        lo = float(np.percentile(v, 90))  # review band starts where the top 10% of normal validation scores begin
        if mode == "Lenient":
            lim, test = r["rules"]["val_max_sensitivity"]["threshold"], r["rules"]["val_max_sensitivity"]
        elif mode == "Strict":
            lim = float(np.percentile(v, 95))
        else:
            test = r["rules"]["P99_main"]
    return lim, lo, test


def verdict(score, lim, lo):
    if score > lim:
        return "FAIL"
    return "REVIEW" if lo is not None and lo < lim and score >= lo else "PASS"


def pct_text(score, lim):
    d = (score / lim - 1) * 100
    return f"{d:+.0f}% over" if d >= 0 else f"{-d:.0f}% under"


@st.cache_data(show_spinner="Inspecting...")
def run(data: bytes, m, cat):
    img = Image.open(io.BytesIO(data)).convert("RGB")
    t0 = time.perf_counter()
    if m == "cae":
        from predict_cae import predict_cae
        out = predict_cae(img, cat)
    else:
        from predict import predict
        out = predict(img, m, cat)
    ms = (time.perf_counter() - t0) * 1000
    return {"heatmap": np.asarray(out["heatmap"]), "mask": np.asarray(out["mask"]),
            "score": float(out["score"]), "pixel_threshold": float(out["pixel_threshold"]), "ms": ms}


def overlay(img, heat, pthr):
    base = np.asarray(img.convert("RGB"), dtype=float)
    a = np.clip(heat / pthr - 0.5, 0, 1)[..., None]  # invisible below half the pixel limit, fully hot at 1.5x
    col = matplotlib.colormaps["jet"](np.clip(heat / (1.5 * pthr), 0, 1))[..., :3] * 255
    return Image.fromarray((base * (1 - 0.65 * a) + col * 0.65 * a).astype(np.uint8))


def regions(mask, n=5):
    lab, k = ndimage.label(mask)
    H, W = mask.shape
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        area = int((lab[sl] == i).sum())
        if area >= 0.0005 * H * W:
            cy, cx = (sl[0].start + sl[0].stop) / 2, (sl[1].start + sl[1].stop) / 2
            r, c = int(3 * cy / H), int(3 * cx / W)
            where = "centre of the sample" if (r, c) == (1, 1) else f"{['top', 'middle', 'lower'][r]} {['left', 'centre', 'right'][c]}"
            out.append({"box": (sl[1].start, sl[0].start, sl[1].stop, sl[0].stop), "pct": 100 * area / (H * W), "where": where, "area": area})
    return sorted(out, key=lambda r: -r["area"])[:n]


def outlined(img, regs, color):
    im = img.copy()
    d = ImageDraw.Draw(im)
    w, font = max(3, im.width // 250), ImageFont.load_default(size=max(14, im.width // 40))
    for i, r in enumerate(regs, 1):
        x0, y0, x1, y1 = r["box"]
        d.rectangle((x0 - 8, y0 - 8, x1 + 8, y1 + 8), outline=color, width=w)
        d.text((x0 - 8, max(0, y0 - 8 - font.size - 4)), str(i), fill=color, font=font)
    return im


def log(row):
    new = not LOG.exists()
    with open(LOG, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if new:
            w.writeheader()
        w.writerow(row)


def footer():
    st.markdown(f'<div class="muted" style="margin-top:18px">{NOTE}</div>', unsafe_allow_html=True)


def page_inspect(m, cat, mode, mname):
    f = st.file_uploader("Upload a fabric image", type=TYPES, key="insp")
    if not f:
        st.info("Upload a photo of the cloth. The system checks it against what normal fabric looks like and marks anything unusual.")
        return
    data = f.getvalue()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    res = run(data, m, cat)
    lim, lo, test = limits(m, cat, mode)
    v = verdict(res["score"], lim, lo)
    regs = regions(res["mask"]) if v != "PASS" else []
    fg, bg = C[v]
    left, right = st.columns([1.7, 1])
    with left:
        view = st.radio("View", ["Defect outline", "Original photo", "Heatmap (technical)"], horizontal=True, label_visibility="collapsed")
        st.image(img if view == "Original photo" else overlay(img, res["heatmap"], res["pixel_threshold"]) if view.startswith("Heat")
                 else outlined(img, regs, fg))
        st.caption(f"{f.name} · {img.width} × {img.height} px · inspected in {res['ms']:.0f} ms (the first run includes model loading)")
    with right:
        n = len(regs)
        if v == "FAIL":
            msg = (f"Possible defect in {n} place{'s' if n > 1 else ''}. Please check the numbered areas on the cloth."
                   if n else "The score is over the limit, but no single area stands out. Please check the whole sample.")
        elif v == "REVIEW":
            msg = "Not sure. Please check by eye." + (f" Something small in the {regs[0]['where']} may be a defect." if n else "")
        else:
            msg = "No defect found above the limit for this fabric."
        lines = "".join(f"<div><b>{i}</b> {r['where'].capitalize()}, about {r['pct']:.1f}% of the area</div>" for i, r in enumerate(regs, 1)) if v == "FAIL" else ""
        s = 0 if res["score"] / lim - 1 < 0.15 else 1 if res["score"] / lim - 1 < 0.5 else 2
        seg = "".join(f'<span class="{"on" if j == s else ""}">{t}</span>' for j, t in enumerate(["Borderline", "Likely", "Strong"]))
        st.markdown(f'<div class="card" style="background:{bg};border-color:{fg}"><div class="vt" style="color:{fg}">{v}</div>'
                    f'<div>{msg}</div><div style="display:flex;gap:12px;align-items:flex-start;margin-top:8px">{grid_html(regs, res["mask"].shape) if v == "FAIL" else ""}<div>{lines}</div></div>'
                    f'<div class="muted" style="margin-top:8px">How strong is the signal (not a probability)</div><div class="seg">{seg}</div>'
                    f'<div class="muted">Score {res["score"]:.4f} · limit {lim:.4f} · {pct_text(res["score"], lim)}</div></div>', unsafe_allow_html=True)
        st.markdown("**Your decision** (saved to the feedback log)")
        note = st.text_input("Add a note (optional)", key="note")
        cols = st.columns(len(OPTIONS[v]))
        for j, opt in enumerate(OPTIONS[v]):
            if cols[j].button(opt, key=f"dec{j}", type="primary" if j == 0 else "secondary"):
                log({"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "image": f.name, "tile": "", "fabric": cat, "model": mname,
                     "sensitivity": mode, "score": round(res["score"], 5), "limit": round(lim, 5), "verdict": v, "decision": opt, "note": note})
                st.toast(f"Saved: {opt}")
        stats = (f"On held-out test images this setting flagged {test['fpr_test_good']:.0%} of normal images and caught "
                 f"{test['recall_test_defect']:.0%} of defects (single run, small test set)." if test else "No held-out test numbers exist for this setting.")
        warn = " This model misses many defects on this fabric, so treat PASS with care." if test and test["recall_test_defect"] < 0.5 else ""
        st.markdown(f'<div class="card"><b>How this verdict was made</b><br>Model: {mname}<br>Limit: {RULES[mode]}<br>'
                    f'Trained on defect-free images only<br><span class="muted">{stats}{warn}</span></div>', unsafe_allow_html=True)
    footer()


def page_roll(m, cat, mode, mname):
    files = st.file_uploader("Upload a strip or several images", type=TYPES, accept_multiple_files=True, key="roll")
    if not files:
        st.info("Upload a long strip (it is cut into square tiles) or a folder of images. Results are listed worst first.")
        return
    lim, lo, _ = limits(m, cat, mode)
    rows, strips, bar = [], {}, st.progress(0.0)
    for fi, f in enumerate(files):
        img = Image.open(f).convert("RGB")
        W, H = img.size
        n = max(1, round(W / H)) if W >= 2 * H else 1
        heats, vs = [], []
        for i in range(n):
            t = img.crop((i * W // n, 0, (i + 1) * W // n, H))
            b = io.BytesIO()
            t.save(b, "PNG")
            r = run(b.getvalue(), m, cat)
            v = verdict(r["score"], lim, lo)
            vs.append(v)
            heats.append(overlay(t, r["heatmap"], r["pixel_threshold"]))
            rows.append({"image": f.name, "tile": i + 1 if n > 1 else "whole image", "verdict": v, "score": round(r["score"], 4),
                         "vs limit %": round((r["score"] / lim - 1) * 100)})
        strips[f.name] = (heats, vs)
        bar.progress((fi + 1) / len(files))
    bar.empty()
    df = pd.DataFrame(rows)
    for col, label in zip(st.columns(4), ["Checked", "PASS", "REVIEW", "FAIL"]):
        col.metric(label, len(df) if label == "Checked" else int((df.verdict == label).sum()))
    name = st.selectbox("Show strip", list(strips)) if len(strips) > 1 else next(iter(strips))
    heats, vs = strips[name]
    st.image(Image.fromarray(np.hstack([np.asarray(h) for h in heats])))
    st.markdown('<div class="bar">' + "".join(f'<div style="background:{C[v][0]}" title="tile {i + 1}: {v}"></div>' for i, v in enumerate(vs)) + "</div>"
                '<div class="muted">Start of roll to end of roll. Red is FAIL, orange is REVIEW.</div>', unsafe_allow_html=True)
    show = df.sort_values("vs limit %", ascending=False)
    if st.checkbox("Show only tiles that need attention", value=True):
        show = show[show.verdict != "PASS"]
    st.markdown(table_html(show.head(300)), unsafe_allow_html=True)
    st.download_button("Export CSV", df.to_csv(index=False), "roll_results.csv", "text/csv")
    st.markdown('<div class="muted">Tiles from one strip are correlated, so a clean strip does not prove the whole roll is clean.</div>', unsafe_allow_html=True)
    footer()


def page_compare(cat, mode):
    f = st.file_uploader("Upload a fabric image", type=TYPES, key="cmp")
    if not f:
        st.info("The same image goes through all three models, each checked against its own limit.")
        return
    data = f.getvalue()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    out = {}
    for name, m in MODELS.items():
        if cat not in fabrics(m):
            out[name] = None
            continue
        try:
            r = run(data, m, cat)
            lim, lo, _ = limits(m, cat, mode)
            out[name] = (r, lim, verdict(r["score"], lim, lo))
        except Exception as e:
            out[name] = str(e)
    vs = [o[2] for o in out.values() if isinstance(o, tuple)]
    if "FAIL" in vs and "PASS" in vs:
        st.warning(f"The models disagree on this image. {vs.count('FAIL')} flag a defect and {vs.count('PASS')} pass it. Please check it by eye.")
    for col, (name, o) in zip(st.columns(3), out.items()):
        with col:
            if not isinstance(o, tuple):
                st.markdown(f"**{name}**")
                st.error("No limit is saved for this fabric." if o is None else f"Could not run: {o}")
                continue
            r, lim, v = o
            fg, bg = C[v]
            st.markdown(f'**{name}** <span class="pill" style="color:{fg};background:{bg}">{v}</span>', unsafe_allow_html=True)
            st.image(outlined(overlay(img, r["heatmap"], r["pixel_threshold"]), regions(r["mask"]) if v != "PASS" else [], fg))
            st.markdown(gauge_html(r["score"], lim, limits(MODELS[name], cat, mode)[1]) + f'<div class="muted">Score / limit: {r["score"]:.4f} / {lim:.4f}<br>Time: {r["ms"]:.0f} ms</div>', unsafe_allow_html=True)
    st.caption("Scores are on different scales for each model, so compare each score only with its own limit.")
    footer()


def page_reports():
    if not LOG.exists():
        st.info("No decisions yet. Confirm a defect or mark a false alarm on the Inspect page and it appears here.")
        return
    df = pd.read_csv(LOG)
    for col, (label, n) in zip(st.columns(4), [("Decisions logged", len(df)),
            ("Confirmed defect", int((df.decision == "Confirmed defect").sum())),
            ("Marked false alarm", int((df.decision == "Marked false alarm").sum())),
            ("Other", int((~df.decision.isin(["Confirmed defect", "Marked false alarm"])).sum()))]):
        col.metric(label, n)
    st.dataframe(df.iloc[::-1], hide_index=True)
    last = df.iloc[-1]
    items = [("Image", last["image"]), ("Fabric", last["fabric"]), ("Model", last["model"]), ("Score / limit", f'{last["score"]} / {last["limit"]}'),
             ("Sensitivity", last["sensitivity"]), ("Verdict", last["verdict"]), ("Inspector", last["decision"]), ("Time", last["time"])]
    body = "".join(f"<div style='display:flex;justify-content:space-between;border-top:1px solid #ecece8;padding:6px 0'><span class='muted'>{k}</span><span>{html.escape(str(v))}</span></div>" for k, v in items)
    st.markdown(f"<div class='card'><b>Report preview</b> (latest decision)<br>{body}</div>", unsafe_allow_html=True)
    st.download_button("Export CSV", df.to_csv(index=False), "feedback_log.csv", "text/csv")
    st.markdown(f'<div class="muted">Saved to {LOG}. Decisions are never used to retrain a model automatically. '
                'Reports describe what the system showed and what a person decided. They are not a certificate of quality.</div>', unsafe_allow_html=True)


PAGES = ["Inspect", "Roll mode", "Compare models", "Reports"]
TITLES = {"Inspect": ("Inspect a fabric sample", "Learned from defect-free fabric only. Every FAIL should be confirmed by an inspector."),
          "Roll mode": ("Roll mode", "Check a long strip or a whole folder of images in one go."),
          "Compare models": ("Compare models", "The same image through all three models, each checked against its own limit."),
          "Reports": ("Reports and feedback log", "A record of every inspection and what the inspector decided.")}
st.markdown("""<style>
[data-testid=stSidebar]{background:#fff;border-right:1px solid #dcdcd6}
.sbrand{background:#0b5a4c;color:#fff;border-radius:12px;padding:16px 18px;margin-bottom:10px}
.sbrand .n{font-size:1.65rem;font-weight:800;line-height:1.1}
.sbrand .t{font-size:.8rem;opacity:.85;margin-top:4px}
.slabel{font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;color:#5d625f;margin:16px 0 4px}
</style>""", unsafe_allow_html=True)
with st.sidebar:
    st.markdown('<div class="sbrand"><div class="n">WeaveSight</div><div class="t">Fabric inspection assistant</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="slabel">Menu</div>', unsafe_allow_html=True)
    page = st.radio("Menu", PAGES, label_visibility="collapsed")
    st.markdown('<div class="slabel">Inspection settings</div>', unsafe_allow_html=True)
    mname = st.selectbox("Model", list(MODELS), disabled=(page in ("Compare models", "Reports")))
    m = MODELS[mname]
    cat = st.selectbox("Fabric profile", fabrics(m), format_func=fab_label,
                       help="Each profile is calibrated on normal samples of one fabric. Pick the one that matches the cloth you are checking.")
    mode = st.radio("Sensitivity", ["Standard", "Strict", "Lenient"], help="Standard is the tested setting. Strict flags more, Lenient flags fewer.")
    st.markdown('<div class="slabel">Status</div><span class="pill" style="background:#d9ece7;color:#0b5a4c">Pilot prototype</span>', unsafe_allow_html=True)
    st.caption("A person makes the final call on every verdict.")
st.markdown(f'<div class="h1">{TITLES[page][0]}</div><div class="muted" style="margin-bottom:14px">{TITLES[page][1]}</div>', unsafe_allow_html=True)
{"Inspect": lambda: page_inspect(m, cat, mode, mname), "Roll mode": lambda: page_roll(m, cat, mode, mname),
 "Compare models": lambda: page_compare(cat, mode), "Reports": page_reports}[page]()
