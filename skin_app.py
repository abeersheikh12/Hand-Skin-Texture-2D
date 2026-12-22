"""Hand Skin Texture Analyzer (2D photos). Run: streamlit run skin_app.py"""
import datetime
import glob
import io

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import gaussian_filter

# Sandpaper SRI (um) measured with the 3D method
PAPER = {"P80": 81.7, "P120": 70.7, "P220": 38.3, "P400": 40.6, "Flat": 8.6}
ZONES = {"Z1": "Knuckles (hand side)", "Z2": "Finger base", "Z3": "Middle of hand",
         "Z4": "Wrist side", "Z5": "Thumb side"}
DEFAULTS = {"Z1": (0.45, 0.55), "Z2": (0.42, 0.42), "Z3": (0.55, 0.47),
            "Z4": (0.60, 0.53), "Z5": (0.67, 0.43)}
ADVICE = {
    "Smooth": "Use a light daily lotion and SPF 30+ sunscreen.",
    "Mild": "Use a lotion with glycerin or hyaluronic acid twice a day.",
    "Moderate": "Use a rich cream with ceramides or shea butter after washing.",
    "Severe": "Use a thick emollient at night. See a dermatologist if skin cracks or itches.",
    "Rougher": "Use a rich cream with ceramides or shea butter, especially at night.",
    "Similar": "Use a hydrating lotion with glycerin or hyaluronic acid.",
    "Smoother": "Keep up a light daily lotion and SPF 30+ outdoors.",
}
COLOURS = {"Smooth": "#2e7d32", "Smoother": "#2e7d32", "Mild": "#f9a825", "Similar": "#f9a825",
           "Moderate": "#ef6c00", "Rougher": "#ef6c00", "Severe": "#c62828"}
NOTE = ("Estimate from 2D photos, not a 3D measurement or medical diagnosis. "
        "Light, distance, focus, hair and shadows change the result.")


def load(file):
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    img.thumbnail((1200, 1200))
    return img


def texture(gray, x, y, r):
    patch = gray[max(y - r, 0):y + r, max(x - r, 0):x + r]
    detail = gaussian_filter(patch, 1) - gaussian_filter(patch, 6)
    return float(detail.std() / (patch.mean() + 1e-6) * 100)


def paper_texture(img):
    gray = np.asarray(img.convert("L"), dtype=float)
    h, w = gray.shape
    r = int(min(w, h) * 0.05)
    return float(np.median([texture(gray, int(w * a), int(h * b), r)
                            for a in (0.35, 0.5, 0.65) for b in (0.35, 0.5, 0.65)]))


def calibrate(photos):
    """Straight line: texture -> SRI. Error is found by leaving one sample out at a time."""
    x = np.array([paper_texture(load(f)) for f in photos.values()])
    y = np.array([PAPER[n] for n in photos])
    line = np.polyfit(x, y, 1)
    errors = [abs(np.polyval(np.polyfit(np.delete(x, i), np.delete(y, i), 1), x[i]) - y[i])
              for i in range(len(x))]
    return line, float(np.mean(errors))


def grade(sri):
    # Same SHI formula as the 3D project; TV is approximated as 0.39 x SRI^2
    shi = float(np.clip(100 * (1 - (0.6 * sri / 80 + 0.4 * 0.39 * sri ** 2 / 6400)), 0, 100))
    name = "Smooth" if shi >= 80 else "Mild" if shi >= 60 else "Moderate" if shi >= 40 else "Severe"
    return shi, name


def analyse(img, state, line):
    st.markdown(f"**{state}: place each circle on bare skin**")
    r = int(min(img.size) * st.slider("Circle size", 0.02, 0.10, 0.05, 0.01, key=f"{state}r"))
    pos = {}
    with st.expander(f"Adjust zones ({state})", expanded=True):
        for z in ZONES:
            a, b = st.columns(2)
            pos[z] = (int(a.slider(f"{z} horizontal", 0.0, 1.0, DEFAULTS[z][0], 0.01, key=f"{state}{z}x") * img.width),
                      int(b.slider(f"{z} vertical", 0.0, 1.0, DEFAULTS[z][1], 0.01, key=f"{state}{z}y") * img.height))
    gray = np.asarray(img.convert("L"), dtype=float)
    if not 60 < gray.mean() < 200:
        st.warning("Photo is very dark or bright. Retake it in soft, even light.")
    values = {z: texture(gray, x, y, r) for z, (x, y) in pos.items()}
    middle = float(np.median(list(values.values()))) or 1.0
    out = img.copy()
    draw = ImageDraw.Draw(out)
    rows = []
    for z, (x, y) in pos.items():
        if line is None:
            score = values[z] / middle
            result = "Rougher" if score > 1.15 else "Smoother" if score < 0.85 else "Similar"
            data = {"Score": score}
        else:
            sri = float(np.clip(np.polyval(line, values[z]), PAPER["Flat"], PAPER["P80"]))
            shi, result = grade(sri)
            data = {"Est. SRI (um)": sri, "Est. SHI": shi}
        draw.ellipse([x - r, y - r, x + r, y + r], outline=COLOURS[result], width=max(4, r // 8))
        draw.text((x, y), z, fill="white", anchor="mm", font_size=max(14, r // 2),
                  stroke_width=2, stroke_fill="black")
        rows.append({"Zone": z, "Area": ZONES[z], **data, "Result": result})
    st.image(out, width=500)
    df = pd.DataFrame(rows)
    st.dataframe(df.round(2), hide_index=True, width="stretch")
    for row in rows:
        st.markdown(f"- **{row['Zone']} ({row['Result']}):** {ADVICE[row['Result']]}")
    return out, df


def make_pdf(results, extra):
    from fpdf import FPDF

    pdf = FPDF()
    for state, (img, df) in results.items():
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 15)
        pdf.cell(0, 8, f"Hand Skin Texture Report: {state}", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(0, 5, f"Date: {datetime.date.today():%d %B %Y}", new_x="LMARGIN", new_y="NEXT")
        w = min(100, 130 * img.width / img.height)
        h = w * img.height / img.width
        y = pdf.get_y() + 3
        pdf.image(img, x=10, y=y, w=w, h=h)
        pdf.set_y(y + h + 5)
        for _, row in df.iterrows():
            nums = ", ".join(f"{k} {row[k]:.2f}" for k in df.columns[2:-1])
            pdf.set_font("Helvetica", "B", 9)
            pdf.cell(0, 5, f"{row['Zone']} {row['Area']}: {row['Result']} ({nums})", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 9)
            pdf.multi_cell(0, 5, ADVICE[row["Result"]], new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "I", 8)
        pdf.multi_cell(0, 4, f"{NOTE} {extra}", new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def main():
    st.set_page_config(page_title="Hand Skin Texture Analyzer", page_icon="🖐️", layout="wide")
    st.title("Hand Skin Texture Analyzer")
    st.info(NOTE)

    st.sidebar.header("Sandpaper calibration")
    st.sidebar.caption("Photograph each sample at the same distance and light as the hand.")
    photos = {}
    for name in PAPER:
        saved = glob.glob(f"calib/{name}.*")
        f = st.sidebar.file_uploader(f"{name} photo", type=["jpg", "jpeg", "png"]) or (saved[0] if saved else None)
        if f:
            photos[name] = f
    line, extra = None, "Zones are compared with each other only."
    if len(photos) == len(PAPER):
        fit, err = calibrate(photos)
        if fit[0] > 0:
            line = fit
            extra = f"Sandpaper calibration mean error: {err:.1f} um (on sandpaper, not skin)."
            st.sidebar.success(extra)
        else:
            st.sidebar.error("Calibration failed: texture does not rise with roughness. Retake the photos.")
    st.caption(extra)

    mode = st.radio("Photo source", ["Upload", "Camera"], horizontal=True)
    results = {}
    for col, state in zip(st.columns(2), ("Before", "After")):
        with col:
            label = f"{state} photo" + (" (optional)" if state == "After" else "")
            file = (st.file_uploader(label, type=["jpg", "jpeg", "png"]) if mode == "Upload"
                    else st.camera_input(label))
            if file:
                results[state] = analyse(load(file), state, line)
    if not results:
        st.stop()
    if len(results) == 2 and line is not None:
        b, a = (results[s][1]["Est. SRI (um)"].mean() for s in ("Before", "After"))
        st.metric("Estimated smoothness change (SC%)", f"{(b - a) / b * 100:+.1f}%")
    st.download_button("Download PDF report", make_pdf(results, extra),
                       "Hand_Texture_Report.pdf", "application/pdf")


if __name__ == "__main__":
    main()
