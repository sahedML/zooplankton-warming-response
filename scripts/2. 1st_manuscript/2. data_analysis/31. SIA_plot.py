#!/usr/bin/env python3

"""
Stable-isotope biplot with organism silhouettes in BOTH plot and legend.

Key points:
- POM = triangle marker
- Copepoda = copepod silhouette
- Diplostraca = Daphnia silhouette
- Treatment color is preserved
- Organism legend uses the actual black silhouette images
- Legend is built with small inset axes to avoid layout/bbox problems
- ONE mean temporal trajectory arrow for POM from mean W1 -> mean W4
- ONE mean temporal trajectory arrow for Diplostraca from mean W1 -> mean W4
- POM trajectory = dark grey
- Diplostraca trajectory = light grey
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import matplotlib as mpl
from PIL import Image
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.lines import Line2D

# ============================================================
# USER SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent


def resolve(*names):
    for name in names:
        if (BASE_DIR / name).is_file():
            return BASE_DIR / name
    raise FileNotFoundError(f"Place {names[0]} beside this script.")

DATA_FILE = resolve("22. sia_df_mean(2).csv", "22. sia_df_mean.csv")
COPEPOD_IMAGE = resolve("23. copepod_silhouette.webp", "23. copepod_silhouette.png")
DAPHNIA_IMAGE = resolve("24. daphnia_silhouette.webp", "24. daphnia_silhouette.png")
OUTPUT_FILE = BASE_DIR / "SIA_LO_1200dpi.png"
TREATMENT_COLORS = {
    "Ambient": "#0072B2",
    "Warm": "#E69F00",
    "Hot": "#D55E00",
}

TREATMENT_LABELS = {
    "Ambient": "Ambient",
    "Warm": "Warm",
    "Hot": "Hot",
}

# Mean trajectory settings
TRAJECTORY_SETTINGS = {
    "POM": {
        "color": "#4D4D4D",   # dark grey
        "lw": 2.2,
        "rad": -0.2,
    },
    "Diplostraca": {
        "color": "#B3B3B3",   # light grey
        "lw": 2.2,
        "rad": -0.28,
    },
}


fonts = {f.name for f in font_manager.fontManager.ttflist}
font = next((f for f in ("Arial", "Times New Roman", "Liberation Sans") if f in fonts), "DejaVu Sans")
print("Figure font:", font)
mpl.rcParams.update({"font.family":font,"font.size":9.5,"axes.labelsize":11,
                     "mathtext.fontset":"custom", "mathtext.rm":font,
                     "mathtext.it":font+":italic", "mathtext.cal":font,
                     "mathtext.bf":font+":bold","axes.linewidth":.75,
                     "axes.spines.top":False, "axes.spines.right":False})
def load_rgba(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find: {path}\n"
            "Put the file in the same folder as the script or update the path."
        )
    return np.asarray(Image.open(path).convert("RGBA"))


def hex_to_rgb(hex_color):
    h = hex_color.lstrip("#")
    return np.array(
        [int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)],
        dtype=np.uint8
    )


def recolor_black_silhouette(image_rgba, color_hex, white_threshold=248):
    arr = image_rgba.astype(np.float32)
    rgb = arr[:, :, :3]
    original_alpha = arr[:, :, 3] / 255.0

    gray = (
        0.299 * rgb[:, :, 0] +
        0.587 * rgb[:, :, 1] +
        0.114 * rgb[:, :, 2]
    )

    alpha = 1.0 - gray / 255.0
    alpha[gray >= white_threshold] = 0.0
    alpha *= original_alpha

    target = hex_to_rgb(color_hex)

    out = np.zeros_like(arr, dtype=np.uint8)
    out[:, :, 0] = target[0]
    out[:, :, 1] = target[1]
    out[:, :, 2] = target[2]
    out[:, :, 3] = np.clip(alpha * 255, 0, 255).astype(np.uint8)
    return out


def crop_transparent(rgba, pad=4):
    """Crop transparent margins so legend icons appear large enough."""
    alpha = rgba[:, :, 3]
    ys, xs = np.where(alpha > 5)

    if len(xs) == 0 or len(ys) == 0:
        return rgba

    x0 = max(xs.min() - pad, 0)
    x1 = min(xs.max() + pad + 1, rgba.shape[1])
    y0 = max(ys.min() - pad, 0)
    y1 = min(ys.max() + pad + 1, rgba.shape[0])

    return rgba[y0:y1, x0:x1]


def add_legend_image(fig, rgba, box):
    """
    Add a silhouette icon to the figure using a tiny inset axes.
    box = [left, bottom, width, height] in figure coordinates.
    """
    icon_ax = fig.add_axes(box)
    icon_ax.imshow(rgba)
    icon_ax.set_axis_off()
    icon_ax.set_aspect("equal")
    return icon_ax


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_FILE, encoding="latin1")
df_plot = df.copy()

df_plot["treatment"] = (
    df_plot["treatment"]
    .astype(str)
    .str.strip()
    .str.capitalize()
)

df_plot["organism"] = (
    df_plot["organism"]
    .astype(str)
    .str.strip()
    .str.lower()
)

df_plot["organism"] = df_plot["organism"].replace({
    "seston": "POM",
    "pom": "POM",
    "copepod": "Copepoda",
    "copepods": "Copepoda",
    "copepoda": "Copepoda",
    "cladocera": "Diplostraca",
    "cladoceran": "Diplostraca",
    "daphnia": "Diplostraca",
    "diplostraca": "Diplostraca",
})


def extract_number(value):
    text = str(value)
    nums = "".join(c if c.isdigit() else " " for c in text).split()
    return int(nums[-1]) if nums else text


date_order = sorted(
    df_plot["date"].dropna().unique(),
    key=extract_number
)

week_map = {
    date: f"W{i+1}"
    for i, date in enumerate(date_order)
}

df_plot["week"] = df_plot["date"].map(week_map)


# ============================================================
# PREPARE SILHOUETTES
# ============================================================

daphnia_base = load_rgba(DAPHNIA_IMAGE)
copepod_base = load_rgba(COPEPOD_IMAGE)

daphnia_images = {
    trt: recolor_black_silhouette(daphnia_base, col)
    for trt, col in TREATMENT_COLORS.items()
}

copepod_images = {
    trt: recolor_black_silhouette(copepod_base, col)
    for trt, col in TREATMENT_COLORS.items()
}

# Black silhouettes for legend
daphnia_black = crop_transparent(
    recolor_black_silhouette(daphnia_base, "#000000")
)

copepod_black = crop_transparent(
    recolor_black_silhouette(copepod_base, "#000000")
)


# ============================================================
# FIGURE
# ============================================================


DAPHNIA_ZOOM = 0.025
COPEPOD_ZOOM = 0.021
POM_SIZE = 62
fig, ax = plt.subplots(figsize=(7.25, 6.25))
fig.subplots_adjust(left=.095, right=.985, bottom=.092, top=.818)
# Only week text is offset. All symbols use the measured isotope coordinates.
labels = {
    ("Diplostraca","W4","Ambient"):(-10,-9),
    ("Copepoda","W4","Warm"):(-4,14),
    ("Copepoda","W3","Ambient"):(-4,-11),
    ("Copepoda","W3","Warm"):(9,9),
    ("Copepoda","W2","Ambient"):(-9,0),
    ("Copepoda","W2","Warm"):(-12,-6),
    ("Copepoda","W1","Ambient"):(6,-14),
    ("Copepoda","W1","Warm"):(6,12),
    ("Copepoda","W4","Ambient"):(-13,0),
    ("Copepoda","W4","Hot"):(-13,0),
    ("Copepoda","W3","Hot"):(-9,0),
    ("Diplostraca","W1","Warm"):(-12,3),
    ("Diplostraca","W2","Ambient"):(-12,0),
    ("Diplostraca","W4","Warm"):(-12,0),
    ("POM","W1","Warm"):(-7,5),
    ("POM","W1","Ambient"):(7,-2),
    ("Diplostraca","W3","Hot"):(13,-10), ("POM","W3","Hot"):(7,3),
    ("POM","W2","Ambient"):(-7,0),
    ("POM","W4","Warm"):(-7,0),
    ("POM","W4","Ambient"):(-7,0),
}
for row in df_plot.itertuples():
    xy = row.d13C, row.d15N
    org, week, tr = row.organism, row.week, row.treatment
    color = TREATMENT_COLORS[tr]
    if org == "POM":
        ax.scatter(*xy, marker="^", s=POM_SIZE, facecolor=color,
                   edgecolor="black", linewidth=.7, zorder=4)
        width = 7
    else:
        cope = org == "Copepoda"
        image = (copepod_images if cope else daphnia_images)[tr]
        zoom = COPEPOD_ZOOM if cope else DAPHNIA_ZOOM
        icon = OffsetImage(image,zoom=zoom,interpolation="lanczos")
        ax.add_artist(AnnotationBbox(icon,xy,xycoords="data",box_alignment=(.5,.5),
                                    frameon=False,pad=0,zorder=4))
        width = 9 if cope else 10
    dx,dy = labels.get((org,week,tr),(width,0))
    ax.annotate(week,xy,xytext=(dx,dy),textcoords="offset points",
                ha="right" if dx < 0 else "left",va="center",fontsize=9,zorder=6,
                bbox=dict(facecolor="white",edgecolor="none",pad=0.1))

for organism, props in TRAJECTORY_SETTINGS.items():

    subset = df_plot[
        (df_plot["organism"] == organism) &
        (df_plot["week"].isin(["W1", "W4"]))
    ].copy()

    # Mean isotope coordinates across Ambient, Warm, and Hot
    means = (
        subset
        .groupby("week")[["d13C", "d15N"]]
        .mean()
    )

    if "W1" in means.index and "W4" in means.index:

        # Mean Week 1 position
        x1 = means.loc["W1", "d13C"]
        y1 = means.loc["W1", "d15N"]

        # Mean Week 4 position
        x4 = means.loc["W4", "d13C"]
        y4 = means.loc["W4", "d15N"]

        ax.annotate(
            "",
            xy=(x4, y4),       # arrow head at W4 mean
            xytext=(x1, y1),   # arrow tail at W1 mean
            arrowprops=dict(
                arrowstyle="-|>",
                color=props["color"],
                lw=props["lw"],
                mutation_scale=13,
                connectionstyle=f"arc3,rad={props['rad']}",
                shrinkA=3,
                shrinkB=3,
                alpha=0.95,
            ),
            zorder=5
        )


# ============================================================
# AXES LIMITS
# ============================================================


ax.set_xlim(df_plot.d13C.min()-1.15,df_plot.d13C.max()+1.25)
ax.set_ylim(df_plot.d15N.min()-.65,df_plot.d15N.max()+.8)
ax.set_xlabel(r"$\delta^{13}$C (‰)")
ax.set_ylabel(r"$\delta^{15}$N (‰)")
ax.grid(False)
treatment_handles = [
    Line2D(
        [0], [0],
        marker="s",
        linestyle="None",
        markerfacecolor=TREATMENT_COLORS[k],
        markeredgecolor="none",
        markersize=8
    )
    for k in ["Ambient", "Warm", "Hot"]
]

treatment_text = [
    TREATMENT_LABELS[k]
    for k in ["Ambient", "Warm", "Hot"]
]

fig.legend(
    treatment_handles,
    treatment_text,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.997),
    ncol=3,
    frameon=False,
    columnspacing=2.0,
    handletextpad=0.5
)


# ============================================================
# ORGANISM LEGEND — SECOND ROW WITH REAL SILHOUETTES
# ============================================================


legend_shift = 0
fig.add_artist(Line2D([.24 + legend_shift],[.914],transform=fig.transFigure,marker="^",ms=np.sqrt(POM_SIZE),color="black"))
add_legend_image(fig,copepod_black,[.36 + legend_shift,.894,.052,.04])
add_legend_image(fig,daphnia_black,[.568 + legend_shift,.894,.036,.04])
for pos,label in zip([.26,.417,.615],["POM","Copepoda","Diplostraca"]):
    fig.text(pos + legend_shift,.914,label,va="center")
fig.text(.5,.862,"W1 = Week 1       W2 = Week 2       W3 = Week 3       W4 = Week 4",
         ha="center",va="center",fontsize=9)
fig.savefig(OUTPUT_FILE,dpi=1200,facecolor="white")
plt.close(fig)
print("Saved",OUTPUT_FILE)
