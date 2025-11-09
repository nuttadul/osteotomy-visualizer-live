
# streamlit_app_single_live.py
import io, math
from typing import List, Tuple, Optional
import numpy as np
from PIL import Image, ImageOps, ImageDraw
import streamlit as st
from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="Osteotomy Visualizer — Single-Panel Live", layout="wide")

Pt = Tuple[float, float]
Line = List[Pt]

# ---------------- helpers ----------------
def load_rgba(b: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(b))
    return ImageOps.exif_transpose(img).convert("RGBA")

def angle_deg(p0: Pt, p1: Pt) -> float:
    dx = p1[0] - p0[0]; dy = p1[1] - p0[1]
    a = math.degrees(math.atan2(-dy, dx))  # y-down
    if a < 0: a += 360.0
    return a

def polygon_mask(size: Tuple[int,int], pts: List[Pt]) -> Image.Image:
    m = Image.new("L", size, 0)
    if len(pts) >= 3:
        ImageDraw.Draw(m).polygon(pts, fill=255, outline=255)
    return m

def centroid(pts: List[Pt]) -> Optional[Pt]:
    if len(pts) < 3: return None
    x = [p[0] for p in pts]; y = [p[1] for p in pts]
    a=cx=cy=0.0
    for i in range(len(pts)):
        j = (i+1) % len(pts)
        cross = x[i]*y[j] - x[j]*y[i]
        a += cross; cx += (x[i]+x[j])*cross; cy += (y[i]+y[j])*cross
    a *= 0.5
    if abs(a) < 1e-9: return None
    return (cx/(6*a), cy/(6*a))

def apply_affine_fragment(moving: Image.Image, dx: float, dy: float,
                          rot_deg: float, center_xy: Pt) -> Image.Image:
    rot = moving.rotate(rot_deg, resample=Image.BICUBIC, center=center_xy, expand=False)
    out = Image.new("RGBA", moving.size, (0,0,0,0))
    out.alpha_composite(rot, (int(round(dx)), int(round(dy))))
    return out

def rotate_point(p: Pt, center: Pt, deg: float) -> Pt:
    ang = math.radians(deg); c, s = math.cos(ang), math.sin(ang)
    cx, cy = center; x, y = p[0] - cx, p[1] - cy
    xr =  x * c + y * s
    yr = -x * s + y * c
    return (cx + xr, cy + yr)

def transform_line(line: Line, center: Pt, dx: float, dy: float, theta: float) -> Line:
    if len(line) != 2: return line
    p0 = rotate_point(line[0], center, theta)
    p1 = rotate_point(line[1], center, theta)
    return [(p0[0] + dx, p0[1] + dy), (p1[0] + dx, p1[1] + dy)]

def parse_line(obj):
    return [(float(obj.get("x1",0)), float(obj.get("y1",0))),
            (float(obj.get("x2",0)), float(obj.get("y2",0)))]
def parse_poly_points(obj):
    if obj.get("type") in ("polyline","polygon") and isinstance(obj.get("points"), list):
        left = float(obj.get("left",0)); top = float(obj.get("top",0))
        sx = float(obj.get("scaleX",1)); sy = float(obj.get("scaleY",1))
        pts = []
        for p in obj["points"]:
            pts.append((left + sx*float(p.get("x",0)), top + sy*float(p.get("y",0))))
        return pts
    if "path" in obj and isinstance(obj["path"], list):
        pts = []
        for cmd in obj["path"]:
            if isinstance(cmd, list) and len(cmd) >= 3 and cmd[0] in ("M","L"):
                pts.append((float(cmd[1]), float(cmd[2])))
        return pts
    return []
def sqdist(a,b): dx=a[0]-b[0]; dy=a[1]-b[1]; return dx*dx + dy*dy

def safe_canvas(background_pil, *, drawing_mode, stroke_color, stroke_width, key, width, height, update_streamlit=True, point_display_radius=6):
    """Robust st_canvas wrapper for single-panel live use."""
    bg_np = np.array(background_pil.convert("RGB"))
    try:
        return st_canvas(
            background_image=background_pil,
            display_ratio=1.0,
            background_color=None,
            fill_color="rgba(0,0,0,0)",
            drawing_mode=drawing_mode,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
            update_streamlit=update_streamlit,
            width=width, height=height,
            key=key, display_toolbar=True,
            point_display_radius=point_display_radius,
        )
    except TypeError:
        pass
    except Exception:
        pass
    try:
        return st_canvas(
            background_image=background_pil,
            background_color=None,
            fill_color="rgba(0,0,0,0)",
            drawing_mode=drawing_mode,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
            update_streamlit=update_streamlit,
            width=width, height=height,
            key=key, display_toolbar=True,
            point_display_radius=point_display_radius,
        )
    except Exception:
        pass
    try:
        return st_canvas(
            background_image=bg_np,
            background_color=None,
            fill_color="rgba(0,0,0,0)",
            drawing_mode=drawing_mode,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
            update_streamlit=update_streamlit,
            width=width, height=height,
            key=key, display_toolbar=True,
            point_display_radius=point_display_radius,
        )
    except Exception:
        pass
    return st_canvas(
        background_color="#ffffff",
        fill_color="rgba(0,0,0,0)",
        drawing_mode=drawing_mode,
        stroke_color=stroke_color,
        stroke_width=stroke_width,
        update_streamlit=update_streamlit,
        width=width, height=height,
        key=key, display_toolbar=True,
        point_display_radius=point_display_radius,
    )

# ---------------- state ----------------
ss = st.session_state
defaults = dict(
    dispw=1100,
    tool="Osteotomy",
    poly=[], poly_open=True, poly_closed=False,
    hinge=None, cora=None,
    prox_axis=[], dist_axis=[],
    prox_joint=[], dist_joint=[],
    move_segment="distal",
    dx=0, dy=0, theta=0.0,
    snap_px=12,
    nonce=0,
)
for k,v in defaults.items(): ss.setdefault(k, v)

# ---------------- sidebar ----------------
st.sidebar.markdown("### Osteotomy Visualizer — Live (Single Panel)")
st.sidebar.caption("Department of Orthopaedic Surgery,\nFaculty of Medicine Siriraj Hospital,\nMahidol University, Thailand")
st.sidebar.markdown("---")

st.sidebar.header("Load image")
up = st.sidebar.file_uploader(" ", type=["png","jpg","jpeg","tif","tiff"])

TOOL_LABELS = [
    "Proximal joint orientation line",
    "Proximal axis",
    "Distal joint orientation line",
    "Distal axis",
    "Osteotomy polygon",
    "HINGE",
    "CORA",
]
MAP = {
    "Proximal joint orientation line": "Prox joint",
    "Proximal axis": "Prox axis",
    "Distal joint orientation line": "Dist joint",
    "Distal axis": "Dist axis",
    "Osteotomy polygon": "Osteotomy",
    "HINGE": "HINGE",
    "CORA": "CORA",
}
invMAP = {v:k for k,v in MAP.items()}
default_display = invMAP.get(ss.tool, "Osteotomy polygon")
tool_choice = st.sidebar.radio("Tool", TOOL_LABELS, index=TOOL_LABELS.index(default_display))
tool = MAP[tool_choice]
if ss.tool != tool:
    ss.tool = tool
    ss.nonce += 1

c1,c2,c3,c4 = st.sidebar.columns(4)
if c1.button("Reset osteotomy"): ss.poly=[]; ss.poly_open=True; ss.poly_closed=False; ss.nonce += 1
if c2.button("Reset axes"): ss.prox_axis=[]; ss.dist_axis=[]; ss.nonce += 1
if c3.button("Reset joints"): ss.prox_joint=[]; ss.dist_joint=[]; ss.nonce += 1
if c4.button("Clear points"): ss.hinge=None; ss.cora=None; ss.nonce += 1

st.sidebar.markdown("**Delete selected item**")
del_choice = st.sidebar.selectbox("(select to clear one)", ["(none)","Proximal axis","Distal axis","Proximal joint orientation line","Distal joint orientation line"])
if st.sidebar.button("Delete"):
    if del_choice == "Proximal axis": ss.prox_axis = []
    elif del_choice == "Distal axis": ss.dist_axis = []
    elif del_choice == "Proximal joint orientation line": ss.prox_joint = []
    elif del_choice == "Distal joint orientation line": ss.dist_joint = []
    ss.nonce += 1

ss.move_segment = st.sidebar.radio("Move which part after osteotomy?",
                                   ["distal","proximal"], horizontal=True,
                                   index=0 if ss.move_segment=="distal" else 1)
st.sidebar.markdown("---")
ss.dx    = st.sidebar.slider("ΔX (⟂ proximal axis)  px", -200, 200, int(ss.dx), 1)
ss.dy    = st.sidebar.slider("ΔY (∥ proximal axis)  px", -200, 200, int(ss.dy), 1)
ss.theta = st.sidebar.slider("Rotate (°)", -60.0, 60.0, float(ss.theta), 0.2)

# ---------------- main ----------------
if not up:
    st.info("Upload an image to begin.")
    st.stop()

src = load_rgba(up.getvalue())
W,H = src.size
scale = min(ss.dispw/float(W), 1.0)
cw,ch = int(round(W*scale)), int(round(H*scale))
disp = src.resize((cw, ch), Image.NEAREST)

# ---------- build current composite (background for canvas) ----------
center_for_motion: Pt = ss.hinge or centroid(ss.poly) or (cw/2.0, ch/2.0)
composite = disp.copy()

if ss.poly_closed and len(ss.poly) >= 3:
    m = polygon_mask((cw,ch), ss.poly)
    inv = ImageOps.invert(m)
    prox = Image.new("RGBA", (cw,ch), (0,0,0,0)); prox.paste(disp, (0,0), inv)
    dist = Image.new("RGBA", (cw,ch), (0,0,0,0)); dist.paste(disp, (0,0), m)
    moving = dist if ss.move_segment=="distal" else prox
    fixed  = prox if ss.move_segment=="distal" else dist
    moved  = apply_affine_fragment(moving, ss.dx, ss.dy, ss.theta, center_for_motion)
    base   = Image.new("RGBA", (cw,ch), (0,0,0,0))
    base.alpha_composite(fixed); base.alpha_composite(moved)
    composite = base

# ---------- draw overlays (angles, nodes, transformed lines) onto background ----------
background = composite.copy().convert("RGBA")
d = ImageDraw.Draw(background, "RGBA")

# polygon
if ss.poly:
    if len(ss.poly) >= 2: d.line(ss.poly, fill=(0,255,255,255), width=2)
    if ss.poly_closed and len(ss.poly) >= 3:
        d.line([ss.poly[-1], ss.poly[0]], fill=(0,255,255,255), width=2)
    for p in ss.poly:
        d.ellipse([p[0]-4,p[1]-4,p[0]+4,p[1]+4], fill=(0,255,255,200))

# transform moving side lines for parity with background
px_ax = ss.prox_axis[:]; ds_ax = ss.dist_axis[:]
px_jt = ss.prox_joint[:]; ds_jt = ss.dist_joint[:]
if ss.poly_closed and len(ss.poly) >= 3:
    if ss.move_segment == "distal":
        if len(ds_ax)==2: ds_ax = transform_line(ds_ax, center_for_motion, ss.dx, ss.dy, ss.theta)
        if len(ds_jt)==2: ds_jt = transform_line(ds_jt, center_for_motion, ss.dx, ss.dy, ss.theta)
    else:
        if len(px_ax)==2: px_ax = transform_line(px_ax, center_for_motion, ss.dx, ss.dy, ss.theta)
        if len(px_jt)==2: px_jt = transform_line(px_jt, center_for_motion, ss.dx, ss.dy, ss.theta)

def _draw_line(line: Line, col):
    if len(line)==2:
        d.line(line, fill=col, width=3)
        for p in line:
            d.ellipse([p[0]-4,p[1]-4,p[0]+4,p[1]+4], fill=col)

_draw_line(px_ax, (66,133,244,255))
_draw_line(ds_ax, (221,0,221,255))
_draw_line(px_jt,(255,215,0,220))
_draw_line(ds_jt,(255,215,0,220))

if ss.hinge:
    x,y = ss.hinge
    d.ellipse([x-7,y-7,x+7,y+7], outline=(255,165,0,255), width=3)
    d.line([(x-12,y),(x+12,y)], fill=(255,165,0,255), width=1)
    d.line([(x,y-12),(x,y+12)], fill=(255,165,0,255), width=1)
if ss.cora:
    x,y=ss.cora; d.ellipse([x-6,y-6,x+6,y+6], outline=(0,200,0,255), width=2)

# simple angle readouts (stacked top-left)
def _label(line: Line, y):
    if len(line)==2:
        a = angle_deg(line[0], line[1])
        d.rectangle([6,y-12,220,y+6], fill=(0,0,0,150))
        d.text((10,y-10), f"angle {a:.1f}°", fill=(255,255,255,230))
y=8
if len(px_jt)==2: _label(px_jt, y); y+=18
if len(ds_jt)==2: _label(ds_jt, y); y+=18
if len(px_ax)==2:  _label(px_ax,  y); y+=18
if len(ds_ax)==2:  _label(ds_ax,  y); y+=18

background = background.convert("RGB")  # canvas background

# ---------- single canvas (draw on top of updated background) ----------
if tool == "Osteotomy":
    drawing_mode = "polyline" if ss.poly_open else "transform"
    color = "#00FFFF"; width_px = 2; point_radius = 6
elif tool in ("Prox axis","Dist axis"):
    drawing_mode = "line"; color = "#4285F4" if tool=="Prox axis" else "#DD00DD"; width_px = 3; point_radius = 6
elif tool in ("Prox joint","Dist joint"):
    drawing_mode = "line"; color = "#FFD700"; width_px = 3; point_radius = 6
elif tool == "HINGE":
    drawing_mode = "point"; color = "#FFA500"; width_px = 1; point_radius = 6
elif tool == "CORA":
    drawing_mode = "point"; color = "#00AA33"; width_px = 1; point_radius = 6
else:
    drawing_mode = "transform"; color = "#00FFFF"; width_px = 2; point_radius = 6

result = safe_canvas(
    background_pil=background,
    drawing_mode=drawing_mode,
    stroke_color=color,
    stroke_width=width_px,
    key=f"canvas-single-{ss.nonce}-{tool}",
    width=cw, height=ch,
    update_streamlit=True,
    point_display_radius=point_radius,
)

# ---------- capture strokes -> persist ----------
if result.json_data:
    objs = result.json_data.get("objects", [])
    # last non-image object
    for obj in reversed(objs):
        typ = obj.get("type","")
        if typ == "image": continue

        # points for HINGE/CORA
        if drawing_mode == "point" and typ in ("circle","path"):
            # fabric point may be "path" or "circle" depending on version
            if typ == "circle":
                cx = float(obj.get("left",0)) + float(obj.get("radius",0))*float(obj.get("scaleX",1))
                cy = float(obj.get("top",0))  + float(obj.get("radius",0))*float(obj.get("scaleY",1))
                pt = (cx, cy)
            else:
                # crude path center: first "M" command
                path = obj.get("path", [])
                pt = None
                for cmd in path:
                    if isinstance(cmd, list) and len(cmd) >= 3 and cmd[0] == "M":
                        pt = (float(cmd[1]), float(cmd[2])); break
                if pt is None: break
            if tool == "HINGE": ss.hinge = pt
            else: ss.cora = pt
            ss.nonce += 1
            st.experimental_rerun()
            break

        # lines
        if drawing_mode == "line" and typ == "line":
            seg = parse_line(obj)
            if tool == "Prox axis": ss.prox_axis = seg
            elif tool == "Dist axis": ss.dist_axis = seg
            elif tool == "Prox joint": ss.prox_joint = seg
            elif tool == "Dist joint": ss.dist_joint = seg
            break

        # polygon (polyline with snap close)
        if tool == "Osteotomy" and typ in ("polyline","path","polygon"):
            pts = parse_poly_points(obj)
            if len(pts) >= 2:
                p0, plast = pts[0], pts[-1]
                if sqdist(p0, plast) <= (ss.snap_px * ss.snap_px) and len(pts) >= 3:
                    pts[-1] = p0
                    ss.poly = pts
                    ss.poly_open = False
                    ss.poly_closed = True
                    ss.nonce += 1
                    st.experimental_rerun()
                else:
                    ss.poly = pts
            break

# footer
with st.expander("User Guide", expanded=False):
    st.markdown("""
- **Draw directly on the image** (live canvas).  
- **Lines:** choose a tool, drag to create the line (release to persist).  
- **Osteotomy polygon:** click to add points; return near the first point to close.  
- **HINGE/CORA:** switch to the tool and click once on the image (point mode).  
- Sliders: ΔX is **perpendicular** to the proximal axis; ΔY is **parallel** to the proximal axis; θ rotates around **HINGE** (or polygon centroid if none).
""")
