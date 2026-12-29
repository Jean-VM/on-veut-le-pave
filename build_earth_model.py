import argparse
import json
import math
import os
import urllib.request
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# =============================================================================
# CONFIGURATION
# =============================================================================
SIDE_CM = 33.0
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PIECES_DIR = os.path.join(OUT_DIR, "pieces")
DATA_DIR = os.path.join(OUT_DIR, "data")
DATA_50M = os.path.join(DATA_DIR, "ne_50m_countries.geojson")
DATA_110M = os.path.join(DATA_DIR, "ne_110m_countries.geojson")

NATURAL_EARTH_URLS = {
    DATA_50M: "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_countries.geojson",
    DATA_110M: "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson",
}

os.makedirs(PIECES_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# Uniform physical scale for all 32 individual piece PNGs (auto-scaled if SIDE_CM changes)
PX_PER_CM = 20.0
PIECE_W = 1600
PIECE_H = 1760

# High-res equirectangular Earth texture for crisp gnomonic sampling
TEX_W = 8192
TEX_H = 4096

# Color palette (space-visible Earth with distinguishable countries)
OCEAN_TOP = np.array([14, 62, 118], dtype=np.float32)
OCEAN_EQ = np.array([24, 108, 174], dtype=np.float32)

COUNTRY_PALETTE = {
    1: (106, 160, 88),
    2: (132, 176, 98),
    3: (88, 146, 84),
    4: (148, 180, 108),
    5: (112, 164, 104),
    6: (138, 168, 92),
    7: (98, 154, 96),
}
ANTARCTICA_COLOR = (232, 242, 250)
GREENLAND_COLOR = (206, 224, 232)
BORDER_COLOR_2D = (24, 38, 32, 225)
COAST_COLOR_2D = (10, 32, 54, 240)


def ensure_natural_earth_data():
    for path, url in NATURAL_EARTH_URLS.items():
        if not os.path.exists(path):
            print(f"Downloading {os.path.basename(path)}...")
            urllib.request.urlretrieve(url, path)


def load_font(size, bold=False):
    candidates = (
        [
            # Windows
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/calibrib.ttf",
            # macOS
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            # Linux
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            # Windows
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/calibri.ttf",
            # macOS
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            # Linux
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    # Cross-platform fallback via matplotlib's bundled DejaVuSans
    try:
        import matplotlib
        mpl_font = os.path.join(
            matplotlib.get_data_path(),
            "fonts",
            "ttf",
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        )
        if os.path.exists(mpl_font):
            return ImageFont.truetype(mpl_font, size)
    except Exception:
        pass
    return ImageFont.load_default()


# =============================================================================
# 1. EXACT 3D TRUNCATED ICOSAHEDRON GEOMETRY & NUMBERING
# =============================================================================
def build_geometry():
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    raw_ico = np.array(
        [
            [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
            [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
            [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    raw_ico /= np.linalg.norm(raw_ico, axis=1, keepdims=True)

    # Rotate vertex 5 (0, 1, phi) to +Z (North Pole)
    v_top = raw_ico[5]
    ang_x = math.atan2(v_top[1], v_top[2])
    cx, sx = math.cos(ang_x), math.sin(ang_x)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ico = raw_ico @ Rx.T

    top_idx = int(np.argmax(ico[:, 2]))

    # Adjacency on icosahedron
    adj = [[] for _ in range(12)]
    for i in range(12):
        for j in range(i + 1, 12):
            if np.linalg.norm(ico[i] - ico[j]) < 1.2:
                adj[i].append(j)
                adj[j].append(i)

    # Align one of the 5 top hexagons to lon = +10 deg E (Western/Central Europe)
    top_hex_lons = []
    for j in adj[top_idx]:
        for k in adj[j]:
            if k > j and top_idx in adj[k]:
                c = ico[top_idx] + ico[j] + ico[k]
                c /= np.linalg.norm(c)
                top_hex_lons.append(math.degrees(math.atan2(c[1], c[0])))
    closest_lon = min(top_hex_lons, key=lambda l: abs(l - 10.0))
    ang_z = math.radians(10.0 - closest_lon)
    cz, sz = math.cos(ang_z), math.sin(ang_z)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    ico = ico @ Rz.T

    def edge_pt(u, v):
        return (2.0 * ico[u] + ico[v]) / 3.0

    faces = []

    # 12 Pentagons
    for u in range(12):
        c = ico[u].copy()
        nbs = list(adj[u])
        ref = ico[nbs[0]] - c
        ref -= np.dot(ref, c) * c
        ref /= np.linalg.norm(ref)
        ortho = np.cross(c, ref)
        nbs.sort(key=lambda v: math.atan2(np.dot(ico[v] - c, ortho), np.dot(ico[v] - c, ref)))
        pts = np.array([edge_pt(u, v) for v in nbs], dtype=np.float64)
        faces.append({"type": "pent", "pts": pts, "normal": c})

    # 20 Hexagons
    for i in range(12):
        for j in adj[i]:
            if j <= i:
                continue
            for k in adj[j]:
                if k <= j or k not in adj[i]:
                    continue
                tri = [i, j, k]
                c = ico[i] + ico[j] + ico[k]
                c /= np.linalg.norm(c)
                n = np.cross(ico[j] - ico[i], ico[k] - ico[i])
                if np.dot(n, c) < 0:
                    tri = [i, k, j]
                u, v, w = tri
                pts = np.array(
                    [
                        edge_pt(u, v), edge_pt(v, u),
                        edge_pt(v, w), edge_pt(w, v),
                        edge_pt(w, u), edge_pt(u, w),
                    ],
                    dtype=np.float64,
                )
                faces.append({"type": "hex", "pts": pts, "normal": c})

    # Scale so every edge == SIDE_CM (33.0 cm)
    raw_edge = np.linalg.norm(faces[0]["pts"][1] - faces[0]["pts"][0])
    scale = SIDE_CM / raw_edge
    for f in faces:
        f["pts"] = f["pts"] * scale
        edges = [
            np.linalg.norm(f["pts"][(k + 1) % len(f["pts"])] - f["pts"][k])
            for k in range(len(f["pts"]))
        ]
        assert max(edges) - min(edges) < 1e-8 and abs(edges[0] - SIDE_CM) < 1e-8
        f["d"] = float(np.dot(f["pts"][0], f["normal"]))
        f["center"] = f["normal"] * f["d"]
        f["lat"] = math.degrees(math.asin(np.clip(f["normal"][2], -1.0, 1.0)))
        f["lon"] = math.degrees(math.atan2(f["normal"][1], f["normal"][0]))

    # Sort North -> South in exact bands, then Eastward starting at Europe (lon >= -25)
    def lon_order(lon):
        return (lon + 25.0) % 360.0

    faces.sort(key=lambda f: (-round(f["lat"], 1), lon_order(f["lon"])))

    ring_names = {
        1: "Ring 1 · North Pole",
        2: "Ring 2 · Northern Hexagons (+52.6°N)",
        3: "Ring 3a · Northern Pentagons (+26.6°N)",
        4: "Ring 3b · North-Equatorial Hexagons (+10.8°N)",
        5: "Ring 4a · South-Equatorial Hexagons (-10.8°S)",
        6: "Ring 4b · Southern Pentagons (-26.6°S)",
        7: "Ring 5 · Southern Hexagons (-52.6°S)",
        8: "Ring 6 · South Pole (Mounting Hatch)",
    }

    for idx, f in enumerate(faces, 1):
        f["id"] = idx
        if idx == 1:
            band = 1
        elif idx <= 6:
            band = 2
        elif idx <= 11:
            band = 3
        elif idx <= 16:
            band = 4
        elif idx <= 21:
            band = 5
        elif idx <= 26:
            band = 6
        elif idx <= 31:
            band = 7
        else:
            band = 8
        f["band"] = band
        f["band_label"] = ring_names[band]

        # Local 2D basis (u_axis = East/Right, v_axis = North/Up, u x v = +normal)
        n = f["normal"]
        if abs(n[2]) < 0.999:
            v = np.array([0.0, 0.0, 1.0]) - n[2] * n
            v /= np.linalg.norm(v)
            u = np.cross(v, n)
            u /= np.linalg.norm(u)
        elif n[2] > 0:  # North pole: align +10E (Europe / #02) straight DOWN (-v) so bottom edge is horizontal
            ang = math.radians(10.0)
            v = np.array([-math.cos(ang), -math.sin(ang), 0.0])
            u = np.cross(v, n)
            u /= np.linalg.norm(u)
        else:  # South pole: align +10E (Africa / #27-#31 symmetry) straight UP (+v) so pentagon sits flat & symmetric
            ang = math.radians(10.0)
            v = np.array([math.cos(ang), math.sin(ang), 0.0])
            u = np.cross(v, n)
            u /= np.linalg.norm(u)
        assert np.dot(np.cross(u, v), n) > 0.999
        f["u_axis"] = u
        f["v_axis"] = v

        # 2D polygon vertices in cm (centered at face center)
        rel = f["pts"] - f["center"]
        f["pts_2d"] = np.column_stack([rel @ u, rel @ v])

    # Compute exact edge-to-neighbor adjacency
    for f in faces:
        n_v = len(f["pts"])
        neighbors = []
        for k in range(n_v):
            a = f["pts"][k]
            b = f["pts"][(k + 1) % n_v]
            found = None
            for g in faces:
                if g["id"] == f["id"]:
                    continue
                d_a = np.min(np.linalg.norm(g["pts"] - a, axis=1))
                d_b = np.min(np.linalg.norm(g["pts"] - b, axis=1))
                if d_a < 1e-4 and d_b < 1e-4:
                    dihedral = math.degrees(math.acos(np.clip(-np.dot(f["normal"], g["normal"]), -1.0, 1.0)))
                    found = {
                        "edge_idx": k,
                        "neighbor_id": g["id"],
                        "neighbor_type": g["type"],
                        "dihedral_deg": round(dihedral, 1),
                    }
                    break
            assert found is not None, f"Missing neighbor on face {f['id']} edge {k}"
            neighbors.append(found)
        f["edges"] = neighbors

    return faces


# =============================================================================
# 2. LOAD NATURAL EARTH & BUILD HIGH-RES RASTER + 3D VECTOR BORDERS
# =============================================================================
def lonlat_to_xyz(lon_deg, lat_deg):
    lon = np.radians(lon_deg)
    lat = np.radians(lat_deg)
    clat = np.cos(lat)
    return np.column_stack([clat * np.cos(lon), clat * np.sin(lon), np.sin(lat)])


def build_earth_assets(geojson_path):
    print("Loading Natural Earth GeoJSON...")
    with open(geojson_path, "r", encoding="utf-8") as f:
        gj = json.load(f)

    # Create ocean base image with subtle latitude gradient
    lat_grid = np.linspace(90.0, -90.0, TEX_H, dtype=np.float32)[:, None]
    t = np.maximum(0.0, np.cos(np.radians(lat_grid))) ** 0.7
    ocean_rgb = (OCEAN_TOP * (1.0 - t) + OCEAN_EQ * t).astype(np.uint8)
    tex_arr = np.broadcast_to(ocean_rgb[:, None, :], (TEX_H, TEX_W, 3)).copy()
    tex_img = Image.fromarray(tex_arr, mode="RGB")
    draw = ImageDraw.Draw(tex_img)

    border_polylines_3d = []
    country_labels = []

    def ring_to_px(ring):
        pts = []
        for lon, lat in ring:
            x = (lon + 180.0) / 360.0 * TEX_W
            y = (90.0 - lat) / 180.0 * TEX_H
            pts.append((x, y))
        return pts

    def add_ring_3d(ring):
        arr = np.asarray(ring, dtype=np.float64)
        if len(arr) < 2:
            return
        # Remove artificial antimeridian/pole closure segments (e.g., Antarctica +-180 seam & lat=-90 edge)
        lon0, lat0 = arr[:-1, 0], arr[:-1, 1]
        lon1, lat1 = arr[1:, 0], arr[1:, 1]
        bad_seg = (
            (np.abs(lon1 - lon0) > 120.0)
            | ((np.abs(lon0) > 179.85) & (np.abs(lon1) > 179.85))
            | ((lat0 < -89.0) & (lat1 < -89.0))
        )
        # Split into contiguous good runs
        start = 0
        for idx_bad in np.where(bad_seg)[0]:
            if idx_bad >= start + 1:
                ch = arr[start : idx_bad + 1]
                border_polylines_3d.append(lonlat_to_xyz(ch[:, 0], ch[:, 1]))
            start = idx_bad + 1
        if len(arr) - 1 >= start + 1:
            ch = arr[start:]
            border_polylines_3d.append(lonlat_to_xyz(ch[:, 0], ch[:, 1]))

    for feat in gj["features"]:
        props = feat["properties"]
        name = props.get("NAME") or props.get("ADMIN") or ""
        mc = int(props.get("MAPCOLOR7") or 1)
        labelrank = int(props.get("LABELRANK") or 6)
        pop = float(props.get("POP_EST") or 0)

        if name == "Antarctica":
            fill = ANTARCTICA_COLOR
        elif name == "Greenland":
            fill = GREENLAND_COLOR
        else:
            fill = COUNTRY_PALETTE.get(mc, (112, 164, 96))

        geom = feat["geometry"]
        polys = (
            [geom["coordinates"]]
            if geom["type"] == "Polygon"
            else geom["coordinates"]
        )

        largest_ring = None
        largest_area = -1.0

        for poly in polys:
            outer = poly[0]
            px_outer = ring_to_px(outer)
            if len(px_outer) >= 3:
                draw.polygon(px_outer, fill=fill)
            add_ring_3d(outer)

            # Estimate bounding box area for label placement
            arr = np.asarray(outer, dtype=np.float64)
            span = (arr[:, 0].max() - arr[:, 0].min()) * (arr[:, 1].max() - arr[:, 1].min()) * math.cos(math.radians(arr[:, 1].mean()))
            if span > largest_area:
                largest_area = span
                largest_ring = arr

            # Interior holes (lakes / enclaves)
            for hole in poly[1:]:
                px_hole = ring_to_px(hole)
                if len(px_hole) >= 3:
                    # Estimate ocean color at hole mean latitude
                    h_lat = sum(p[1] for p in hole) / len(hole)
                    th = math.cos(math.radians(h_lat)) ** 0.7
                    hc = tuple(int(OCEAN_TOP[c] * (1 - th) + OCEAN_EQ[c] * th) for c in range(3))
                    draw.polygon(px_hole, fill=hc)
                add_ring_3d(hole)

        if largest_ring is not None and (labelrank <= 4 or pop > 12_000_000 or largest_area > 18.0):
            # Centroid of largest polygon (simple mean, good enough for major countries)
            clon = float(np.mean(largest_ring[:, 0]))
            clat = float(np.mean(largest_ring[:, 1]))
            # Manual tweaks for awkward shapes (e.g., Russia/USA/Antarctica/France)
            if name == "France":
                clon, clat = 2.4, 46.6
            elif name == "United States of America":
                name = "USA"
                clon, clat = -98.5, 39.8
            elif name == "Russia":
                clon, clat = 95.0, 62.0
            elif name == "Canada":
                clon, clat = -106.0, 58.0
            elif name == "Norway":
                clon, clat = 9.0, 61.5
            elif name == "Chile":
                clon, clat = -71.0, -35.0
            elif name == "Indonesia":
                clon, clat = 114.0, -2.0
            elif name == "Antarctica":
                clon, clat = 0.0, -83.0
            elif name == "Dem. Rep. Congo":
                name = "DR Congo"
            elif name == "Central African Rep.":
                name = "CAR"
            elif name == "United Kingdom":
                name = "UK"
                clon, clat = -2.0, 54.0
            elif name == "South Africa":
                clon, clat = 24.5, -29.0

            xyz = lonlat_to_xyz([clon], [clat])[0]
            country_labels.append(
                {
                    "name": name,
                    "lon": clon,
                    "lat": clat,
                    "xyz": xyz,
                    "priority": (pop / 2e6) + min(largest_area, 120.0) * 0.4 + (80.0 if name in ("Antarctica", "Greenland") else 0.0),
                }
            )

    country_labels.sort(key=lambda x: -x["priority"])
    tex_rgb = np.asarray(tex_img, dtype=np.uint8)
    print(f"Built {TEX_W}x{TEX_H} Earth texture, {len(border_polylines_3d)} border polylines, {len(country_labels)} labels.")
    return tex_rgb, border_polylines_3d, country_labels


def sample_texture(tex_rgb, u_xyz):
    """Sample equirectangular texture at unit vectors u_xyz (..., 3)."""
    lon = np.arctan2(u_xyz[..., 1], u_xyz[..., 0])  # [-pi, pi]
    lat = np.arcsin(np.clip(u_xyz[..., 2], -1.0, 1.0))  # [-pi/2, pi/2]
    px = ((lon + math.pi) / (2.0 * math.pi) * (TEX_W - 1)).astype(np.int32)
    py = ((math.pi * 0.5 - lat) / math.pi * (TEX_H - 1)).astype(np.int32)
    np.clip(px, 0, TEX_W - 1, out=px)
    np.clip(py, 0, TEX_H - 1, out=py)
    return tex_rgb[py, px]


# =============================================================================
# 3. 2D CONVEX POLYGON CLIPPING (CYRUS-BECK) FOR VECTOR BORDERS
# =============================================================================
def build_halfplanes(poly_2d):
    """Return inward normals (M, 2) and offsets for convex CCW polygon poly_2d."""
    n = len(poly_2d)
    # Ensure CCW
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += poly_2d[i, 0] * poly_2d[j, 1] - poly_2d[j, 0] * poly_2d[i, 1]
    pts = poly_2d if area > 0 else poly_2d[::-1]
    edges = np.roll(pts, -1, axis=0) - pts
    # Inward normal for CCW edge (dx, dy) is (-dy, dx)
    normals = np.column_stack([-edges[:, 1], edges[:, 0]])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    # Point p is inside iff (p - pts[i]) . normals[i] >= 0
    return pts, normals


def clip_segments_to_convex_poly(p0, p1, poly_pts, poly_normals):
    """Vectorized Cyrus-Beck clipping of segments p0->p1 (K, 2) against convex polygon."""
    d = p1 - p0  # (K, 2)
    t_enter = np.zeros(len(p0), dtype=np.float64)
    t_exit = np.ones(len(p0), dtype=np.float64)
    valid = np.ones(len(p0), dtype=bool)

    for i in range(len(poly_pts)):
        n = poly_normals[i]
        num = (poly_pts[i] - p0) @ n  # <= 0 if p0 inside
        den = d @ n
        parallel = np.abs(den) < 1e-12
        valid &= ~(parallel & (num > 0))
        # entering: den > 0 -> t >= num / den
        # exiting: den < 0 -> t <= num / den
        safe_den = np.where(parallel, 1.0, den)
        t = num / safe_den
        entering = (~parallel) & (den > 0)
        exiting = (~parallel) & (den < 0)
        t_enter = np.where(entering, np.maximum(t_enter, t), t_enter)
        t_exit = np.where(exiting, np.minimum(t_exit, t), t_exit)

    valid &= t_enter < t_exit
    idx = np.where(valid)[0]
    if len(idx) == 0:
        return np.empty((0, 2)), np.empty((0, 2))
    q0 = p0[idx] + t_enter[idx, None] * d[idx]
    q1 = p0[idx] + t_exit[idx, None] * d[idx]
    return q0, q1


# =============================================================================
# 4. GENERATE ALL 32 INDIVIDUAL NUMBERED PIECE PNGS
# =============================================================================
def render_individual_pieces(faces, tex_rgb, border_polylines_3d, country_labels):
    print("Rendering 32 individual numbered piece PNGs...")
    font_title = load_font(44, bold=True)
    font_sub = load_font(26, bold=False)
    font_badge = load_font(54, bold=True)
    font_edge = load_font(24, bold=True)
    font_edge_sm = load_font(20, bold=False)
    font_country = load_font(21, bold=True)
    font_footer = load_font(22, bold=False)

    # Pre-build 15-degree graticule polylines in 3D
    grat_polylines = []
    for lat in range(-75, 90, 15):
        lons = np.linspace(-180, 180, 361)
        grat_polylines.append(lonlat_to_xyz(lons, np.full_like(lons, lat)))
    for lon in range(-180, 180, 15):
        lats = np.linspace(-88, 88, 181)
        grat_polylines.append(lonlat_to_xyz(np.full_like(lats, lon), lats))

    # Concatenate all border segments for ultra-fast vectorized projection per face
    seg_a_list, seg_b_list = [], []
    for pl in border_polylines_3d:
        seg_a_list.append(pl[:-1])
        seg_b_list.append(pl[1:])
    all_seg_a = np.vstack(seg_a_list)
    all_seg_b = np.vstack(seg_b_list)

    grat_a_list, grat_b_list = [], []
    for pl in grat_polylines:
        grat_a_list.append(pl[:-1])
        grat_b_list.append(pl[1:])
    all_grat_a = np.vstack(grat_a_list)
    all_grat_b = np.vstack(grat_b_list)

    cx_px = PIECE_W / 2.0
    cy_px = 930.0  # Center of polygon on canvas

    piece_summaries = []
    thumbnails = []

    for f in faces:
        fid = f["id"]
        ftype = f["type"]
        fname = f"piece_{fid:02d}_{'pentagon' if ftype == 'pent' else 'hexagon'}.png"
        fpath = os.path.join(PIECES_DIR, fname)

        n = f["normal"]
        d = f["d"]
        u = f["u_axis"]
        v = f["v_axis"]
        poly_2d = f["pts_2d"]  # in cm, (5 or 6, 2)
        poly_pts, poly_normals = build_halfplanes(poly_2d)

        # Canvas coordinates: x_cm = (px - cx_px) / PX_PER_CM, y_cm = (cy_px - py) / PX_PER_CM
        poly_px = np.column_stack([cx_px + poly_2d[:, 0] * PX_PER_CM, cy_px - poly_2d[:, 1] * PX_PER_CM])

        # Compute tight pixel bounding box of polygon
        min_x = max(0, int(math.floor(poly_px[:, 0].min())) - 2)
        max_x = min(PIECE_W - 1, int(math.ceil(poly_px[:, 0].max())) + 2)
        min_y = max(0, int(math.floor(poly_px[:, 1].min())) - 2)
        max_y = min(PIECE_H - 1, int(math.ceil(poly_px[:, 1].max())) + 2)

        xs = (np.arange(min_x, max_x + 1, dtype=np.float64) - cx_px) / PX_PER_CM
        ys = (cy_px - np.arange(min_y, max_y + 1, dtype=np.float64)) / PX_PER_CM
        gx, gy = np.meshgrid(xs, ys)

        # Inside-polygon mask
        inside = np.ones(gx.shape, dtype=bool)
        for i in range(len(poly_pts)):
            inside &= ((gx - poly_pts[i, 0]) * poly_normals[i, 0] + (gy - poly_pts[i, 1]) * poly_normals[i, 1]) >= -0.02

        # Gnomonic inverse: P = center + gx * u + gy * v -> unit vector
        canvas = Image.new("RGB", (PIECE_W, PIECE_H), (255, 255, 255))
        canvas_arr = np.asarray(canvas).copy()

        iy, ix = np.where(inside)
        P_3d = f["center"] + gx[iy, ix, None] * u + gy[iy, ix, None] * v
        P_unit = P_3d / np.linalg.norm(P_3d, axis=1, keepdims=True)
        rgb = sample_texture(tex_rgb, P_unit)
        canvas_arr[min_y + iy, min_x + ix] = rgb

        img = Image.fromarray(canvas_arr, mode="RGB").convert("RGBA")
        overlay = Image.new("RGBA", (PIECE_W, PIECE_H), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)

        # Draw clipped 15-deg graticule
        da = all_grat_a @ n
        db = all_grat_b @ n
        mask_g = (da > 0.45) & (db > 0.45)
        if np.any(mask_g):
            ga = all_grat_a[mask_g] * (d / da[mask_g, None]) - f["center"]
            gb = all_grat_b[mask_g] * (d / db[mask_g, None]) - f["center"]
            p0 = np.column_stack([ga @ u, ga @ v])
            p1 = np.column_stack([gb @ u, gb @ v])
            q0, q1 = clip_segments_to_convex_poly(p0, p1, poly_pts, poly_normals)
            for k in range(len(q0)):
                odraw.line(
                    [
                        (cx_px + q0[k, 0] * PX_PER_CM, cy_px - q0[k, 1] * PX_PER_CM),
                        (cx_px + q1[k, 0] * PX_PER_CM, cy_px - q1[k, 1] * PX_PER_CM),
                    ],
                    fill=(255, 255, 255, 70),
                    width=1,
                )

        # Draw clipped vector country borders & coastlines
        ba = all_seg_a @ n
        bb = all_seg_b @ n
        mask_b = (ba > 0.45) & (bb > 0.45)
        if np.any(mask_b):
            pa = all_seg_a[mask_b] * (d / ba[mask_b, None]) - f["center"]
            pb = all_seg_b[mask_b] * (d / bb[mask_b, None]) - f["center"]
            p0 = np.column_stack([pa @ u, pa @ v])
            p1 = np.column_stack([pb @ u, pb @ v])
            q0, q1 = clip_segments_to_convex_poly(p0, p1, poly_pts, poly_normals)
            for k in range(len(q0)):
                odraw.line(
                    [
                        (cx_px + q0[k, 0] * PX_PER_CM, cy_px - q0[k, 1] * PX_PER_CM),
                        (cx_px + q1[k, 0] * PX_PER_CM, cy_px - q1[k, 1] * PX_PER_CM),
                    ],
                    fill=BORDER_COLOR_2D,
                    width=3,
                )

        # Find countries inside this piece for labels & summary
        panel_countries = []
        placed_boxes = []
        # Reserve center box for piece badge
        badge_box = (cx_px - 90, cy_px - 52, cx_px + 90, cy_px + 52)
        placed_boxes.append(badge_box)

        for cl in country_labels:
            dot_n = float(np.dot(cl["xyz"], n))
            if dot_n < 0.72:
                continue
            Q = cl["xyz"] * (d / dot_n) - f["center"]
            lx, ly = float(np.dot(Q, u)), float(np.dot(Q, v))
            # Check strict interior (at least 2.2 cm inside all edges)
            dists = [(lx - poly_pts[i, 0]) * poly_normals[i, 0] + (ly - poly_pts[i, 1]) * poly_normals[i, 1] for i in range(len(poly_pts))]
            if min(dists) > 0.0:
                panel_countries.append(cl["name"])
            if min(dists) > 2.8 and len(placed_boxes) < 16:
                px_l = cx_px + lx * PX_PER_CM
                py_l = cy_px - ly * PX_PER_CM
                bbox = odraw.textbbox((0, 0), cl["name"], font=font_country)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                box = (px_l - tw / 2 - 6, py_l - th / 2 - 4, px_l + tw / 2 + 6, py_l + th / 2 + 4)
                overlap = any(
                    not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3])
                    for b in placed_boxes
                )
                if not overlap:
                    placed_boxes.append(box)
                    # Draw crisp white-haloed dark text
                    for ox, oy in [(-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)]:
                        odraw.text((px_l - tw / 2 + ox, py_l - th / 2 + oy), cl["name"], font=font_country, fill=(255, 255, 255, 215))
                    odraw.text((px_l - tw / 2, py_l - th / 2), cl["name"], font=font_country, fill=(15, 28, 22, 245))

        img = Image.alpha_composite(img, overlay).convert("RGB")
        draw = ImageDraw.Draw(img)

        # Draw crisp black cut outline + slight bleed tick marks at corners
        poly_tuple = [(float(x), float(y)) for x, y in poly_px]
        draw.polygon(poly_tuple, outline=(15, 23, 42))
        for k in range(len(poly_tuple)):
            pA = poly_tuple[k]
            pB = poly_tuple[(k + 1) % len(poly_tuple)]
            draw.line([pA, pB], fill=(15, 23, 42), width=5)

        # Draw center piece number badge
        badge_r = 58
        draw.rounded_rectangle(
            [cx_px - 78, cy_px - 42, cx_px + 78, cy_px + 42],
            radius=22,
            fill=(15, 23, 42),
            outline=(255, 255, 255),
            width=4,
        )
        num_txt = f"#{fid:02d}"
        nb = draw.textbbox((0, 0), num_txt, font=font_badge)
        draw.text(
            (cx_px - (nb[2] - nb[0]) / 2, cy_px - (nb[3] - nb[1]) / 2 - 5),
            num_txt,
            font=font_badge,
            fill=(255, 255, 255),
        )

        # Edge connection labels (rotated parallel to each edge, outside the cut line)
        for edge_info in f["edges"]:
            k = edge_info["edge_idx"]
            pA = poly_px[k]
            pB = poly_px[(k + 1) % len(poly_px)]
            mid = 0.5 * (pA + pB)
            vec = pB - pA
            edge_len = np.linalg.norm(vec)
            t_dir = vec / edge_len
            # Outward normal in screen coords
            out_n = np.array([t_dir[1], -t_dir[0]])
            if np.dot(out_n, mid - np.array([cx_px, cy_px])) < 0:
                out_n = -out_n

            nb_id = edge_info["neighbor_id"]
            nb_type = "Pent" if edge_info["neighbor_type"] == "pent" else "Hex"
            ang_deg = edge_info["dihedral_deg"]
            label_1 = f"→ #{nb_id:02d} ({nb_type} · {ang_deg}°)"
            label_2 = f"{SIDE_CM:.1f} cm"

            # Render rotated text pill onto temporary RGBA image
            tmp = Image.new("RGBA", (420, 76), (0, 0, 0, 0))
            td = ImageDraw.Draw(tmp)
            b1 = td.textbbox((0, 0), label_1, font=font_edge)
            b2 = td.textbbox((0, 0), label_2, font=font_edge_sm)
            td.text(((420 - (b1[2] - b1[0])) / 2, 4), label_1, font=font_edge, fill=(15, 23, 42, 255))
            td.text(((420 - (b2[2] - b2[0])) / 2, 38), label_2, font=font_edge_sm, fill=(100, 116, 139, 255))

            # Compute rotation angle so text is always right-side-up
            screen_ang = -math.degrees(math.atan2(t_dir[1], t_dir[0]))
            if screen_ang > 90:
                screen_ang -= 180
            elif screen_ang < -90:
                screen_ang += 180
            rot_tmp = tmp.rotate(screen_ang, resample=Image.BICUBIC, expand=True)

            anchor = mid + out_n * 54.0
            paste_x = int(anchor[0] - rot_tmp.width / 2)
            paste_y = int(anchor[1] - rot_tmp.height / 2)
            img.paste(rot_tmp, (paste_x, paste_y), rot_tmp)

        # Header banner
        shape_name = "PENTAGON" if ftype == "pent" else "HEXAGON"
        badge_col = (217, 119, 6) if ftype == "pent" else (37, 99, 235)
        draw.rectangle([0, 0, PIECE_W, 185], fill=(248, 250, 252))
        draw.line([(0, 185), (PIECE_W, 185)], fill=(203, 213, 225), width=3)
        draw.rounded_rectangle([42, 32, 220, 112], radius=16, fill=badge_col)
        nb = draw.textbbox((0, 0), num_txt, font=font_title)
        draw.text((131 - (nb[2] - nb[0]) / 2, 46), num_txt, font=font_title, fill=(255, 255, 255))

        draw.text((248, 34), f"PIECE #{fid:02d} — {shape_name}", font=font_title, fill=(15, 23, 42))
        if fid == 1:
            center_txt = "Center: 90.0°N (North Pole)"
            region_txt = "Arctic Ocean, Greenland, Northern Canada, Russia, Svalbard"
        elif fid == 32:
            center_txt = "Center: 90.0°S (South Pole)"
            region_txt = "Antarctica (Bottom Mounting Hatch)"
        else:
            lat_str = f"{abs(f['lat']):.1f}°{'N' if f['lat'] >= 0 else 'S'}"
            lon_str = f"{abs(f['lon']):.1f}°{'E' if f['lon'] >= 0 else 'W'}"
            center_txt = f"Center: {lat_str}, {lon_str}"
            region_txt = ", ".join(panel_countries[:5]) if panel_countries else "Open Ocean"
        draw.text((248, 92), f"{f['band_label']}   |   {center_txt}", font=font_sub, fill=(71, 85, 105))
        draw.text((248, 130), f"Key regions: {region_txt}", font=font_sub, fill=(30, 64, 175))

        phi_g = (1.0 + math.sqrt(5.0)) / 2.0
        a_m = SIDE_CM / 100.0
        if ftype == "pent":
            pw_cm = phi_g * SIDE_CM
            ph_cm = math.sqrt(5.0 + 2.0 * math.sqrt(5.0)) / 2.0 * SIDE_CM
            area_p = 0.25 * math.sqrt(5.0 * (5.0 + 2.0 * math.sqrt(5.0))) * a_m**2
            dim_str = f"Side: {SIDE_CM:.1f} cm  |  Width: {pw_cm:.1f} cm  |  Height: {ph_cm:.1f} cm  |  Area: {area_p:.3f} m²"
        else:
            hf_cm = math.sqrt(3.0) * SIDE_CM
            hc_cm = 2.0 * SIDE_CM
            area_h = 1.5 * math.sqrt(3.0) * a_m**2
            dim_str = f"Side: {SIDE_CM:.1f} cm  |  Flat: {hf_cm:.1f} cm  |  Corner: {hc_cm:.1f} cm  |  Area: {area_h:.3f} m²"

        # Footer with exact scale bar + North arrow
        draw.rectangle([0, PIECE_H - 135, PIECE_W, PIECE_H], fill=(248, 250, 252))
        draw.line([(0, PIECE_H - 135), (PIECE_W, PIECE_H - 135)], fill=(203, 213, 225), width=3)

        # 1-edge exact scale bar
        sb_x0, sb_y = 60, PIECE_H - 72
        sb_len = int(round(SIDE_CM * PX_PER_CM))
        draw.rectangle([sb_x0, sb_y, sb_x0 + sb_len, sb_y + 16], fill=(15, 23, 42))
        marks = sorted(set([0, 10, 20, round(SIDE_CM, 1)]))
        for cm_mark in marks:
            if cm_mark > SIDE_CM + 0.01:
                continue
            mx = sb_x0 + int(round(cm_mark * PX_PER_CM))
            draw.line([(mx, sb_y - 8), (mx, sb_y + 24)], fill=(15, 23, 42), width=3)
            lbl_m = f"{int(cm_mark)}" if float(cm_mark).is_integer() else f"{cm_mark:.1f}"
            draw.text((mx - 12, sb_y + 26), lbl_m, font=font_edge_sm, fill=(51, 65, 85))
        dpi_1to1 = PX_PER_CM * 2.54
        draw.text((sb_x0, sb_y - 36), f"Exact {SIDE_CM:.1f} cm Scale Bar ({PX_PER_CM:.1f} px/cm · Print at {dpi_1to1:.1f} DPI for 1:1)", font=font_footer, fill=(15, 23, 42))

        draw.text((790, PIECE_H - 108), dim_str, font=font_footer, fill=(15, 23, 42))
        orient_note = (
            "Orientation: Bottom Edge = #02 (Europe +10°E)"
            if fid == 1
            else ("Orientation: Top = +10°E (Africa) · Bottom Hatch / Pole Mount" if fid == 32 else "Orientation: True North is UP ↑")
        )
        draw.text((790, PIECE_H - 68), orient_note, font=font_footer, fill=(71, 85, 105))

        # Compass arrow on bottom-right
        if fid not in (1, 32):
            nx, ny = PIECE_W - 85, PIECE_H - 42
            draw.polygon([(nx, ny - 58), (nx - 14, ny - 26), (nx, ny - 34), (nx + 14, ny - 26)], fill=(15, 23, 42))
            draw.line([(nx, ny - 32), (nx, ny)], fill=(15, 23, 42), width=4)
            draw.text((nx - 10, ny - 86), "N", font=font_edge, fill=(15, 23, 42))

        img.save(fpath, optimize=True)

        # Save thumbnail for 32-piece contact sheet
        thumbnails.append((fid, ftype, img.resize((300, 330), Image.LANCZOS)))
        piece_summaries.append(
            {
                "id": fid,
                "file": f"pieces/{fname}",
                "type": "Pentagon" if ftype == "pent" else "Hexagon",
                "band": f["band_label"],
                "lat": round(f["lat"], 1),
                "lon": round(f["lon"], 1),
                "regions": region_txt,
                "neighbors": [e["neighbor_id"] for e in f["edges"]],
            }
        )

    # Build 8x4 overview sheet of all 32 pieces
    cols, rows = 8, 4
    tw, th = 300, 330
    pad = 16
    sheet_w = cols * tw + (cols + 1) * pad
    sheet_h = rows * th + (rows + 1) * pad + 90
    sheet = Image.new("RGB", (sheet_w, sheet_h), (241, 245, 249))
    sdraw = ImageDraw.Draw(sheet)
    d_outer_m = 2.0 * max(np.linalg.norm(f["pts"][0]) for f in faces) / 100.0
    sdraw.text(
        (pad, 24),
        f"ALL 32 NUMBERED EARTH PANELS — {SIDE_CM:.1f} cm Side Length (12 Pentagons + 20 Hexagons · Ø {d_outer_m:.2f} m)",
        font=load_font(34, bold=True),
        fill=(15, 23, 42),
    )
    for idx, (fid, ftype, thumb) in enumerate(thumbnails):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tw + pad)
        y0 = 90 + pad + r * (th + pad)
        sheet.paste(thumb, (x0, y0))
        sdraw.rectangle([x0, y0, x0 + tw, y0 + th], outline=(148, 163, 184), width=2)

    overview_path = os.path.join(OUT_DIR, "earth_all_32_pieces_overview.png")
    sheet.save(overview_path, optimize=True)
    print(f"Saved 32 piece PNGs + overview sheet: {overview_path}")
    return piece_summaries


# =============================================================================
# 5. HIGH-RES 3D RAY-CASTED SCREENSHOTS OF THE FINAL NUMBERED EARTH SPHERE
# =============================================================================
def render_3d_view(faces, tex_rgb, border_polylines_3d, cam_lon_deg, cam_lat_deg, size=1400, show_caption=None):
    """Exact ray-traced 3D truncated icosahedron with real Earth texture, vector borders, and piece numbers."""
    # Camera position looking at origin (0, 0, 0), scaled proportionally to SIDE_CM
    cam_dist = 275.0 * (SIDE_CM / 33.0)
    cam_dir = lonlat_to_xyz([cam_lon_deg], [cam_lat_deg])[0]
    cam_pos = cam_dir * cam_dist

    forward = -cam_dir
    world_up = np.array([0.0, 0.0, 1.0]) if abs(cam_dir[2]) < 0.98 else np.array([1.0, 0.0, 0.0])
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)

    fov_tan = math.tan(math.radians(20.5))  # telephoto studio framing, zero distortion

    # Build camera rays
    lin = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    px, py = np.meshgrid(lin, -lin)

    # Space background with subtle radial halo & crisp stars
    r2 = px * px + py * py
    bg = np.zeros((size, size, 3), dtype=np.float32)
    halo = np.exp(-r2 * 1.4)
    bg[:, :, 0] = 6 + 14 * halo
    bg[:, :, 1] = 11 + 26 * halo
    bg[:, :, 2] = 24 + 54 * halo

    # Deterministic starfield
    rng = np.random.default_rng(int(abs(cam_lon_deg * 100 + cam_lat_deg * 10)) + 42)
    n_stars = int(size * 0.28)
    sx = rng.integers(0, size, n_stars)
    sy = rng.integers(0, size, n_stars)
    sb = rng.uniform(130, 255, n_stars)
    for k in range(n_stars):
        bg[sy[k], sx[k]] = np.minimum(255, bg[sy[k], sx[k]] + sb[k])

    # Bounding circle culling (radius ~82 cm at distance 275 cm -> tan <= 0.34)
    ray_mask = r2 <= (0.94 * 0.94)
    iy, ix = np.where(ray_mask)

    dirs = (
        forward[None, :]
        + (px[iy, ix, None] * fov_tan) * right[None, :]
        + (py[iy, ix, None] * fov_tan) * up[None, :]
    ).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    O = cam_pos.astype(np.float32)
    t_enter = np.full(len(iy), -1e9, dtype=np.float32)
    t_exit = np.full(len(iy), 1e9, dtype=np.float32)
    hit_face = np.full(len(iy), -1, dtype=np.int32)

    normals = np.array([f["normal"] for f in faces], dtype=np.float32)
    ds = np.array([f["d"] for f in faces], dtype=np.float32)

    for fi in range(len(faces)):
        n = normals[fi]
        d = ds[fi]
        denom = dirs @ n
        numer = d - float(np.dot(O, n))

        entering = denom < -1e-7
        exiting = denom > 1e-7

        safe_den = np.where(np.abs(denom) > 1e-7, denom, 1.0)
        t = numer / safe_den

        better_enter = entering & (t > t_enter)
        t_enter = np.where(better_enter, t, t_enter)
        hit_face = np.where(better_enter, fi, hit_face)

        t_exit = np.where(exiting, np.minimum(t_exit, t), t_exit)

    hit = (t_enter <= t_exit) & (t_exit > 0) & (hit_face >= 0)
    h_idx = np.where(hit)[0]
    h_iy = iy[h_idx]
    h_ix = ix[h_idx]
    h_face = hit_face[h_idx]
    P = O[None, :] + t_enter[h_idx, None] * dirs[h_idx]  # (H, 3)

    # Sample Earth texture at gnomonic unit sphere point P / ||P||
    P_unit = P / np.linalg.norm(P, axis=1, keepdims=True)
    base_rgb = sample_texture(tex_rgb, P_unit).astype(np.float32)

    # Compute exact distance to nearest neighboring face plane -> wooden seam lines!
    # For hit point P on face h_face, slack to every other plane j is d_j - P.n_j
    slacks = ds[None, :] - (P @ normals.T)  # (H, 32)
    slacks[np.arange(len(h_idx)), h_face] = 1e9
    min_slack = np.min(slacks, axis=1)  # cm perpendicular to neighbor plane
    # Edge bevel dark seam
    seam = np.clip(min_slack / 0.52, 0.0, 1.0)

    # Subtle lighting (UFO spotlight from upper-left + soft fill so all faces are clear)
    light_main = np.array(
        forward * -0.55 + (-right) * 0.55 + up * 0.62, dtype=np.float32
    )
    light_main /= np.linalg.norm(light_main)
    light_fill = np.array(
        forward * -0.7 + right * 0.6 - up * 0.35, dtype=np.float32
    )
    light_fill /= np.linalg.norm(light_fill)

    fn = normals[h_face]
    diff1 = np.maximum(0.0, np.sum(fn * light_main[None, :], axis=1))
    diff2 = np.maximum(0.0, np.sum(fn * light_fill[None, :], axis=1))
    # Subtle smooth spherical normal blend so facets stay crisp yet natural
    diff_s = np.maximum(0.0, np.sum(P_unit * light_main[None, :], axis=1))
    shade = 0.30 + 0.58 * (0.75 * diff1 + 0.25 * diff_s) + 0.20 * diff2
    shade = np.clip(shade, 0.25, 1.08)

    # Apply seam darkening (crisp wooden panel edges)
    seam_factor = 0.28 + 0.72 * seam
    shaded_rgb = base_rgb * shade[:, None] * seam_factor[:, None]

    # Subtle blue atmospheric rim glow near silhouette
    view_dot = np.maximum(0.0, np.sum(P_unit * cam_dir[None, :], axis=1))
    rim = (1.0 - view_dot) ** 3.2
    shaded_rgb += rim[:, None] * np.array([50.0, 130.0, 235.0], dtype=np.float32) * 0.55

    bg[h_iy, h_ix] = np.clip(shaded_rgb, 0, 255)
    img = Image.fromarray(bg.astype(np.uint8), mode="RGB").convert("RGBA")

    # Project crisp vector coastlines & country borders onto the exact 3D polyhedron surface!
    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    def project_3d_pts(pts_3d):
        rel = pts_3d - cam_pos[None, :]
        z = rel @ forward
        x = (rel @ right) / (z * fov_tan)
        y = (rel @ up) / (z * fov_tan)
        sx_ = (x + 1.0) * 0.5 * (size - 1)
        sy_ = (1.0 - y) * 0.5 * (size - 1)
        return sx_, sy_, z

    # Map each border point onto the exact truncated icosahedron face surface:
    # For unit vector u, face i satisfies u.n_i / d_i is MAXIMIZED!
    inv_normals = normals / ds[:, None]  # (32, 3)

    visible_face_ids = []
    for fi, f in enumerate(faces):
        # Check if face normal faces the camera
        if np.dot(f["center"] - cam_pos, f["normal"]) < 0:
            visible_face_ids.append(f["id"])

    # Draw crisp vector country borders on visible faces
    for pl in border_polylines_3d:
        # Quick visibility check
        if np.max(pl @ cam_dir) < -0.15:
            continue
        # Find exact polyhedron surface point for each vertex of polyline
        scores = pl @ inv_normals.T  # (N, 32)
        f_idx = np.argmax(scores, axis=1)
        max_score = scores[np.arange(len(pl)), f_idx]
        surf_pts = pl / max_score[:, None]  # lies EXACTLY on the flat face!

        # Check front-facing relative to camera
        front = np.sum((surf_pts - cam_pos[None, :]) * normals[f_idx], axis=1) < -2.0
        sx_, sy_, _ = project_3d_pts(surf_pts)

        # Draw consecutive visible segments
        for k in range(len(pl) - 1):
            if front[k] and front[k + 1]:
                # Avoid stray long jumps
                if abs(sx_[k + 1] - sx_[k]) + abs(sy_[k + 1] - sy_[k]) < size * 0.15:
                    odraw.line(
                        [(float(sx_[k]), float(sy_[k])), (float(sx_[k + 1]), float(sy_[k + 1]))],
                        fill=(12, 24, 22, 200),
                        width=max(1, size // 750),
                    )

    # Draw subtle crisp white/gold panel outline highlights & clear #01-#32 badges on every visible face!
    font_num = load_font(max(18, int(size * 0.021)), bold=True)
    for fi, f in enumerate(faces):
        facing = float(np.dot(f["normal"], cam_dir))
        if np.dot(f["center"] - cam_pos, f["normal"]) >= -12.0:
            continue
        # Project face center (slightly lifted along normal so it sits cleanly on face)
        c3 = f["center"] + f["normal"] * 0.2
        cx_s, cy_s, _ = project_3d_pts(c3[None, :])
        cx_p, cy_p = float(cx_s[0]), float(cy_s[0])

        # Scale badge slightly with foreshortening (keep badges cleanly inside limb panels)
        if facing < 0.28:
            continue
        alpha = int(min(245, max(120, facing * 300)))
        pill_w = max(28, int(size * 0.025))
        pill_h = max(16, int(size * 0.015))
        badge_bg = (217, 119, 6, alpha) if f["type"] == "pent" else (15, 23, 42, alpha)
        odraw.rounded_rectangle(
            [cx_p - pill_w, cy_p - pill_h, cx_p + pill_w, cy_p + pill_h],
            radius=max(6, pill_h // 2),
            fill=badge_bg,
            outline=(255, 255, 255, alpha),
            width=max(1, size // 700),
        )
        txt = f"#{f['id']:02d}"
        tb = odraw.textbbox((0, 0), txt, font=font_num)
        odraw.text(
            (cx_p - (tb[2] - tb[0]) / 2, cy_p - (tb[3] - tb[1]) / 2 - 2),
            txt,
            font=font_num,
            fill=(255, 255, 255, alpha),
        )

    final_img = Image.alpha_composite(img, overlay).convert("RGB")
    if show_caption:
        fdraw = ImageDraw.Draw(final_img)
        f_cap = load_font(max(22, size // 42), bold=True)
        f_sub = load_font(max(16, size // 62), bold=False)
        fdraw.text((34, 28), show_caption[0], font=f_cap, fill=(241, 245, 249))
        if len(show_caption) > 1:
            fdraw.text((34, 28 + max(30, size // 34)), show_caption[1], font=f_sub, fill=(148, 163, 184))

    return final_img, visible_face_ids


def render_all_3d_screenshots(faces, tex_rgb, border_polylines_3d):
    print("Rendering 3D hero screenshot...")
    d_outer_m = 2.0 * max(np.linalg.norm(f["pts"][0]) for f in faces) / 100.0
    d_flat_m = 2.0 * min(f["d"] for f in faces) / 100.0
    a_m = SIDE_CM / 100.0
    net_m2 = (12 * 0.25 * math.sqrt(5 * (5 + 2 * math.sqrt(5))) + 20 * 1.5 * math.sqrt(3)) * a_m**2
    gross_m2 = net_m2 * 1.20
    hero, _ = render_3d_view(
        faces,
        tex_rgb,
        border_polylines_3d,
        cam_lon_deg=12.0,
        cam_lat_deg=24.0,
        size=1800,
        show_caption=(
            f"FINAL EARTH SPHERE — {SIDE_CM:.1f} cm Fixed-Side Truncated Icosahedron",
            f"Ø {d_outer_m:.2f} m outer ({d_flat_m:.2f} m flat) · 12 Pentagons (orange badges) + 20 Hexagons (navy badges) · {net_m2:.2f} m² net wood ({gross_m2:.2f} m² w/ +20% waste)",
        ),
    )
    hero_path = os.path.join(OUT_DIR, "earth_3d_final_sphere.png")
    hero.save(hero_path, optimize=True)
    print(f"Saved hero 3D screenshot: {hero_path}")

    print("Rendering 4-angle 3D showcase...")
    views_spec = [
        (12.0, 26.0, ("VIEW 1 — Europe, Africa & North Pole", "Center: +26°N, +12°E")),
        (-82.0, 16.0, ("VIEW 2 — Americas & Atlantic/Pacific", "Center: +16°N, -82°W")),
        (100.0, 10.0, ("VIEW 3 — Asia, India & Australia", "Center: +10°N, +100°E")),
        (-135.0, -58.0, ("VIEW 4 — South Pole Hatch (#32) & Southern Ocean", "Center: -58°S, -135°W")),
    ]
    v_imgs = []
    seen = set()
    for lon, lat, cap in views_spec:
        im, vis = render_3d_view(faces, tex_rgb, border_polylines_3d, lon, lat, size=1150, show_caption=cap)
        v_imgs.append(im)
        seen.update(vis)
    print(f"4-angle 3D showcase covers {len(seen)}/32 panels: missing={sorted(set(range(1,33)) - seen)}")

    grid = Image.new("RGB", (2300, 2300), (6, 11, 24))
    grid.paste(v_imgs[0], (0, 0))
    grid.paste(v_imgs[1], (1150, 0))
    grid.paste(v_imgs[2], (0, 1150))
    grid.paste(v_imgs[3], (1150, 1150))
    gdraw = ImageDraw.Draw(grid)
    gdraw.line([(1150, 0), (1150, 2300)], fill=(51, 65, 85), width=4)
    gdraw.line([(0, 1150), (2300, 1150)], fill=(51, 65, 85), width=4)
    views_path = os.path.join(OUT_DIR, "earth_3d_4views.png")
    grid.save(views_path, optimize=True)
    print(f"Saved 4-angle 3D showcase: {views_path}")


# =============================================================================
# 6. EXPORT COMPACT PER-FACE DATA FOR INTERACTIVE 3D HTML VIEWER
# =============================================================================
def clip_polygon_2d(poly, poly_pts, poly_normals):
    """Sutherland-Hodgman clipping of 2D polygon against convex half-planes."""
    pts = list(poly)
    for i in range(len(poly_pts)):
        if not pts:
            return []
        p_ref = poly_pts[i]
        n = poly_normals[i]
        out = []
        n_pts = len(pts)
        for k in range(n_pts):
            a = pts[k]
            b = pts[(k + 1) % n_pts]
            da = (a[0] - p_ref[0]) * n[0] + (a[1] - p_ref[1]) * n[1]
            db = (b[0] - p_ref[0]) * n[0] + (b[1] - p_ref[1]) * n[1]
            if da >= 0:
                out.append(a)
                if db < 0:
                    t = da / (da - db)
                    out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            elif db >= 0:
                t = da / (da - db)
                out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
        pts = out
    return pts


def clip_ring_3d_hemisphere(xyz, n, min_dot=0.25):
    """Clip a closed 3D polygon ring to half-space p . n >= min_dot."""
    pts = xyz
    dots = pts @ n
    if np.all(dots >= min_dot):
        return pts
    if np.all(dots < min_dot):
        return None
    out = []
    m = len(pts)
    for k in range(m):
        a, da = pts[k], dots[k] - min_dot
        b, db = pts[(k + 1) % m], dots[(k + 1) % m] - min_dot
        if da >= 0:
            out.append(a)
            if db < 0:
                t = da / (da - db)
                p = a + t * (b - a)
                out.append(p / np.linalg.norm(p))
        elif db >= 0:
            t = da / (da - db)
            p = a + t * (b - a)
            out.append(p / np.linalg.norm(p))
    return np.asarray(out, dtype=np.float64) if len(out) >= 3 else None


def export_viewer_data(faces, piece_summaries):
    print("Exporting compact per-face 3D viewer data (real 110m countries + borders)...")
    with open(DATA_110M, "r", encoding="utf-8") as f:
        gj = json.load(f)

    max_r = max(np.linalg.norm(f["pts"][0]) for f in faces)

    country_rings = []
    for feat in gj["features"]:
        props = feat["properties"]
        name = props.get("NAME") or ""
        mc = int(props.get("MAPCOLOR7") or 1)
        is_ice = 1 if name in ("Antarctica", "Greenland") else 0
        geom = feat["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for poly in polys:
            ring = poly[0]
            if len(ring) < 3:
                continue
            arr = np.asarray(ring, dtype=np.float64)
            if name == "Antarctica":
                # Drop artificial equirectangular pole closure points at lat < -88.5
                arr = arr[arr[:, 1] > -88.5]
                if len(arr) < 3:
                    continue
            xyz = lonlat_to_xyz(arr[:, 0], arr[:, 1])
            country_rings.append((is_ice, mc, xyz))

    faces_out = []
    for f, summ in zip(faces, piece_summaries):
        n = f["normal"]
        d = f["d"]
        u = f["u_axis"]
        v = f["v_axis"]
        poly_pts, poly_normals = build_halfplanes(f["pts_2d"])

        face_land = []
        for is_ice, mc, xyz in country_rings:
            if np.max(xyz @ n) < 0.60:
                continue
            clipped_3d = clip_ring_3d_hemisphere(xyz, n, min_dot=0.25)
            if clipped_3d is None:
                continue
            dots = clipped_3d @ n
            Q = clipped_3d * (d / dots[:, None]) - f["center"]
            pts2 = np.column_stack([Q @ u, Q @ v])
            clipped = clip_polygon_2d([(float(p[0]), float(p[1])) for p in pts2], poly_pts, poly_normals)
            if len(clipped) >= 3:
                c_arr = np.asarray(clipped, dtype=np.float64)
                keep = [0]
                for idx_c in range(1, len(c_arr)):
                    if np.hypot(c_arr[idx_c, 0] - c_arr[keep[-1], 0], c_arr[idx_c, 1] - c_arr[keep[-1], 1]) >= 0.40:
                        keep.append(idx_c)
                if len(keep) >= 3:
                    c_sub = c_arr[keep]
                    p3 = (f["center"] + c_sub[:, 0:1] * u + c_sub[:, 1:2] * v) / max_r
                    face_land.append([is_ice, mc, np.round(p3, 3).tolist()])

        faces_out.append(
            {
                "id": f["id"],
                "type": f["type"],
                "band": f["band"],
                "band_label": f["band_label"],
                "regions": summ["regions"],
                "neighbors": [e["neighbor_id"] for e in f["edges"]],
                "normal": np.round(f["normal"], 4).tolist(),
                "center": np.round(f["center"] / max_r, 4).tolist(),
                "pts": np.round(f["pts"] / max_r, 4).tolist(),
                "land": face_land,
            }
        )

    manifest = {
        "side_cm": SIDE_CM,
        "outer_diameter_m": round(2 * max_r / 100.0, 3),
        "flat_diameter_m": round(2 * min(f["d"] for f in faces) / 100.0, 3),
        "pieces": piece_summaries,
    }
    with open(os.path.join(OUT_DIR, "model_manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2, ensure_ascii=False)

    viewer_data = {"faces": faces_out}
    vd_path = os.path.join(OUT_DIR, "data", "viewer_earth_data.json")
    with open(vd_path, "w", encoding="utf-8") as vf:
        json.dump(viewer_data, vf, separators=(",", ":"))

    # Also build standalone offline interactive HTML viewer (zero external CDNs!)
    compact = {"side_cm": SIDE_CM, "d_outer_m": round(2 * max_r / 100.0, 2), "faces": []}
    for face in faces_out:
        cland = []
        for is_ice, mc, pts in face["land"]:
            if len(pts) < 3:
                continue
            keep = [pts[0]]
            for p in pts[1:]:
                if math.dist(p, keep[-1]) >= 0.035:
                    keep.append(p)
            if len(keep) >= 3:
                flat = [int(round(c * 100)) for p in keep for c in p]
                cland.append([is_ice, mc, flat])
        compact["faces"].append({
            "id": face["id"],
            "t": 0 if face["type"] == "pent" else 1,
            "b": face["band"],
            "r": face["regions"],
            "nb": face["neighbors"],
            "n": [round(x, 3) for x in face["normal"]],
            "c": [round(x, 3) for x in face["center"]],
            "p": [int(round(c * 1000)) for pt in face["pts"] for c in pt],
            "l": cland,
        })
    write_standalone_viewer(compact, os.path.join(OUT_DIR, "earth_3d_viewer.html"))
    print(f"Exported viewer_earth_data.json ({os.path.getsize(vd_path) // 1024} KB), earth_3d_viewer.html, and model_manifest.json.")


def write_standalone_viewer(compact_data, out_html_path):
    data_json = json.dumps(compact_data, separators=(",", ":"))
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Stand Tison 27 — 3D Earth Sphere ({compact_data['side_cm']:.1f} cm · Ø {compact_data['d_outer_m']:.2f} m)</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: #070d1a; color: #e2e8f0; display: flex; flex-direction: column; height: 100vh; overflow: hidden; }}
  header {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; padding: 12px 18px; background: #0f172a; border-bottom: 1px solid #1e293b; font-size: 13px; }}
  .title {{ font-weight: 700; font-size: 15px; color: #f8fafc; }}
  .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 12px; }}
  button {{ background: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 6px; padding: 5px 11px; font-size: 12px; cursor: pointer; }}
  button:hover {{ background: #334155; }}
  main {{ flex: 1; position: relative; min-height: 0; }}
  canvas {{ width: 100%; height: 100%; display: block; cursor: grab; touch-action: none; }}
  canvas:active {{ cursor: grabbing; }}
  footer {{ padding: 10px 18px; background: #0f172a; border-top: 1px solid #1e293b; font-size: 13px; color: #94a3b8; display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; }}
  .hl {{ color: #f8fafc; font-weight: 600; }}
  .badge {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }}
</style>
</head>
<body>
<header>
  <div class="title">Earth Sphere 3D — {compact_data['side_cm']:.1f} cm side · Ø {compact_data['d_outer_m']:.2f} m (32 pieces)</div>
  <div class="controls">
    <label style="display:flex;align-items:center;gap:8px;color:#94a3b8;">
      Assembly
      <input id="stage" type="range" min="1" max="8" value="8" style="accent-color:#3b82f6;width:120px;" />
      <span id="stageLabel" style="color:#f8fafc;font-family:monospace;">32/32</span>
    </label>
    <button id="numBtn" type="button">Numbers: On</button>
    <button id="spinBtn" type="button">Pause</button>
  </div>
</header>
<main><canvas id="c"></canvas></main>
<footer>
  <div id="infoBar">Click any piece (#01–#32) to inspect its shape, regions, and edge neighbors.</div>
  <div><span class="badge" style="background:#d97706;"></span>12 Pentagons &nbsp;&nbsp;<span class="badge" style="background:#0f172a;border:1px solid #fff;"></span>20 Hexagons · Drag to rotate</div>
</footer>
<script>
const DATA = {data_json};
const faces = DATA.faces.map(f => {{
  const pts = [];
  for (let i = 0; i < f.p.length; i += 3) pts.push([f.p[i]/1000, f.p[i+1]/1000, f.p[i+2]/1000]);
  const land = f.l.map(([ice, mc, flat]) => {{
    const lp = [];
    for (let i = 0; i < flat.length; i += 3) lp.push([flat[i]/100, flat[i+1]/100, flat[i+2]/100]);
    return {{ ice, mc, pts: lp }};
  }});
  return {{ id: f.id, type: f.t===0?'Pentagon':'Hexagon', isPent: f.t===0, stage: 9-f.b, regions: f.r, neighbors: f.nb, normal: f.n, center: f.c, pts, land }};
}});
const PALETTE = {{ 1:[106,160,88], 2:[132,176,98], 3:[88,146,84], 4:[148,180,108], 5:[112,164,104], 6:[138,168,92], 7:[98,154,96] }};
const canvas = document.getElementById('c'), ctx = canvas.getContext('2d');
const stageInput = document.getElementById('stage'), stageLabel = document.getElementById('stageLabel');
const numBtn = document.getElementById('numBtn'), spinBtn = document.getElementById('spinBtn'), infoBar = document.getElementById('infoBar');
let camLon = 10*Math.PI/180, camLat = 24*Math.PI/180, spinning = true, showNumbers = true, maxStage = 8, selectedId = 2, lastFront = [];
function updateInfo(f) {{
  if (!f) return;
  const nbs = f.neighbors.map(n => `#${{String(n).padStart(2,'0')}}`).join(', ');
  infoBar.innerHTML = `<span class="hl">#${{String(f.id).padStart(2,'0')}} (${{f.type}})</span> · ${{f.regions}} · <span class="hl">Edges → ${{nbs}}</span>`;
}}
updateInfo(faces.find(f => f.id === selectedId));
const counts = [0,1,6,11,16,21,26,31,32];
stageInput.addEventListener('input', () => {{ maxStage = +stageInput.value; stageLabel.textContent = `${{counts[maxStage]}}/32`; }});
numBtn.addEventListener('click', () => {{ showNumbers = !showNumbers; numBtn.textContent = showNumbers ? 'Numbers: On' : 'Numbers: Off'; }});
spinBtn.addEventListener('click', () => {{ spinning = !spinning; spinBtn.textContent = spinning ? 'Pause' : 'Rotate'; }});
let drag = false, moved = false, lx = 0, ly = 0;
canvas.addEventListener('pointerdown', e => {{ drag = true; moved = false; lx = e.clientX; ly = e.clientY; canvas.setPointerCapture(e.pointerId); }});
canvas.addEventListener('pointermove', e => {{
  if (!drag) return;
  const dx = e.clientX - lx, dy = e.clientY - ly;
  if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
  camLon -= dx * 0.008;
  camLat = Math.max(-1.45, Math.min(1.45, camLat + dy * 0.008));
  lx = e.clientX; ly = e.clientY;
}});
canvas.addEventListener('pointerup', e => {{
  drag = false;
  if (!moved) {{
    const r = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    const mx = (e.clientX - r.left)*dpr, my = (e.clientY - r.top)*dpr;
    for (let i = lastFront.length - 1; i >= 0; i--) {{
      if (pip(mx, my, lastFront[i].sp)) {{ selectedId = lastFront[i].f.id; updateInfo(lastFront[i].f); break; }}
    }}
  }}
}});
function pip(x, y, pts) {{
  let ins = false;
  for (let i=0, j=pts.length-1; i<pts.length; j=i++) {{
    const xi=pts[i][0], yi=pts[i][1], xj=pts[j][0], yj=pts[j][1];
    if (((yi>y)!==(yj>y)) && (x < (xj-xi)*(y-yi)/(yj-yi)+xi)) ins = !ins;
  }}
  return ins;
}}
function proj(p, w, h, s, cL, sL, cA, sA) {{
  const x1 = p[0]*cL + p[1]*sL, y1 = -p[0]*sL + p[1]*cL, z1 = p[2];
  const d = x1*cA + z1*sA, u = -x1*sA + z1*cA;
  const k = 3.6 / (3.6 - d);
  return [w/2 + y1*s*k, h/2 - u*s*k, d];
}}
function rv(v, cL, sL, cA, sA) {{
  const x1 = v[0]*cL + v[1]*sL, y1 = -v[0]*sL + v[1]*cL, z1 = v[2];
  return [x1*cA + z1*sA, y1, -x1*sA + z1*cA];
}}
function sh(rgb, k) {{ return `rgb(${{Math.min(255,Math.round(rgb[0]*k))}},${{Math.min(255,Math.round(rgb[1]*k))}},${{Math.min(255,Math.round(rgb[2]*k))}})`; }}
function draw() {{
  const dpr = window.devicePixelRatio || 1, r = canvas.getBoundingClientRect();
  const cw = Math.max(1, Math.round(r.width*dpr)), ch = Math.max(1, Math.round(r.height*dpr));
  if (canvas.width !== cw || canvas.height !== ch) {{ canvas.width = cw; canvas.height = ch; }}
  ctx.clearRect(0, 0, cw, ch);
  if (spinning && !drag) camLon += 0.004;
  const cL = Math.cos(camLon), sL = Math.sin(camLon), cA = Math.cos(camLat), sA = Math.sin(camLat);
  const scale = Math.min(cw, ch) * 0.36, light = [0.68, -0.45, 0.57];
  const items = [];
  for (const f of faces) {{
    if (f.stage > maxStage) continue;
    const rn = rv(f.normal, cL, sL, cA, sA), rc = rv(f.center, cL, sL, cA, sA);
    const sp = f.pts.map(p => proj(p, cw, ch, scale, cL, sL, cA, sA));
    const dAvg = sp.reduce((s,p)=>s+p[2],0)/sp.length;
    const vd = (3.6 - rc[0])*rn[0] - rc[1]*rn[1] - rc[2]*rn[2];
    items.push({{ f, rn, sp, dAvg, front: vd > 0 }});
  }}
  items.sort((a,b) => a.dAvg - b.dAvg);
  lastFront = [];
  for (const it of items) {{
    const {{ f, rn, sp, front }} = it;
    if (!front && maxStage === 8) continue;
    const diff = Math.max(0.36, Math.min(1.06, 0.44 + 0.62*Math.max(0, rn[0]*light[0]+rn[1]*light[1]+rn[2]*light[2])));
    const sel = f.id === selectedId;
    ctx.save();
    ctx.beginPath(); ctx.moveTo(sp[0][0], sp[0][1]);
    for (let i=1; i<sp.length; i++) ctx.lineTo(sp[i][0], sp[i][1]);
    ctx.closePath();
    ctx.globalAlpha = front ? 1 : 0.3;
    ctx.fillStyle = sh([22,98,166], front ? diff : 0.45);
    ctx.fill();
    if (front) {{
      ctx.clip();
      for (const poly of f.land) {{
        ctx.beginPath();
        for (let i=0; i<poly.pts.length; i++) {{
          const q = proj(poly.pts[i], cw, ch, scale, cL, sL, cA, sA);
          if (i===0) ctx.moveTo(q[0], q[1]); else ctx.lineTo(q[0], q[1]);
        }}
        ctx.closePath();
        ctx.fillStyle = sh(poly.ice ? [228,240,248] : (PALETTE[poly.mc]||[112,164,96]), diff);
        ctx.fill();
        ctx.strokeStyle = 'rgba(15,32,24,0.72)'; ctx.lineWidth = Math.max(0.8, 0.9*dpr); ctx.stroke();
      }}
    }}
    ctx.restore();
    ctx.beginPath(); ctx.moveTo(sp[0][0], sp[0][1]);
    for (let i=1; i<sp.length; i++) ctx.lineTo(sp[i][0], sp[i][1]);
    ctx.closePath();
    ctx.strokeStyle = sel ? '#facc15' : (front ? 'rgba(10,18,30,0.85)' : 'rgba(255,255,255,0.22)');
    ctx.lineWidth = (sel ? 2.6 : 1.3)*dpr; ctx.stroke();
    if (front) {{
      lastFront.push(it);
      if (showNumbers && rn[0] > 0.25) {{
        const c2 = proj(f.center, cw, ch, scale, cL, sL, cA, sA);
        const pw = 18*dpr, ph = 11*dpr;
        ctx.save(); ctx.globalAlpha = Math.min(0.95, rn[0]*1.6);
        ctx.fillStyle = sel ? '#eab308' : (f.isPent ? '#d97706' : '#0f172a');
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.2*dpr;
        ctx.beginPath(); ctx.roundRect(c2[0]-pw, c2[1]-ph, pw*2, ph*2, 5*dpr); ctx.fill(); ctx.stroke();
        ctx.fillStyle = sel ? '#0f172a' : '#fff';
        ctx.font = `700 ${{Math.round(12*dpr)}}px system-ui,sans-serif`;
        ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText(`#${{String(f.id).padStart(2,'0')}}`, c2[0], c2[1]+0.5*dpr);
        ctx.restore();
      }}
    }}
  }}
  requestAnimationFrame(draw);
}}
requestAnimationFrame(draw);
</script>
</body>
</html>"""
    with open(out_html_path, "w", encoding="utf-8") as hf:
        hf.write(html)


def main():
    global SIDE_CM, PX_PER_CM
    parser = argparse.ArgumentParser(description="Generate all 32 numbered Earth sphere panels and 3D renders.")
    parser.add_argument("--side", type=float, default=33.0, help="Fixed edge length in cm (default: 33.0)")
    args = parser.parse_args()
    SIDE_CM = float(args.side)
    PX_PER_CM = 660.0 / SIDE_CM  # Keep polygon cleanly fitted inside 1600x1760 canvas

    ensure_natural_earth_data()
    faces = build_geometry()
    tex_rgb, border_polylines_3d, country_labels = build_earth_assets(DATA_50M)
    piece_summaries = render_individual_pieces(faces, tex_rgb, border_polylines_3d, country_labels)
    render_all_3d_screenshots(faces, tex_rgb, border_polylines_3d)
    export_viewer_data(faces, piece_summaries)
    print("ALL DONE!")


if __name__ == "__main__":
    main()
