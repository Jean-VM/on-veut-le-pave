import argparse
import math
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def fmt_fr(val, decimals=1):
    return f"{val:.{decimals}f}".replace(".", ",")


def generate_pentagon_hexagon_blueprint(a=33.0, out_path=None):
    if out_path is None:
        out_path = os.path.join(OUT_DIR, "pentagon_hexagon_measurements.png")

    c72, s72 = math.cos(math.radians(72)), math.sin(math.radians(72))
    s36 = math.sin(math.radians(36))
    pent_w = a + 2 * a * c72
    pent_h_mid = a * s72
    pent_h = a * (s72 + s36)
    pent_R = a / (2 * math.sin(math.pi / 5))
    pent_cy = pent_h - pent_R
    pent_off = a * c72

    pent_pts = np.array([
        [-a / 2, 0.0],
        [a / 2, 0.0],
        [a / 2 + pent_off, pent_h_mid],
        [0.0, pent_h],
        [-a / 2 - pent_off, pent_h_mid],
    ])

    hex_h = a * math.sqrt(3)
    hex_w = 2 * a
    hex_pts = np.array([
        [-a / 2, 0.0],
        [a / 2, 0.0],
        [a, hex_h / 2],
        [a / 2, hex_h],
        [-a / 2, hex_h],
        [-a, hex_h / 2],
    ])

    # Derived totals in meters / m^2
    a_m = a / 100.0
    d_outer = (a_m / 2.0) * math.sqrt(58 + 18 * math.sqrt(5))
    r_v = d_outer / 2.0
    d_flat = 2.0 * math.sqrt(r_v**2 - a_m**2)
    a5 = 0.25 * math.sqrt(5 * (5 + 2 * math.sqrt(5))) * a_m**2
    a6 = 1.5 * math.sqrt(3) * a_m**2
    net_area = 12 * a5 + 20 * a6
    gross_area = net_area * 1.20
    sheets = math.ceil(gross_area / (2.44 * 1.22))

    scale = a / 33.0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 9.6), dpi=180, facecolor="#ffffff")
    fig.subplots_adjust(left=0.04, right=0.96, top=0.84, bottom=0.14, wspace=0.10)

    fig.text(
        0.5, 0.945,
        f"PLANS DE DÉCOUPE — PENTAGONE & HEXAGONE (CÔTÉ = {fmt_fr(a)} cm)",
        ha="center", va="center", fontsize=20, fontweight="bold", color="#0f172a",
    )
    fig.text(
        0.5, 0.902,
        f"Sphère Terre Ø {fmt_fr(d_outer, 2)} m ({fmt_fr(d_flat, 2)} m plat-à-plat)  ·  Échelle identique pour les 2 gabarits  ·  Toutes les cotes en cm",
        ha="center", va="center", fontsize=12.5, color="#475569",
    )

    def dim_arrow(ax, p1, p2, label, offset_text=(0, 0), color="#0f172a", fontsize=11, lw=1.6, va="center", ha="center"):
        ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="<->", color=color, lw=lw, shrinkA=0, shrinkB=0))
        mx = (p1[0] + p2[0]) / 2 + offset_text[0]
        my = (p1[1] + p2[1]) / 2 + offset_text[1]
        ax.text(
            mx, my, label, ha=ha, va=va, fontsize=fontsize, fontweight="bold", color=color,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor="none", alpha=0.92),
        )

    def ext_line(ax, p1, p2):
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#94a3b8", lw=1.0, ls="--")

    # LEFT: PENTAGON
    ax1.set_aspect("equal")
    ax1.set_xlim(-44 * scale, 48 * scale)
    ax1.set_ylim(-17 * scale, 73 * scale)
    ax1.axis("off")

    ax1.add_patch(patches.Rectangle((-pent_w / 2, 0), pent_w, pent_h, fill=False, edgecolor="#cbd5e1", lw=1.2, ls=":"))
    ax1.add_patch(patches.Circle((0, pent_cy), pent_R, fill=False, edgecolor="#f59e0b", lw=1.1, ls="--", alpha=0.6))
    ax1.plot(0, pent_cy, "+", color="#b45309", ms=8, mew=1.8)
    ax1.add_patch(patches.Polygon(pent_pts, closed=True, facecolor="#fef3c7", edgecolor="#b45309", lw=3.0))

    ax1.annotate("", xy=(pent_pts[2][0], pent_pts[2][1]), xytext=(0, pent_cy),
                 arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.4, ls="--"))
    ax1.text(12.5 * scale, pent_cy + 5.8 * scale, f"R = {fmt_fr(pent_R)} cm\n(compas)",
             fontsize=9.5, fontweight="bold", color="#92400e", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#fef3c7", edgecolor="none", alpha=0.85))

    ax1.add_patch(patches.Arc((pent_pts[0][0], pent_pts[0][1]), 14 * scale, 14 * scale, angle=0, theta1=0, theta2=108, color="#b45309", lw=1.8))
    ax1.text(pent_pts[0][0] + 6.5 * scale, 7.2 * scale, "108°", fontsize=11, fontweight="bold", color="#92400e")

    mid_tl = 0.5 * (pent_pts[3] + pent_pts[4])
    ax1.text(mid_tl[0] - 4.2 * scale, mid_tl[1] + 3.2 * scale, f"{fmt_fr(a)} cm",
             fontsize=11.5, fontweight="bold", color="#b45309", rotation=36, ha="center")

    ext_line(ax1, (-a / 2, 0), (-a / 2, -7.5 * scale))
    ext_line(ax1, (a / 2, 0), (a / 2, -7.5 * scale))
    dim_arrow(ax1, (-a / 2, -5.5 * scale), (a / 2, -5.5 * scale), f"{fmt_fr(a)} cm (côté × 5)", color="#b45309", fontsize=11)

    ext_line(ax1, (-pent_w / 2, pent_h_mid), (-pent_w / 2, -13.5 * scale))
    ext_line(ax1, (pent_w / 2, pent_h_mid), (pent_w / 2, -13.5 * scale))
    dim_arrow(ax1, (-pent_w / 2, -5.5 * scale), (-a / 2, -5.5 * scale), fmt_fr(pent_off), offset_text=(0, -3.5 * scale), color="#475569", fontsize=9.5, lw=1.2)
    dim_arrow(ax1, (a / 2, -5.5 * scale), (pent_w / 2, -5.5 * scale), fmt_fr(pent_off), offset_text=(0, -3.5 * scale), color="#475569", fontsize=9.5, lw=1.2)

    ext_line(ax1, (-pent_w / 2, pent_h_mid), (-pent_w / 2, 60.5 * scale))
    ext_line(ax1, (pent_w / 2, pent_h_mid), (pent_w / 2, 60.5 * scale))
    dim_arrow(ax1, (-pent_w / 2, 58.0 * scale), (pent_w / 2, 58.0 * scale), f"Largeur totale : {fmt_fr(pent_w)} cm", color="#0f172a", fontsize=11.5)

    ext_line(ax1, (a / 2, 0), (39.5 * scale, 0))
    ext_line(ax1, (0, pent_h), (39.5 * scale, pent_h))
    dim_arrow(ax1, (37.5 * scale, 0), (37.5 * scale, pent_h), f"Hauteur\n{fmt_fr(pent_h)} cm", offset_text=(1.0 * scale, 0), color="#0f172a", fontsize=11)

    ext_line(ax1, (-a / 2, 0), (-36.5 * scale, 0))
    ext_line(ax1, (-pent_w / 2, pent_h_mid), (-36.5 * scale, pent_h_mid))
    dim_arrow(ax1, (-34.5 * scale, 0), (-34.5 * scale, pent_h_mid), f"{fmt_fr(pent_h_mid)}\ncm", color="#475569", fontsize=10, lw=1.3)

    ax1.text(0, 14.5 * scale, f"PENTAGONE\n× 12 pièces\n{fmt_fr(a5, 3)} m² / pièce", ha="center", va="center",
             fontsize=11.5, fontweight="bold", color="#78350f",
             bbox=dict(boxstyle="round,pad=0.45", facecolor="#ffffff", edgecolor="#f59e0b", lw=1.5, alpha=0.92))
    ax1.text(0, 68.0 * scale, "1. PENTAGONE RÉGULIER (× 12)", ha="center", va="center", fontsize=14.5, fontweight="bold", color="#b45309")
    ax1.text(0, -14.8 * scale, "Angle intérieur : 108°  ·  Assemblage Pent↔Hex : 142,6° (biseau 18,7°)", ha="center", va="center", fontsize=10.5, color="#334155")

    # RIGHT: HEXAGON
    ax2.set_aspect("equal")
    ax2.set_xlim(-46 * scale, 50 * scale)
    ax2.set_ylim(-17 * scale, 73 * scale)
    ax2.axis("off")

    ax2.add_patch(patches.Rectangle((-hex_w / 2, 0), hex_w, hex_h, fill=False, edgecolor="#cbd5e1", lw=1.2, ls=":"))
    ax2.add_patch(patches.Circle((0, hex_h / 2), a, fill=False, edgecolor="#3b82f6", lw=1.1, ls="--", alpha=0.55))
    ax2.plot(0, hex_h / 2, "+", color="#1d4ed8", ms=8, mew=1.8)
    ax2.add_patch(patches.Polygon(hex_pts, closed=True, facecolor="#dbeafe", edgecolor="#1d4ed8", lw=3.0))

    ax2.annotate("", xy=(hex_pts[2][0], hex_pts[2][1]), xytext=(0, hex_h / 2),
                 arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.5, ls="--"))
    ax2.text(17.5 * scale, hex_h / 2 + 4.8 * scale, f"R = {fmt_fr(a)} cm\n(compas = côté)",
             fontsize=9.5, fontweight="bold", color="#1e40af", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#dbeafe", edgecolor="none", alpha=0.88))

    ax2.add_patch(patches.Arc((hex_pts[0][0], hex_pts[0][1]), 14 * scale, 14 * scale, angle=0, theta1=0, theta2=120, color="#1d4ed8", lw=1.8))
    ax2.text(hex_pts[0][0] + 5.5 * scale, 7.5 * scale, "120°", fontsize=11, fontweight="bold", color="#1e40af")

    mid_hl = 0.5 * (hex_pts[4] + hex_pts[5])
    ax2.text(mid_hl[0] - 4.4 * scale, mid_hl[1] + 2.5 * scale, f"{fmt_fr(a)} cm",
             fontsize=11.5, fontweight="bold", color="#1d4ed8", rotation=60, ha="center")

    ext_line(ax2, (-a / 2, 0), (-a / 2, -7.5 * scale))
    ext_line(ax2, (a / 2, 0), (a / 2, -7.5 * scale))
    ext_line(ax2, (-a, hex_h / 2), (-a, -11.5 * scale))
    ext_line(ax2, (a, hex_h / 2), (a, -11.5 * scale))
    dim_arrow(ax2, (-a / 2, -5.5 * scale), (a / 2, -5.5 * scale), f"{fmt_fr(a)} cm (côté × 6)", color="#1d4ed8", fontsize=11)
    dim_arrow(ax2, (-a, -5.5 * scale), (-a / 2, -5.5 * scale), fmt_fr(a / 2), offset_text=(0, -3.5 * scale), color="#475569", fontsize=9.5, lw=1.2)
    dim_arrow(ax2, (a / 2, -5.5 * scale), (a, -5.5 * scale), fmt_fr(a / 2), offset_text=(0, -3.5 * scale), color="#475569", fontsize=9.5, lw=1.2)

    ext_line(ax2, (-a, hex_h / 2), (-a, 64.0 * scale))
    ext_line(ax2, (a, hex_h / 2), (a, 64.0 * scale))
    dim_arrow(ax2, (-a, 62.2 * scale), (a, 62.2 * scale), f"Pointe à pointe : {fmt_fr(hex_w)} cm", color="#0f172a", fontsize=11.5)

    ext_line(ax2, (a / 2, 0), (43.5 * scale, 0))
    ext_line(ax2, (a / 2, hex_h), (43.5 * scale, hex_h))
    dim_arrow(ax2, (41.5 * scale, 0), (41.5 * scale, hex_h), f"Plat à plat\n{fmt_fr(hex_h)} cm", color="#0f172a", fontsize=11)

    ext_line(ax2, (-a / 2, 0), (-41.5 * scale, 0))
    ext_line(ax2, (-a, hex_h / 2), (-41.5 * scale, hex_h / 2))
    dim_arrow(ax2, (-39.5 * scale, 0), (-39.5 * scale, hex_h / 2), f"{fmt_fr(hex_h / 2)}\ncm", color="#475569", fontsize=10, lw=1.3)

    ax2.text(0, 15.0 * scale, f"HEXAGONE\n× 20 pièces\n{fmt_fr(a6, 3)} m² / pièce", ha="center", va="center",
             fontsize=11.5, fontweight="bold", color="#1e3a8a",
             bbox=dict(boxstyle="round,pad=0.45", facecolor="#ffffff", edgecolor="#3b82f6", lw=1.5, alpha=0.92))
    ax2.text(0, 68.0 * scale, "2. HEXAGONE RÉGULIER (× 20)", ha="center", va="center", fontsize=14.5, fontweight="bold", color="#1d4ed8")
    ax2.text(0, -14.8 * scale, "Angle intérieur : 120°  ·  Hex↔Hex : 138,2° (biseau 20,9°)  ·  Hex↔Pent : 142,6°", ha="center", va="center", fontsize=10.5, color="#334155")

    fig.add_artist(patches.FancyBboxPatch(
        (0.04, 0.025), 0.92, 0.082, boxstyle="round,pad=0.012",
        facecolor="#f1f5f9", edgecolor="#cbd5e1", lw=1.5, transform=fig.transFigure,
    ))
    fig.text(
        0.5, 0.078,
        f"RÉCAPITULATIF BOIS :   12 Pentagones ({fmt_fr(12 * a5, 2)} m²)  +  20 Hexagones ({fmt_fr(20 * a6, 2)} m²)  =  {fmt_fr(net_area, 2)} m² net   |   +20 % pertes = {fmt_fr(gross_area, 2)} m²  ({sheets} panneaux 244×122 ou 250×125 cm)",
        ha="center", va="center", fontsize=11.2, fontweight="bold", color="#0f172a",
    )
    fig.text(
        0.5, 0.044,
        f"Astuce traçage rapide :  Hexagone = cercle de rayon {fmt_fr(a)} cm puis reporter 6 fois {fmt_fr(a)} cm au compas   ·   Pentagone = rectangle {fmt_fr(pent_w)} × {fmt_fr(pent_h)} cm (base {fmt_fr(a)} cm, côtés à {fmt_fr(pent_h_mid)} cm de haut)",
        ha="center", va="center", fontsize=10.3, color="#334155",
    )

    plt.savefig(out_path, dpi=180, facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved {out_path}")


def generate_cap_assembly_blueprint(a=33.0, out_path=None):
    if out_path is None:
        out_path = os.path.join(OUT_DIR, "pentagon_5_hexagons_assembly.png")

    dih_56 = math.degrees(math.acos(-math.sqrt((5 + 2 * math.sqrt(5)) / 15)))
    dih_66 = math.degrees(math.acos(-math.sqrt(5) / 3))
    tilt_56 = 180.0 - dih_56
    bevel_66 = (180.0 - dih_66) / 2.0

    R5 = a / (2 * math.sin(math.pi / 5))
    h6 = a * math.sqrt(3)
    scale = a / 33.0

    ang0 = -math.pi / 2 - math.pi / 5
    pent_xy = np.array([[R5 * math.cos(ang0 + k * 2 * math.pi / 5), R5 * math.sin(ang0 + k * 2 * math.pi / 5), 0.0] for k in range(5)])

    hexes_flat = []
    hexes_dome = []
    rad_t = math.radians(tilt_56)

    for k in range(5):
        p0 = pent_xy[k]
        p1 = pent_xy[(k + 1) % 5]
        mid = 0.5 * (p0 + p1)
        t_vec = (p1 - p0) / np.linalg.norm(p1 - p0)
        out_2d = np.array([t_vec[1], -t_vec[0], 0.0])
        if np.dot(out_2d, mid) < 0:
            out_2d = -out_2d
        hex_loc = np.array([
            [-a / 2, 0.0], [a / 2, 0.0], [a, h6 / 2], [a / 2, h6], [-a / 2, h6], [-a, h6 / 2]
        ])
        hexes_flat.append(np.array([mid[:2] + x * t_vec[:2] + y * out_2d[:2] for x, y in hex_loc]))
        out_3d = math.cos(rad_t) * out_2d - math.sin(rad_t) * np.array([0.0, 0.0, 1.0])
        hexes_dome.append(np.array([mid + x * t_vec + y * out_3d for x, y in hex_loc]))

    min_z = min(h[:, 2].min() for h in hexes_dome)
    pent_dome = pent_xy.copy()
    pent_dome[:, 2] -= min_z
    hexes_dome = [h - np.array([0.0, 0.0, min_z]) for h in hexes_dome]

    cap_h = pent_dome[0, 2]
    all_3d = np.vstack([pent_dome] + hexes_dome)
    cap_d = 2.0 * np.max(np.hypot(all_3d[:, 0], all_3d[:, 1]))

    fig = plt.figure(figsize=(16.5, 9.8), dpi=180, facecolor="#ffffff")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[1.22, 0.88],
                          left=0.03, right=0.97, top=0.85, bottom=0.12, wspace=0.05, hspace=0.10)

    ax_flat = fig.add_subplot(gs[:, 0])
    ax_3d = fig.add_subplot(gs[0, 1])
    ax_prof = fig.add_subplot(gs[1, 1])

    fig.text(0.5, 0.945, f"ASSEMBLAGE CALOTTE — 1 PENTAGONE + 5 HEXAGONES (CÔTÉ = {fmt_fr(a)} cm)",
             ha="center", va="center", fontsize=19.5, fontweight="bold", color="#0f172a")
    fig.text(0.5, 0.903, "Module de base de la sphère (ex. #01 + #02 à #06, ou base #32 + #27 à #31)  ·  Angles exacts d'assemblage 3D",
             ha="center", va="center", fontsize=12, color="#475569")

    # LEFT: FLAT
    ax_flat.set_aspect("equal")
    ax_flat.set_xlim(-95 * scale, 112 * scale)
    ax_flat.set_ylim(-96 * scale, 102 * scale)
    ax_flat.axis("off")
    ax_flat.text(4 * scale, 95 * scale, "1. VUE À PLAT (DISPOSITION & FENTES DE 12°)",
                 ha="center", va="center", fontsize=14, fontweight="bold", color="#0f172a")

    for k, hf in enumerate(hexes_flat):
        ax_flat.add_patch(patches.Polygon(hf, closed=True, facecolor="#dbeafe", edgecolor="#1d4ed8", lw=2.3))
        c = hf.mean(axis=0)
        ax_flat.text(c[0], c[1], f"HEX {k + 1}\n({fmt_fr(a, 0)} cm)", ha="center", va="center",
                     fontsize=10, fontweight="bold", color="#1e3a8a")

    ax_flat.add_patch(patches.Polygon(pent_xy[:, :2], closed=True, facecolor="#fef3c7", edgecolor="#b45309", lw=3.0, zorder=5))
    ax_flat.text(0, 1 * scale, "PENTAGONE\ncentral\n(108°)", ha="center", va="center",
                 fontsize=10.5, fontweight="bold", color="#78350f", zorder=6)

    for k in range(5):
        p0, p1 = pent_xy[k, :2], pent_xy[(k + 1) % 5, :2]
        ax_flat.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#dc2626", lw=3.2, zorder=7)

    for k in range(5):
        v = pent_xy[(k + 1) % 5, :2]
        eA = hexes_flat[k][2]
        eB = hexes_flat[(k + 1) % 5][5]
        wedge_pts = np.array([v, v + 0.85 * (eA - v), v + 0.85 * (eB - v)])
        ax_flat.add_patch(patches.Polygon(wedge_pts, closed=True, facecolor="#fee2e2", edgecolor="#ef4444", lw=1.2, ls="--", alpha=0.9, zorder=4))
        if k == 1:
            ax_flat.annotate(
                "Fente de 12° à refermer\n→ jonction Hex↔Hex\nà 138,2° en 3D",
                xy=(v + 0.72 * (0.5 * (eA + eB) - v)), xytext=(84 * scale, 54 * scale),
                ha="center", va="center", fontsize=9.8, fontweight="bold", color="#b91c1c",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef2f2", edgecolor="#ef4444", lw=1.3),
                arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.8), zorder=10,
            )
        elif k == 3:
            mid_g = v + 0.96 * (0.5 * (eA + eB) - v)
            ax_flat.text(mid_g[0] - 8 * scale, mid_g[1] + 2 * scale, "12°", fontsize=10.5, fontweight="bold", color="#dc2626", ha="center")

    p_bot0, p_bot1 = pent_xy[0, :2], pent_xy[1, :2]
    mid_bot = 0.5 * (p_bot0 + p_bot1)
    ax_flat.annotate(
        "Arête Pent↔Hex (×5)\nAngle intérieur 3D : 142,6°\n(plier de 37,4°)",
        xy=(mid_bot[0] + 6 * scale, mid_bot[1]), xytext=(-56 * scale, -78 * scale),
        ha="center", va="center", fontsize=9.8, fontweight="bold", color="#92400e",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffbeb", edgecolor="#d97706", lw=1.4),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.8), zorder=10,
    )
    ax_flat.text(
        46 * scale, -84 * scale,
        "À chaque sommet : 108° + 120° + 120° = 348°\nIl manque 12° → crée la courbure 3D !",
        ha="center", va="center", fontsize=9.5, color="#334155",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.1),
    )

    # TOP-RIGHT: 3D DOME
    ax_3d.set_aspect("equal")
    ax_3d.set_xlim(-104 * scale, 108 * scale)
    ax_3d.set_ylim(-64 * scale, 72 * scale)
    ax_3d.axis("off")
    ax_3d.text(2 * scale, 65 * scale, "2. VUE 3D ASSEMBLÉE (CALOTTE DE 6 PIÈCES)",
               ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0f172a")

    yaw = math.radians(16)
    elev = math.radians(40)
    cy, sy = math.cos(yaw), math.sin(yaw)
    ce, se = math.cos(elev), math.sin(elev)

    def proj3d(pts):
        x1 = pts[:, 0] * cy - pts[:, 1] * sy
        y1 = pts[:, 0] * sy + pts[:, 1] * cy
        z1 = pts[:, 2] - cap_h * 0.45
        sx = x1 * 0.92
        sy_ = (z1 * ce + y1 * se) * 0.92 + 12.0 * scale
        depth = -y1 * ce + z1 * se
        return np.column_stack([sx, sy_]), depth

    light = np.array([-0.35, -0.55, 0.76])
    light /= np.linalg.norm(light)
    faces_draw = []

    p2, d_p = proj3d(pent_dome)
    faces_draw.append((d_p.mean() + 2.0 * scale, "pent", p2, "#fde68a", "#b45309", "PENT"))

    for k, h3 in enumerate(hexes_dome):
        v1 = h3[1] - h3[0]
        v2 = h3[5] - h3[0]
        n = np.cross(v1, v2)
        n /= np.linalg.norm(n)
        if n[2] < 0:
            n = -n
        illum = 0.50 + 0.50 * max(0.0, float(np.dot(n, light)))
        rgb = np.array([120, 182, 250]) * (0.42 + 0.58 * illum) + np.array([255, 255, 255]) * (0.28 * illum)
        rgb = np.clip(rgb, 0, 255) / 255.0
        h2, d_h = proj3d(h3)
        faces_draw.append((d_h.mean(), "hex", h2, rgb, "#1d4ed8", f"HEX {k + 1}"))

    faces_draw.sort(key=lambda x: x[0])

    for _, ftype, pts2, fc, ec, lbl in faces_draw:
        ax_3d.add_patch(patches.Polygon(pts2, closed=True, facecolor=fc, edgecolor=ec, lw=2.2, alpha=0.97))
        c = pts2.mean(axis=0)
        ax_3d.text(c[0], c[1], lbl, ha="center", va="center", fontsize=9.2, fontweight="bold",
                   color="#78350f" if ftype == "pent" else "#1e3a8a")

    s_ph0, _ = proj3d(pent_dome[0:1])
    s_ph1, _ = proj3d(pent_dome[1:2])
    ax_3d.plot([s_ph0[0, 0], s_ph1[0, 0]], [s_ph0[0, 1], s_ph1[0, 1]], color="#dc2626", lw=3.8, zorder=10)
    mid_ph = 0.5 * (s_ph0[0] + s_ph1[0])
    ax_3d.annotate(
        "Pent↔Hex\n142,6°", xy=mid_ph, xytext=(76 * scale, 40 * scale),
        ha="center", va="center", fontsize=10, fontweight="bold", color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor="#dc2626", lw=1.3),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.8), zorder=11,
    )

    s_hh0, _ = proj3d(pent_dome[0:1])
    s_hh1, _ = proj3d(hexes_dome[0][5:6])
    ax_3d.plot([s_hh0[0, 0], s_hh1[0, 0]], [s_hh0[0, 1], s_hh1[0, 1]], color="#7c3aed", lw=3.8, zorder=10)
    mid_hh = 0.5 * (s_hh0[0] + s_hh1[0])
    ax_3d.annotate(
        "Hex↔Hex\n138,2°", xy=mid_hh, xytext=(-76 * scale, -24 * scale),
        ha="center", va="center", fontsize=10, fontweight="bold", color="#5b21b6",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f5f3ff", edgecolor="#7c3aed", lw=1.3),
        arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.8), zorder=11,
    )

    ax_3d.text(2 * scale, -54 * scale,
               f"Encombrement de la calotte assemblée :  Ø ≈ {cap_d:.0f} cm  ×  Hauteur ≈ {fmt_fr(cap_h)} cm",
               ha="center", va="center", fontsize=10, fontweight="bold", color="#334155")

    # BOTTOM-RIGHT: PROFILE
    ax_prof.set_xlim(-18, 148)
    ax_prof.set_ylim(-14, 58)
    ax_prof.set_aspect("equal")
    ax_prof.axis("off")
    ax_prof.text(65, 53, "3. COUPE DE PROFIL & ANGLES D'ASSEMBLAGE (CALES / ÉQUERRES)",
                 ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0f172a")

    jx, jy = 38.0, 5.0
    ax_prof.plot([-8, jx], [jy, jy], color="#b45309", lw=6.5, solid_capstyle="butt")
    ax_prof.text(15, -3.2, "Pentagone (à plat)", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#92400e")

    rad = math.radians(tilt_56)
    hx_end = (jx + 42.0 * math.cos(rad), jy + 42.0 * math.sin(rad))
    ax_prof.plot([jx, hx_end[0]], [jy, hx_end[1]], color="#1d4ed8", lw=6.5, solid_capstyle="butt")
    ax_prof.text(jx + 28 * math.cos(rad) - 4, jy + 28 * math.sin(rad) + 7.5, "Hexagone",
                 ha="center", va="center", fontsize=10, fontweight="bold", color="#1e40af", rotation=tilt_56)

    ax_prof.plot([jx, jx + 36], [jy, jy], color="#94a3b8", lw=1.3, ls="--")
    ax_prof.add_patch(patches.Arc((jx, jy), 32, 32, angle=0, theta1=0, theta2=tilt_56, color="#475569", lw=1.7))
    ax_prof.text(jx + 26, jy + 7.5, "37,4°\n(relèvement)", ha="center", va="center", fontsize=9, fontweight="bold", color="#475569")

    ax_prof.add_patch(patches.Arc((jx, jy), 26, 26, angle=0, theta1=tilt_56, theta2=180, color="#dc2626", lw=2.4))
    ax_prof.text(22, 32, "Pent ↔ Hex\n142,6° (intérieur)", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#b91c1c",
                 bbox=dict(boxstyle="round,pad=0.28", facecolor="#fef2f2", edgecolor="#ef4444", lw=1.2))
    ax_prof.annotate("", xy=(jx - 3, jy + 13), xytext=(25, 25), arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.5))

    bx1 = (jx - 13, jy + 2.6)
    bx2 = (jx - 0.5, jy + 2.6)
    bx3 = (jx - 0.5 + 12 * math.cos(rad), jy + 2.6 + 12 * math.sin(rad))
    ax_prof.plot([bx1[0], bx2[0], bx3[0]], [bx1[1], bx2[1], bx3[1]], color="#16a34a", lw=3.2)
    ax_prof.annotate("Équerre / cale\nintérieure", xy=(jx - 9, jy + 3.2), xytext=(-7, 20),
                     ha="center", va="center", fontsize=8.8, fontweight="bold", color="#15803d",
                     arrowprops=dict(arrowstyle="->", color="#16a34a", lw=1.4))

    ax_prof.plot([85, 85], [-8, 43], color="#cbd5e1", lw=1.2, ls=":")

    cx2, cy2 = 117, 13
    ang_half = math.radians(bevel_66)
    pL = (cx2 - 25 * math.cos(ang_half), cy2 + 25 * math.sin(ang_half))
    pR = (cx2 + 25 * math.cos(ang_half), cy2 + 25 * math.sin(ang_half))
    ax_prof.plot([pL[0], cx2], [pL[1], cy2], color="#1d4ed8", lw=6.5, solid_capstyle="butt")
    ax_prof.plot([cx2, pR[0]], [cy2, pR[1]], color="#1d4ed8", lw=6.5, solid_capstyle="butt")
    ax_prof.add_patch(patches.Arc((cx2, cy2), 26, 26, angle=0, theta1=bevel_66, theta2=180 - bevel_66, color="#7c3aed", lw=2.4))
    ax_prof.text(cx2, cy2 + 24, "Hex ↔ Hex\n138,2° (intérieur)", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#5b21b6",
                 bbox=dict(boxstyle="round,pad=0.28", facecolor="#f5f3ff", edgecolor="#7c3aed", lw=1.2))
    ax_prof.text(cx2, -3.5, "Biseau : 20,9° / tranche\n(ou cale intérieure 138,2°)", ha="center", va="center", fontsize=9.2, color="#334155")

    fig.add_artist(patches.FancyBboxPatch(
        (0.03, 0.022), 0.94, 0.075, boxstyle="round,pad=0.012",
        facecolor="#f1f5f9", edgecolor="#cbd5e1", lw=1.5, transform=fig.transFigure,
    ))
    fig.text(
        0.5, 0.070,
        "ANGLES CLÉS À RETENIR :   Pentagone ↔ Hexagone = 142,6° (biseau 18,7° / relèvement 37,4°)    |    Hexagone ↔ Hexagone = 138,2° (biseau 20,9°)",
        ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0f172a",
    )
    fig.text(
        0.5, 0.039,
        "Méthode scouts sans coupe en biseau :  couper tous les bords droits à 90°, visser/coller des équerres ou cales intérieures à 142,6° et 138,2°, puis mastiquer les joints extérieurs.",
        ha="center", va="center", fontsize=10.5, color="#334155",
    )

    plt.savefig(out_path, dpi=180, facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate cutting and assembly blueprints for the Earth sphere.")
    parser.add_argument("--side", type=float, default=33.0, help="Fixed edge length in cm (default: 33.0)")
    args = parser.parse_args()
    generate_pentagon_hexagon_blueprint(args.side)
    generate_cap_assembly_blueprint(args.side)


if __name__ == "__main__":
    main()
