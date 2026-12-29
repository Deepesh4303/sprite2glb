#!/usr/bin/env python3
"""
sprite2glb — Generic 2D 4-Directional Sprite -> Self-Contained Rigged Animated 3D GLB Framework
=============================================================================================

Turns ANY set of 2D pixel sprites (explicit PNGs OR directly from a DBZ: Buu's Fury ROM
sprite-array offset) into a 100% self-contained, Y-up +Z-forward, 17-bone rigged glTF 2.0
(.glb) with 21 baked 30 FPS animations matching our 2.5D isometric game convention!

Examples:
  # 1. Directly from the Buu's Fury ROM (auto-decodes Webfoot LZ 4-dir frames):
  python sprite2glb/sprite2glb.py --rom-offset 0x427450 --name kid_buu_voxel --out sprite2glb/out

  # 2. Custom PNGs (front + back + side; right side auto-mirrors side if omitted):
  python sprite2glb/sprite2glb.py --front f.png --back b.png --side s.png --name hero --out sprite2glb/out

  # 3. Single front PNG fallback (beveled layered relief extrusion):
  python sprite2glb/sprite2glb.py --front f.png --mode relief --name npc --out sprite2glb/out
"""
import argparse
import glob
import io
import json
import math
import os
import struct
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from glb_render import render_parts


# =====================================================================
# 1. IMAGE LOADING & SILHOUETTE ALIGNMENT
# =====================================================================
def load_rgba(path):
    return np.array(Image.open(path).convert("RGBA"), dtype=np.uint8)


def crop_to_content(rgba, alpha_thresh=16):
    ys, xs = np.where(rgba[:, :, 3] >= alpha_thresh)
    if len(xs) == 0:
        raise ValueError("Sprite image is completely transparent!")
    return rgba[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def fit_to_height(rgba, target_h, pad_x=0):
    """Crop tight, resize nearest-neighbor to exact pixel height, return centered RGBA."""
    c = crop_to_content(rgba)
    h, w = c.shape[:2]
    new_w = max(1, int(round(w * (target_h / h))))
    if (h, w) != (target_h, new_w):
        c = np.array(Image.fromarray(c, "RGBA").resize((new_w, target_h), Image.NEAREST))
    if pad_x > new_w:
        out = np.zeros((target_h, pad_x, 4), dtype=np.uint8)
        ox = (pad_x - new_w) // 2
        out[:, ox : ox + new_w] = c
        return out
    return c


def decode_rom_array_4dir(rom_offset, pal_offset=0x05652C, frame_indices=None):
    """Decode (front, back, side_left, side_right) RGBA arrays from a Buu's Fury ROM array."""
    from webfoot_lz import decode_hdr8

    rom_path = glob.glob(os.path.join(ROOT, "rom", "*.GBA"))[0]
    rom = open(rom_path, "rb").read()
    ROM_BASE = 0x08000000

    pal_rgb = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        c = struct.unpack_from("<H", rom, pal_offset + i * 2)[0]
        pal_rgb[i, 0] = (c & 31) * 255 // 31
        pal_rgb[i, 1] = ((c >> 5) & 31) * 255 // 31
        pal_rgb[i, 2] = ((c >> 10) & 31) * 255 // 31

    def decode_frame(foff):
        n_pieces = struct.unpack_from("<I", rom, foff)[0]
        if not (1 <= n_pieces <= 16):
            raise ValueError(f"Bad n_pieces={n_pieces} at {foff:#x}")
        pieces = []
        min_x, min_y, max_x, max_y = 999, 999, -999, -999
        for pi in range(n_pieces):
            po = foff + 4 + pi * 16
            ox, oy, w, h = struct.unpack_from("<bbBB", rom, po)
            dptr = struct.unpack_from("<I", rom, po + 12)[0]
            _, _, raw, _ = decode_hdr8(rom, dptr - ROM_BASE, strict_padding=False)
            tw, th = w // 8, h // 8
            img = np.zeros((h, w, 4), dtype=np.uint8)
            if len(raw) == w * h:
                idx = np.frombuffer(raw, dtype=np.uint8).reshape(th, tw, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)
            elif len(raw) == w * h // 2:
                b = np.frombuffer(raw, dtype=np.uint8)
                px = np.empty(len(b) * 2, dtype=np.uint8)
                px[0::2] = b & 0x0F
                px[1::2] = (b >> 4) & 0x0F
                idx = px.reshape(th, tw, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)
            else:
                raise ValueError(f"Unexpected decoded size {len(raw)} for {w}x{h}")
            img[:, :, :3] = pal_rgb[idx]
            img[:, :, 3] = np.where(idx == 0, 0, 255).astype(np.uint8)
            pieces.append((ox, oy, img))
            min_x, min_y = min(min_x, ox), min(min_y, oy)
            max_x, max_y = max(max_x, ox + w), max(max_y, oy + h)
        canvas = Image.new("RGBA", (max_x - min_x, max_y - min_y), (0, 0, 0, 0))
        for ox, oy, arr in pieces:
            canvas.alpha_composite(Image.fromarray(arr, "RGBA"), (ox - min_x, oy - min_y))
        return np.array(canvas, dtype=np.uint8)

    # Count contiguous ROM pointers
    ptrs = []
    off = rom_offset
    while off + 4 <= len(rom):
        w = struct.unpack_from("<I", rom, off)[0]
        if ROM_BASE <= w < ROM_BASE + len(rom):
            ptrs.append(w - ROM_BASE)
            off += 4
        else:
            break
    if len(ptrs) < 3:
        raise ValueError(f"Too few frame pointers ({len(ptrs)}) at {rom_offset:#x}")

    if frame_indices is not None:
        fi_f, fi_b, fi_s = frame_indices
    elif len(ptrs) == 4:
        fi_f, fi_b, fi_s = 0, 1, 2
    elif len(ptrs) >= 8:
        # Standard Buu's Fury 8-frame idle: 0=front, 2=side, 4=back, 6=side
        fi_f, fi_b, fi_s = 0, 4, 2
    else:
        fi_f, fi_b, fi_s = 0, min(1, len(ptrs) - 1), min(2, len(ptrs) - 1)

    front = decode_frame(ptrs[fi_f])
    back = decode_frame(ptrs[fi_b])
    side = decode_frame(ptrs[fi_s])
    return front, back, side, side[:, ::-1].copy()


# =====================================================================
# 2. VOXEL 3D RECONSTRUCTION (VISUAL HULL & RELIEF EXTRUSION)
# =====================================================================
def build_voxel_volume(front_rgba, back_rgba=None, side_left_rgba=None, side_right_rgba=None, mode="visual_hull", depth_px=10, alpha_thresh=16):
    """
    Reconstruct a solid 3D boolean voxel grid V[x, y, z] (Y-up, +Z forward)
    aligned so y=0 is the bottom of the feet.
    """
    f_crop = crop_to_content(front_rgba, alpha_thresh)
    H, W = f_crop.shape[:2]

    F = fit_to_height(front_rgba, H, pad_x=W)
    B = fit_to_height(back_rgba, H, pad_x=W) if back_rgba is not None else F[:, ::-1].copy()

    if mode == "relief" or side_left_rgba is None:
        # Smooth beveled silhouette extrusion from front/back alone!
        mask_2d = F[:, :, 3] >= alpha_thresh
        # Simple distance-based thickness via iterative erosion (no cv2 required!)
        dist = np.zeros((H, W), dtype=np.int32)
        cur = mask_2d.copy()
        while cur.any() and dist.max() < depth_px:
            dist += cur
            padded = np.pad(cur, 1, constant_values=False)
            cur = cur & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
        max_d = max(1, int(dist.max()))
        half_z = np.clip(np.round((np.sqrt(dist / max_d)) * (depth_px * 0.5)).astype(np.int32), 0, depth_px)
        D = int(max(2, half_z.max() * 2 + 1))
        V = np.zeros((W, H, D), dtype=bool)
        cz = D // 2
        for y in range(H):
            for x in range(W):
                if mask_2d[H - 1 - y, x]:
                    hz = int(half_z[H - 1 - y, x])
                    V[x, y, max(0, cz - hz) : min(D, cz + hz + 1)] = True
        S_L = None
        S_R = None
    else:
        # Multi-view Visual Hull (Space Carving): Front x Back x Side!
        s_crop = crop_to_content(side_left_rgba, alpha_thresh)
        D_raw = max(1, int(round(s_crop.shape[1] * (H / s_crop.shape[0]))))
        D = max(3, D_raw)
        S_L = fit_to_height(side_left_rgba, H, pad_x=D)
        S_R = fit_to_height(side_right_rgba, H, pad_x=D) if side_right_rgba is not None else S_L[:, ::-1].copy()

        # Masks indexed as [y_from_bottom, col]
        mF = (F[::-1, :, 3] >= alpha_thresh)
        mB = (B[::-1, :, 3] >= alpha_thresh)
        mSL = (S_L[::-1, :, 3] >= alpha_thresh)  # col 0 = +Z (nose left), col D-1 = -Z (back right)
        mSR = (S_R[::-1, :, 3] >= alpha_thresh)

        # Exact intersection for symmetrical front/back + clean side profile!
        # Using mF directly prevents double-tentacle / ghosting when front & back differ slightly.
        mFB = mF
        mSide = (mSL | mSR[:, ::-1])

        V = np.zeros((W, H, D), dtype=bool)
        for y in range(H):
            # Measure silhouette half-width/half-depth on this slice for subtle 3D rounding
            xs_on = np.where(mFB[y])[0]
            zs_on = np.where(mSide[y])[0]
            if len(xs_on) == 0 or len(zs_on) == 0:
                continue
            xc = (xs_on.min() + xs_on.max()) * 0.5
            xhw = max(1.0, (xs_on.max() - xs_on.min()) * 0.5 + 0.5)
            zc = (zs_on.min() + zs_on.max()) * 0.5
            zhw = max(1.0, (zs_on.max() - zs_on.min()) * 0.5 + 0.5)
            for x in range(W):
                if not mFB[y, x]:
                    continue
                nx = abs(x - xc) / xhw
                for z in range(D):
                    col = D - 1 - z  # z=D-1 (front +Z) -> col=0 (left edge of side sprite)
                    if not mSide[y, col]:
                        continue
                    # Subtle superellipse corner rounding turns square visual-hull boxes into crisp 3D silhouettes!
                    nz = abs(col - zc) / zhw
                    if (nx ** 2.6 + nz ** 2.6) <= 1.28:
                        V[x, y, z] = True

        # Ensure silhouette isn't completely hollowed at tiny thin joints (like wrists/neck)
        if not V.any():
            raise ValueError("Visual hull carved empty volume — check sprite orientations or try --mode relief.")

        # Keep largest connected component (drops tiny stray floating pixels)
        from scipy import ndimage
        labeled, n_comp = ndimage.label(V)
        if n_comp > 1:
            sizes = ndimage.sum(V, labeled, range(1, n_comp + 1))
            keep = int(np.argmax(sizes)) + 1
            # Keep any component >= 3% of main (preserves floating antenna/hair tips if crisp)
            thresh = max(4.0, sizes.max() * 0.03)
            keep_mask = np.zeros_like(V)
            for ci, sz in enumerate(sizes, start=1):
                if ci == keep or sz >= thresh:
                    keep_mask |= (labeled == ci)
            V = keep_mask

    return V, F[::-1], B[::-1], (S_L[::-1] if S_L is not None else None), (S_R[::-1] if S_R is not None else None)


def sample_nearest_opaque(img, r, c, fallback_rgb=(200, 180, 170)):
    H, W = img.shape[:2]
    r = max(0, min(H - 1, int(r)))
    c = max(0, min(W - 1, int(c)))
    if img[r, c, 3] >= 16:
        return tuple(int(v) for v in img[r, c, :3])
    # Search small neighborhood ring
    for rad in (1, 2, 3):
        r0, r1 = max(0, r - rad), min(H, r + rad + 1)
        c0, c1 = max(0, c - rad), min(W, c + rad + 1)
        patch = img[r0:r1, c0:c1]
        ok = patch[:, :, 3] >= 16
        if ok.any():
            rgb = patch[ok][:, :3].mean(axis=0)
            return (int(rgb[0]), int(rgb[1]), int(rgb[2]))
    return fallback_rgb


def mesh_voxels(V, F, B, S_L, S_R, target_height=4.2):
    """
    Cull internal voxel faces, project exact pixel colors from the nearest sprite camera,
    pack unique colors into a crisp nearest-neighbor PNG atlas, and normalize to Y-up +Z-forward
    resting cleanly on y = 0.
    """
    W, H, D = V.shape
    vox_size = target_height / max(H, 1)
    cx = (W - 1) * 0.5
    cz = (D - 1) * 0.5

    # 6 cube face definitions: (neighbor_delta, normal, 4 CCW corner offsets from voxel min corner)
    FACES = [
        (( 0,  0,  1), ( 0,  0,  1), [(0,0,1), (1,0,1), (1,1,1), (0,1,1)], "front"),
        (( 0,  0, -1), ( 0,  0, -1), [(1,0,0), (0,0,0), (0,1,0), (1,1,0)], "back"),
        (( 1,  0,  0), ( 1,  0,  0), [(1,0,1), (1,0,0), (1,1,0), (1,1,1)], "right"),
        ((-1,  0,  0), (-1,  0,  0), [(0,0,0), (0,0,1), (0,1,1), (0,1,0)], "left"),
        (( 0,  1,  0), ( 0,  1,  0), [(0,1,1), (1,1,1), (1,1,0), (0,1,0)], "top"),
        (( 0, -1,  0), ( 0, -1,  0), [(0,0,0), (1,0,0), (1,0,1), (0,0,1)], "bottom"),
    ]

    pos_list, nrm_list, col_list, tri_list, vox_ctr_list = [], [], [], [], []
    unique_colors = {}

    def color_id(rgb):
        if rgb not in unique_colors:
            unique_colors[rgb] = len(unique_colors)
        return unique_colors[rgb]

    occ = np.argwhere(V)
    for x, y, z in occ:
        col_s = D - 1 - z
        for (dx, dy, dz), nrm, corners, side_tag in FACES:
            nx, ny, nz = x + dx, y + dy, z + dz
            if 0 <= nx < W and 0 <= ny < H and 0 <= nz < D and V[nx, ny, nz]:
                continue  # Internal culled face!

            # Choose exact pixel color from nearest visible sprite view!
            if side_tag == "front":
                rgb = sample_nearest_opaque(F, y, x)
            elif side_tag == "back":
                rgb = sample_nearest_opaque(B, y, W - 1 - x)
            elif side_tag == "right" and S_L is not None:
                rgb = sample_nearest_opaque(S_L, y, col_s)
            elif side_tag == "left" and S_R is not None:
                rgb = sample_nearest_opaque(S_R, y, D - 1 - col_s)
            else:
                # Top / bottom / relief side: sample front or back depending on depth half!
                rgb = sample_nearest_opaque(F if z >= cz else B, y, x if z >= cz else (W - 1 - x))

            cid = color_id(rgb)
            vc = ((x - cx) * vox_size, (y + 0.5) * vox_size, (z - cz) * vox_size)
            base_v = len(pos_list)
            for ox, oy, oz in corners:
                wx = (x + ox - 0.5 - cx) * vox_size
                wy = (y + oy) * vox_size
                wz = (z + oz - 0.5 - cz) * vox_size
                pos_list.append((wx, wy, wz))
                nrm_list.append(nrm)
                col_list.append(cid)
                vox_ctr_list.append(vc)
            tri_list.append((base_v, base_v + 1, base_v + 2))
            tri_list.append((base_v, base_v + 2, base_v + 3))

    # Pack palette into compact square power-of-2 nearest-neighbor PNG atlas
    n_col = len(unique_colors)
    grid_n = 1
    while grid_n * grid_n < n_col:
        grid_n *= 2
    tile = 4  # 4x4 texels per color guarantees zero filtering bleed!
    atlas_sz = grid_n * tile
    atlas = np.zeros((atlas_sz, atlas_sz, 3), dtype=np.uint8)
    id2uv = {}
    for rgb, cid in unique_colors.items():
        r, c = divmod(cid, grid_n)
        atlas[r * tile : (r + 1) * tile, c * tile : (c + 1) * tile] = rgb
        id2uv[cid] = ((c * tile + tile * 0.5) / atlas_sz, (r * tile + tile * 0.5) / atlas_sz)

    uv_arr = np.array([id2uv[cid] for cid in col_list], dtype=np.float32)
    pos_arr = np.array(pos_list, dtype=np.float32)
    nrm_arr = np.array(nrm_list, dtype=np.float32)
    tri_arr = np.array(tri_list, dtype=np.uint32)
    ctr_arr = np.array(vox_ctr_list, dtype=np.float32)
    return pos_arr, nrm_arr, uv_arr, tri_arr, atlas, ctr_arr


# =====================================================================
# 3. AUTOMATIC 17-BONE HUMANOID RIG (STANDING POSE, ARMS AT SIDES!)
# =====================================================================
def build_auto_skeleton(pos):
    """Place 17 clean humanoid bones automatically from the carved 3D voxel bounds."""
    xmin, ymin, zmin = pos.min(axis=0)
    xmax, ymax, zmax = pos.max(axis=0)
    H = float(ymax - ymin)

    # Measure torso width near chest height (60%..72% height) so shoulders fit ANY body shape!
    def slice_half_w(y0f, y1f):
        m = (pos[:, 1] >= ymin + H * y0f) & (pos[:, 1] <= ymin + H * y1f)
        if not m.any():
            return float((xmax - xmin) * 0.25)
        return float(np.percentile(np.abs(pos[m, 0]), 92))

    torso_hw = slice_half_w(0.45, 0.56)
    sh_hw = max(torso_hw * 0.86, slice_half_w(0.60, 0.72) * 0.72)
    leg_m = (pos[:, 1] >= ymin + H * 0.08) & (pos[:, 1] <= ymin + H * 0.34)
    if leg_m.any():
        lx = float(np.median(np.abs(pos[leg_m, 0])))
    else:
        lx = torso_hw * 0.42
    lx = max(H * 0.055, min(lx, sh_hw * 0.75))

    y_pelvis = ymin + H * 0.42
    y_spine = ymin + H * 0.48
    y_chest = ymin + H * 0.58
    y_neck = ymin + H * 0.68
    y_head = ymin + H * 0.72
    y_sh = ymin + H * 0.64
    y_el = ymin + H * 0.49
    y_wr = ymin + H * 0.35
    y_hip = ymin + H * 0.39
    y_knee = ymin + H * 0.22
    y_ankle = ymin + H * 0.08

    joints = [
        ("Pelvis",     None,         (0.0,    y_pelvis, 0.0)),
        ("Spine",      "Pelvis",     (0.0,    y_spine,  0.0)),
        ("Chest",      "Spine",      (0.0,    y_chest,  0.0)),
        ("Neck",       "Chest",      (0.0,    y_neck,   0.0)),
        ("Head",       "Neck",       (0.0,    y_head,   0.0)),
        ("L_Shoulder", "Chest",      ( sh_hw, y_sh,     0.0)),
        ("L_Elbow",    "L_Shoulder", ( sh_hw, y_el,     0.0)),
        ("L_Wrist",    "L_Elbow",    ( sh_hw, y_wr,     0.0)),
        ("R_Shoulder", "Chest",      (-sh_hw, y_sh,     0.0)),
        ("R_Elbow",    "R_Shoulder", (-sh_hw, y_el,     0.0)),
        ("R_Wrist",    "R_Elbow",    (-sh_hw, y_wr,     0.0)),
        ("L_Hip",      "Pelvis",     ( lx,    y_hip,    0.0)),
        ("L_Knee",     "L_Hip",      ( lx,    y_knee,   0.0)),
        ("L_Ankle",    "L_Knee",     ( lx,    y_ankle,  0.0)),
        ("R_Hip",      "Pelvis",     (-lx,    y_hip,    0.0)),
        ("R_Knee",     "R_Hip",      (-lx,    y_knee,   0.0)),
        ("R_Ankle",    "R_Knee",     (-lx,    y_ankle,  0.0)),
    ]
    return joints, dict(H=H, ymin=ymin, sh_hw=sh_hw, torso_hw=torso_hw, lx=lx)


def sstep(a, b, x):
    t = max(0.0, min(1.0, (x - a) / max(b - a, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def compute_standing_skin_weights(pos, joints, dims):
    """
    Crisp articulated voxel skinning (arms/legs/torso/head move as clean rigid voxel segments,
    zero stretched shear flaps during punches & kicks!).
    """
    j_idx = {n: i for i, (n, _, _) in enumerate(joints)}
    H, ymin = dims["H"], dims["ymin"]
    sh_hw = dims["sh_hw"]
    arm_cut = sh_hw * 0.72

    N = pos.shape[0]
    jidx = np.zeros((N, 4), dtype=np.uint8)
    jwts = np.zeros((N, 4), dtype=np.float32)

    for i in range(N):
        x, y, z = pos[i]
        ax = abs(x)
        yf = (y - ymin) / max(H, 1e-4)

        if yf >= 0.70:
            ji = j_idx["Head"]
        elif ax >= arm_cut and 0.30 <= yf <= 0.68:
            side = "L" if x >= 0 else "R"
            if yf >= 0.52:
                ji = j_idx[f"{side}_Shoulder"]
            elif yf >= 0.40:
                ji = j_idx[f"{side}_Elbow"]
            else:
                ji = j_idx[f"{side}_Wrist"]
        elif yf < 0.40:
            side = "L" if x >= 0 else "R"
            if yf >= 0.24:
                ji = j_idx[f"{side}_Hip"]
            elif yf >= 0.10:
                ji = j_idx[f"{side}_Knee"]
            else:
                ji = j_idx[f"{side}_Ankle"]
        elif yf < 0.48:
            ji = j_idx["Pelvis"]
        elif yf < 0.57:
            ji = j_idx["Spine"]
        elif yf < 0.67:
            ji = j_idx["Chest"]
        else:
            ji = j_idx["Neck"]

        jidx[i, 0] = ji
        jwts[i, 0] = 1.0
    return jidx, jwts


# =====================================================================
# 4. 21 GENERIC STANDING-POSE ANIMATIONS (ARMS/LEGS ALONG -Y LIKE GOKU!)
# =====================================================================
def deg_rot(rx=0.0, ry=0.0, rz=0.0):
    if rx == 0.0 and ry == 0.0 and rz == 0.0:
        return np.eye(3, dtype=np.float64)
    return R.from_euler("yxz", [ry, rx, rz], degrees=True).as_matrix()


def smooth(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def lerp_pose(p0, p1, u):
    keys = set(p0.keys()) | set(p1.keys())
    return {k: tuple(p0.get(k, (0, 0, 0))[i] + (p1.get(k, (0, 0, 0))[i] - p0.get(k, (0, 0, 0))[i]) * u for i in range(3)) for k in keys}


def eval_kfs(kfs, u):
    if u <= kfs[0][0]: return kfs[0][1]
    if u >= kfs[-1][0]: return kfs[-1][1]
    for i in range(len(kfs) - 1):
        t0, p0 = kfs[i]; t1, p1 = kfs[i + 1]
        if t0 <= u <= t1:
            return lerp_pose(p0, p1, smooth((u - t0) / max(t1 - t0, 1e-6)))
    return kfs[-1][1]


def build_anim_specs(H, preset="hero"):
    # Height-scaled hip offset helper
    sc = H / 4.2
    mul = 0.85 if preset == "bulky" else (1.12 if preset == "quick" else 1.0)

    def a_idle(u):
        ph = u * 2 * math.pi; b = math.sin(ph)
        return {
            "hip_off": (0, (-0.05 + b * 0.04) * sc, 0),
            "Spine": (4 + b * 2 * mul, 0, 0), "Head": (-4 - b * 1.5, math.sin(ph * 0.5) * 5, 0),
            "L_Shoulder": (-14 + b * 3, 0, 12), "L_Elbow": (-28, 0, 0),
            "R_Shoulder": (-10 - b * 3, 0, -12), "R_Elbow": (-24, 0, 0),
            "L_Hip": (-6, 0, 6), "L_Knee": (10, 0, 0), "R_Hip": (6, 0, -6), "R_Knee": (10, 0, 0),
        }

    def a_walk(u):
        ph = u * 2 * math.pi; s = math.sin(ph); c = math.cos(ph)
        lh, rh = -32 * s * mul, 32 * s * mul
        lk, rk = max(0.0, 46 * math.sin(ph + 0.8)), max(0.0, 46 * math.sin(ph + math.pi + 0.8))
        return {
            "hip_off": (0, (abs(s) * 0.10 - 0.05) * sc, 0),
            "Pelvis": (0, -s * 8, c * 3), "Spine": (6, s * 6, -c * 2), "Head": (-6, -s * 6, 0),
            "L_Shoulder": (32 * s * mul, 0, 8), "L_Elbow": (-24 - max(0, -s) * 20, 0, 0),
            "R_Shoulder": (-32 * s * mul, 0, -8), "R_Elbow": (-24 - max(0, s) * 20, 0, 0),
            "L_Hip": (lh, 0, 3), "L_Knee": (lk, 0, 0), "L_Ankle": (-lh * 0.35 - lk * 0.25, 0, 0),
            "R_Hip": (rh, 0, -3), "R_Knee": (rk, 0, 0), "R_Ankle": (-rh * 0.35 - rk * 0.25, 0, 0),
        }

    def a_run(u):
        ph = u * 2 * math.pi; s = math.sin(ph); c = math.cos(ph)
        return {
            "hip_off": (0, (abs(s) * 0.18 - 0.08) * sc, 0),
            "Pelvis": (0, -s * 12, c * 4), "Spine": (22, s * 10, -c * 3), "Head": (-22, -s * 8, 0),
            "L_Shoulder": (52 * s, 0, 10), "L_Elbow": (-72, 0, 0),
            "R_Shoulder": (-52 * s, 0, -10), "R_Elbow": (-72, 0, 0),
            "L_Hip": (-52 * s - 8, 0, 3), "L_Knee": (max(8.0, 72 * math.sin(ph + 1.0)), 0, 0),
            "R_Hip": (52 * s - 8, 0, -3), "R_Knee": (max(8.0, 72 * math.sin(ph + math.pi + 1.0)), 0, 0),
        }

    def a_fly_idle(u):
        ph = u * 2 * math.pi; b = math.sin(ph)
        return {
            "hip_off": (0, (0.30 + b * 0.12) * sc, 0),
            "Spine": (4 + b * 2, 0, 0), "Head": (-6 - b * 1.5, 0, 0),
            "L_Shoulder": (-18, 0, 16), "L_Elbow": (-42, 0, 0),
            "R_Shoulder": (-18, 0, -16), "R_Elbow": (-42, 0, 0),
            "L_Hip": (-18 + b * 3, 0, 6), "L_Knee": (36 - b * 4, 0, 0), "L_Ankle": (20, 0, 0),
            "R_Hip": (8 - b * 3, 0, -6), "R_Knee": (18 + b * 4, 0, 0), "R_Ankle": (24, 0, 0),
        }

    def a_fly_move(u):
        ph = u * 2 * math.pi; b = math.sin(ph)
        return {
            "hip_off": (0, (0.42 + b * 0.08) * sc, 0),
            "Pelvis": (66 + b * 2, 0, 0), "Neck": (-28, 0, 0), "Head": (-26, 0, 0),
            "L_Shoulder": (-160, 0, 8), "L_Elbow": (-12, 0, 0),
            "R_Shoulder": (-40, 0, -12), "R_Elbow": (-22, 0, 0),
            "L_Hip": (-6 + b * 3, 0, 4), "L_Knee": (12, 0, 0), "L_Ankle": (38, 0, 0),
            "R_Hip": (-18 - b * 3, 0, -4), "R_Knee": (26, 0, 0), "R_Ankle": (38, 0, 0),
        }

    def a_block(u):
        ph = u * 2 * math.pi; b = math.sin(ph)
        return {
            "hip_off": (0, (-0.16 + b * 0.02) * sc, 0),
            "Spine": (18, 0, 0), "Head": (-14, 0, 0),
            "L_Shoulder": (-68, -22, 18), "L_Elbow": (-78, 0, 0),
            "R_Shoulder": (-68, 22, -18), "R_Elbow": (-78, 0, 0),
            "L_Hip": (-22, 0, 10), "L_Knee": (36, 0, 0), "R_Hip": (-10, 0, -10), "R_Knee": (26, 0, 0),
        }

    def a_ki_charge(u):
        ph = u * 2 * math.pi; vib = math.sin(ph * 6) * 3.0
        return {
            "hip_off": (0, (-0.22 + vib * 0.01) * sc, 0),
            "Spine": (12, 0, 0), "Chest": (-8, 0, 0), "Head": (-16 + vib * 0.6, 0, 0),
            "L_Shoulder": (-12, 0, 32 + vib), "L_Elbow": (-82, 0, 0),
            "R_Shoulder": (-12, 0, -32 - vib), "R_Elbow": (-82, 0, 0),
            "L_Hip": (-34, 0, 16), "L_Knee": (52, 0, 0), "R_Hip": (-34, 0, -16), "R_Knee": (52, 0, 0),
        }

    def a_special_charge(u):
        ph = u * 2 * math.pi; vib = math.sin(ph * 6) * 2.5
        return {
            "hip_off": (0, (-0.18 + vib * 0.01) * sc, 0),
            "Spine": (-10, 0, 0), "Head": (-16, 0, 0),
            "L_Shoulder": (-160 + vib, 0, 18), "L_Elbow": (-18, 0, 0),
            "R_Shoulder": (-160 - vib, 0, -18), "R_Elbow": (-18, 0, 0),
            "L_Hip": (-24, 0, 14), "L_Knee": (36, 0, 0), "R_Hip": (-24, 0, -14), "R_Knee": (36, 0, 0),
        }

    def a_special_fire(u):
        ph = u * 2 * math.pi; vib = math.sin(ph * 8) * 2.0
        return {
            "hip_off": (0, -0.16 * sc, 0.08 * sc),
            "Spine": (24, 0, 0), "Head": (-20, 0, 0),
            "L_Shoulder": (-92 + vib, -6, 6), "L_Elbow": (-4, 0, 0),
            "R_Shoulder": (-92 - vib, 6, -6), "R_Elbow": (-4, 0, 0),
            "L_Hip": (-34, 0, 12), "L_Knee": (40, 0, 0), "R_Hip": (22, 0, -12), "R_Knee": (20, 0, 0),
        }

    def a_victory(u):
        ph = u * 2 * math.pi; b = math.sin(ph)
        return {
            "hip_off": (0, b * 0.05 * sc, 0),
            "Spine": (-6 + b * 2, 0, 0), "Head": (-6 + b * 1.5, math.sin(ph) * 8, 0),
            "R_Shoulder": (-160, 0, -16), "R_Elbow": (-14, 0, 0),
            "L_Shoulder": (-20, 0, 22), "L_Elbow": (-68, 0, 0),
            "L_Hip": (-6, 0, 8), "L_Knee": (8, 0, 0), "R_Hip": (6, 0, -8), "R_Knee": (8, 0, 0),
        }

    p1 = [
        (0.0, {"hip_off": (0, -0.1 * sc, 0), "Spine": (8, -16, 0), "L_Shoulder": (-32, 0, 14), "L_Elbow": (-78, 0, 0), "R_Shoulder": (-26, 0, -14), "R_Elbow": (-72, 0, 0)}),
        (0.32, {"hip_off": (0, -0.12 * sc, 0.12 * sc), "Pelvis": (0, -24, 0), "Spine": (18, -22, 0), "Head": (-10, 36, 0), "L_Shoulder": (-92, 0, 6), "L_Elbow": (-6, 0, 0), "R_Shoulder": (18, 0, -16), "R_Elbow": (-86, 0, 0), "L_Hip": (-34, 0, 8), "L_Knee": (32, 0, 0), "R_Hip": (22, 0, -8), "R_Knee": (14, 0, 0)}),
        (1.0, a_idle(0)),
    ]
    p2 = [
        (0.0, {"hip_off": (0, -0.1 * sc, 0), "Spine": (10, 18, 0), "R_Shoulder": (-30, 0, -14), "R_Elbow": (-82, 0, 0), "L_Shoulder": (-26, 0, 14), "L_Elbow": (-70, 0, 0)}),
        (0.32, {"hip_off": (0, -0.14 * sc, 0.14 * sc), "Pelvis": (0, 28, 0), "Spine": (20, 24, 0), "Head": (-10, -40, 0), "R_Shoulder": (-92, 0, -6), "R_Elbow": (-6, 0, 0), "L_Shoulder": (18, 0, 16), "L_Elbow": (-86, 0, 0), "L_Hip": (-36, 0, 8), "L_Knee": (34, 0, 0), "R_Hip": (26, 0, -8), "R_Knee": (12, 0, 0)}),
        (1.0, a_idle(0)),
    ]
    p3 = [
        (0.0, {"hip_off": (0, -0.22 * sc, 0), "Pelvis": (0, 32, 0), "Spine": (24, 24, 0), "R_Shoulder": (20, 0, -14), "R_Elbow": (-86, 0, 0), "L_Hip": (-28, 0, 10), "L_Knee": (44, 0, 0), "R_Hip": (-10, 0, -10), "R_Knee": (42, 0, 0)}),
        (0.36, {"hip_off": (0, 0.16 * sc, 0.10 * sc), "Pelvis": (0, -34, 0), "Spine": (-14, -26, 0), "Head": (10, 38, 0), "R_Shoulder": (-140, 0, -18), "R_Elbow": (-28, 0, 0), "L_Hip": (-40, 0, 8), "L_Knee": (60, 0, 0), "R_Hip": (18, 0, -8), "R_Knee": (14, 0, 0)}),
        (1.0, a_idle(0)),
    ]
    kick = [
        (0.0, {"hip_off": (0, -0.08 * sc, 0), "Pelvis": (0, -20, 0), "R_Hip": (-36, 0, -8), "R_Knee": (70, 0, 0), "L_Hip": (-6, 0, 6), "L_Knee": (14, 0, 0), "L_Shoulder": (-24, 0, 20), "R_Shoulder": (-24, 0, -20)}),
        (0.34, {"hip_off": (0, 0.10 * sc, 0.06 * sc), "Pelvis": (-14, -46, 26), "Spine": (-10, 30, -14), "Head": (10, 20, 0), "R_Hip": (-90, 0, -30), "R_Knee": (4, 0, 0), "L_Hip": (10, 0, 8), "L_Knee": (14, 0, 0), "L_Shoulder": (-18, 0, 36), "R_Shoulder": (-18, 0, -36)}),
        (1.0, a_idle(0)),
    ]
    epunch = [
        (0.0, {"hip_off": (0, -0.18 * sc, -0.12 * sc), "Pelvis": (0, 34, 0), "Spine": (18, 26, 0), "R_Shoulder": (24, 0, -14), "R_Elbow": (-92, 0, 0), "L_Hip": (-34, 0, 10), "L_Knee": (44, 0, 0), "R_Hip": (20, 0, -10), "R_Knee": (30, 0, 0)}),
        (0.45, {"hip_off": (0, -0.10 * sc, 0.30 * sc), "Pelvis": (0, -28, 0), "Spine": (26, -24, 0), "R_Shoulder": (-92, 0, -4), "R_Elbow": (-4, 0, 0), "L_Hip": (-48, 0, 8), "L_Knee": (32, 0, 0), "R_Hip": (36, 0, -8), "R_Knee": (12, 0, 0)}),
        (1.0, a_idle(0)),
    ]
    kiblast = [
        (0.0, a_idle(0)),
        (0.25, {"hip_off": (0, -0.1 * sc, 0.06 * sc), "Spine": (14, 18, 0), "R_Shoulder": (-92, 0, -4), "R_Elbow": (-4, 0, 0), "L_Shoulder": (-20, 0, 16), "L_Elbow": (-76, 0, 0)}),
        (0.55, {"hip_off": (0, -0.1 * sc, 0.06 * sc), "Spine": (14, -18, 0), "L_Shoulder": (-92, 0, 4), "L_Elbow": (-4, 0, 0), "R_Shoulder": (-20, 0, -16), "R_Elbow": (-76, 0, 0)}),
        (1.0, a_idle(0)),
    ]
    trans = [
        (0.0, {"hip_off": (0, -0.25 * sc, 0), "Spine": (28, 0, 0), "Head": (12, 0, 0), "L_Shoulder": (-40, 0, 22), "L_Elbow": (-86, 0, 0), "R_Shoulder": (-40, 0, -22), "R_Elbow": (-86, 0, 0), "L_Hip": (-40, 0, 14), "L_Knee": (60, 0, 0), "R_Hip": (-40, 0, -14), "R_Knee": (60, 0, 0)}),
        (0.55, {"hip_off": (0, 0.14 * sc, 0), "Spine": (-22, 0, 0), "Head": (-26, 0, 0), "L_Shoulder": (22, 0, 48), "L_Elbow": (-40, 0, 0), "R_Shoulder": (22, 0, -48), "R_Elbow": (-40, 0, 0), "L_Hip": (-26, 0, 18), "L_Knee": (42, 0, 0), "R_Hip": (-26, 0, -18), "R_Knee": (42, 0, 0)}),
        (1.0, a_idle(0)),
    ]
    hurt = [
        (0.0, a_idle(0)),
        (0.28, {"hip_off": (0, -0.08 * sc, -0.14 * sc), "Pelvis": (-14, 10, 0), "Spine": (-20, 10, 0), "Head": (-22, -8, 0), "L_Shoulder": (18, 0, 32), "R_Shoulder": (18, 0, -32), "L_Hip": (-22, 0, 8), "L_Knee": (26, 0, 0), "R_Hip": (20, 0, -8), "R_Knee": (20, 0, 0)}),
        (1.0, a_idle(0)),
    ]
    kd = [
        (0.0, {"Pelvis": (-12, 0, 0), "Spine": (-18, 0, 0), "L_Shoulder": (0, 0, 28), "R_Shoulder": (0, 0, -28)}),
        (0.45, {"hip_off": (0, -0.8 * sc, -0.45 * sc), "Pelvis": (-56, 0, 0), "Spine": (-12, 0, 0), "L_Shoulder": (16, 0, 42), "R_Shoulder": (16, 0, -42), "L_Hip": (-32, 0, 8), "L_Knee": (44, 0, 0), "R_Hip": (-18, 0, -8), "R_Knee": (32, 0, 0)}),
        (0.85, {"hip_off": (0, -1.62 * sc, -0.7 * sc), "Pelvis": (-88, 0, 0), "Spine": (6, 0, 0), "Head": (10, 12, 0), "L_Shoulder": (12, 0, 38), "R_Shoulder": (12, 0, -38)}),
        (1.0, {"hip_off": (0, -1.65 * sc, -0.7 * sc), "Pelvis": (-90, 0, 0), "Spine": (4, 0, 0), "Head": (6, 14, 0), "L_Shoulder": (10, 0, 36), "R_Shoulder": (10, 0, -36)}),
    ]
    pick = [
        (0.0, a_idle(0)),
        (0.45, {"hip_off": (0, -0.68 * sc, 0.06 * sc), "Spine": (46, 0, 0), "Head": (-28, 0, 0), "R_Shoulder": (-82, 0, -10), "R_Elbow": (-18, 0, 0), "L_Hip": (-58, 0, 10), "L_Knee": (82, 0, 0), "R_Hip": (-30, 0, -10), "R_Knee": (68, 0, 0)}),
        (1.0, a_idle(0)),
    ]

    return [
        ("idle",            1.50, 30, True,  "STATE_IDLE",             a_idle,                         0.25),
        ("walk",            0.80, 30, True,  "STATE_WALK",             a_walk,                         0.25),
        ("run",             0.50, 30, True,  "STATE_RUN_DASH",         a_run,                          0.25),
        ("fly_idle",        1.35, 30, True,  "STATE_FLY_IDLE",         a_fly_idle,                     0.25),
        ("fly_move",        0.70, 30, True,  "STATE_FLY_MOVE",         a_fly_move,                     0.25),
        ("block",           0.80, 30, True,  "STATE_BLOCK",            a_block,                        0.50),
        ("punch_1",         0.38, 30, False, "STATE_MELEE_COMBO_1",    lambda u: eval_kfs(p1, u),      0.32),
        ("punch_2",         0.42, 30, False, "STATE_MELEE_COMBO_2",    lambda u: eval_kfs(p2, u),      0.32),
        ("punch_3",         0.55, 30, False, "STATE_MELEE_COMBO_3",    lambda u: eval_kfs(p3, u),      0.36),
        ("kick",            0.48, 30, False, "STATE_MELEE_KICK",       lambda u: eval_kfs(kick, u),    0.34),
        ("energy_punch",    0.68, 30, False, "STATE_SKILL_ENERGY",     lambda u: eval_kfs(epunch, u),  0.45),
        ("ki_charge",       0.70, 30, True,  "STATE_KI_CHARGE",        a_ki_charge,                    0.50),
        ("ki_blast",        0.46, 30, False, "STATE_KI_BLAST",         lambda u: eval_kfs(kiblast, u), 0.25),
        ("special_charge",  0.88, 30, True,  "STATE_SPECIAL_CHARGE",   a_special_charge,               0.50),
        ("special_fire",    0.75, 30, True,  "STATE_SPECIAL_FIRE",     a_special_fire,                 0.50),
        ("transform_ssj",   1.25, 30, False, "STATE_TRANSFORM",        lambda u: eval_kfs(trans, u),   0.55),
        ("hurt",            0.40, 30, False, "STATE_HURT",             lambda u: eval_kfs(hurt, u),    0.28),
        ("knockdown",       0.95, 30, False, "STATE_KNOCKDOWN_KO",     lambda u: eval_kfs(kd, u),      0.85),
        ("pickup_interact", 0.65, 30, False, "STATE_INTERACT_PICKUP",  lambda u: eval_kfs(pick, u),    0.45),
        ("power_pose",      1.00, 30, True,  "STATE_POWER_POSE",       a_ki_charge,                    0.50),
        ("victory",         1.20, 30, True,  "STATE_VICTORY_POSE",     a_victory,                      0.50),
    ]


# =====================================================================
# 5. EXPORT SELF-CONTAINED GLB 2.0 + PREVIEWS + VALIDATION
# =====================================================================
def export_character(name, out_dir, pos, nrm, uv, tris, atlas, joints, dims, preset="hero", vox_ctrs=None):
    os.makedirs(out_dir, exist_ok=True)
    prev_dir = os.path.join(out_dir, "previews")
    os.makedirs(prev_dir, exist_ok=True)

    j_idx = {jn: i for i, (jn, _, _) in enumerate(joints)}
    j_parent = {i: (None if p is None else j_idx[p]) for i, (_, p, _) in enumerate(joints)}
    j_pos = {i: np.array(jp, dtype=np.float64) for i, (_, _, jp) in enumerate(joints)}
    jidx, jwts = compute_standing_skin_weights(vox_ctrs if vox_ctrs is not None else pos, joints, dims)

    def solve(pose_dict):
        n = len(joints)
        wrot, wpos = [np.eye(3) for _ in range(n)], [np.zeros(3) for _ in range(n)]
        lt, lq = [np.zeros(3) for _ in range(n)], [np.array([0, 0, 0, 1], dtype=np.float64) for _ in range(n)]
        hip_off = np.array(pose_dict.get("hip_off", (0.0, 0.0, 0.0)), dtype=np.float64)
        cum_r = [np.eye(3) for _ in range(n)]
        for i, (jn, _, _) in enumerate(joints):
            p = j_parent[i]
            rx, ry, rz = pose_dict.get(jn, (0.0, 0.0, 0.0))
            dl = deg_rot(rx, ry, rz)
            if p is None:
                wrot[i] = dl; wpos[i] = j_pos[i] + hip_off; lt[i] = wpos[i].copy(); lr = dl
            else:
                wrot[i] = cum_r[p] @ dl
                off = j_pos[i] - j_pos[p]
                wpos[i] = wpos[p] + cum_r[p] @ off
                lt[i] = off.copy(); lr = cum_r[p].T @ wrot[i]
            cum_r[i] = wrot[i]
            q = R.from_matrix(lr).as_quat()
            if q[3] < 0: q = -q
            lq[i] = q
        wmat = []
        for i in range(n):
            M = np.eye(4, dtype=np.float64); M[:3, :3] = wrot[i]; M[:3, 3] = wpos[i]
            wmat.append(M)
        return lt, lq, wmat

    def skin_for_render(wmat):
        jmats = np.stack([wmat[i] @ np.block([[np.eye(3), -j_pos[i][:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]) for i in range(len(joints))], axis=0)
        N = pos.shape[0]
        ph = np.concatenate([pos.astype(np.float64), np.ones((N, 1))], axis=1)
        sp, sn = np.zeros((N, 3)), np.zeros((N, 3))
        for s in range(4):
            w = jwts[:, s : s + 1].astype(np.float64)
            if not np.any(w > 0): continue
            M = jmats[jidx[:, s]]
            sp += w * np.einsum("nij,nj->ni", M[:, :3, :], ph)
            sn += w * np.einsum("nij,nj->ni", M[:, :3, :3], nrm.astype(np.float64))
        ln = np.linalg.norm(sn, axis=1, keepdims=True); ln[ln < 1e-8] = 1.0
        return [(sp, sn / ln, uv.astype(np.float64), tris.astype(np.int32), atlas)]

    # Pack GLB binary buffers
    buf = bytearray()
    bvs, accs = [], []

    def append_bytes(raw):
        while len(buf) % 4 != 0: buf.append(0)
        off = len(buf); buf.extend(raw); return off

    def add_bv(raw, target=None):
        off = append_bytes(raw)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None: bv["target"] = target
        bvs.append(bv); return len(bvs) - 1

    def add_acc(arr, ct, at, target=None, minmax=False):
        arr = np.ascontiguousarray(arr)
        bv = add_bv(arr.tobytes(), target=target)
        acc = {"bufferView": bv, "componentType": ct, "count": int(arr.shape[0]), "type": at}
        if minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)] if arr.ndim > 1 else [float(arr.min())]
            acc["max"] = [float(x) for x in arr.max(axis=0)] if arr.ndim > 1 else [float(arr.max())]
        accs.append(acc); return len(accs) - 1

    png_buf = io.BytesIO()
    Image.fromarray(atlas, "RGB").save(png_buf, format="PNG")
    img_bv = add_bv(png_buf.getvalue())

    pos_acc = add_acc(pos, 5126, "VEC3", target=34962, minmax=True)
    nrm_acc = add_acc(nrm, 5126, "VEC3", target=34962)
    uv_acc = add_acc(uv, 5126, "VEC2", target=34962)
    ji_acc = add_acc(jidx, 5121, "VEC4", target=34962)
    jw_acc = add_acc(jwts, 5126, "VEC4", target=34962)
    ind_acc = add_acc(tris.ravel(), 5125, "SCALAR", target=34963)

    ibms = []
    for i in range(len(joints)):
        M = np.eye(4, dtype=np.float32); M[:3, 3] = -j_pos[i].astype(np.float32); ibms.append(M.T)
    ibm_acc = add_acc(np.stack(ibms, axis=0).reshape(len(joints), 16), 5126, "MAT4")

    nodes, ch_map = [], {i: [] for i in range(len(joints))}
    for i in range(len(joints)):
        if j_parent[i] is not None: ch_map[j_parent[i]].append(i)
    for i, (jn, _, _) in enumerate(joints):
        p = j_parent[i]
        t = j_pos[i] if p is None else (j_pos[i] - j_pos[p])
        nd = {"name": jn, "translation": [float(x) for x in t], "rotation": [0.0, 0.0, 0.0, 1.0]}
        if ch_map[i]: nd["children"] = ch_map[i]
        nodes.append(nd)
    mesh_nid = len(nodes)
    nodes.append({"name": f"{name}_VoxelMesh", "mesh": 0, "skin": 0})
    root_nid = len(nodes)
    nodes.append({"name": f"{name}_RigRoot", "children": [0, mesh_nid]})

    specs = build_anim_specs(dims["H"], preset=preset)
    animations, mapping, kf_renders = [], [], []
    center_y = dims["ymin"] + dims["H"] * 0.50
    sc_px = 148.0 / max(dims["H"], 1e-4)

    for (aname, dur, fps, loop, state, fn, kf_u) in specs:
        nframes = max(2, int(round(dur * fps)) + 1)
        times = np.linspace(0.0, dur, nframes, dtype=np.float32)
        t_acc = add_acc(times, 5126, "SCALAR", minmax=True)
        rt = {i: np.zeros((nframes, 4), dtype=np.float32) for i in range(len(joints))}
        pt = np.zeros((nframes, 3), dtype=np.float32)
        for fi in range(nframes):
            lt, lq, _ = solve(fn(fi / (nframes - 1)))
            pt[fi] = lt[0].astype(np.float32)
            for i in range(len(joints)): rt[i][fi] = lq[i].astype(np.float32)
        for i in range(len(joints)):
            for fi in range(1, nframes):
                if np.dot(rt[i][fi - 1], rt[i][fi]) < 0.0: rt[i][fi] = -rt[i][fi]
        samplers, channels = [], []
        for i in range(len(joints)):
            oa = add_acc(rt[i], 5126, "VEC4")
            si = len(samplers); samplers.append({"input": t_acc, "interpolation": "LINEAR", "output": oa})
            channels.append({"sampler": si, "target": {"node": i, "path": "rotation"}})
        pa = add_acc(pt, 5126, "VEC3")
        si = len(samplers); samplers.append({"input": t_acc, "interpolation": "LINEAR", "output": pa})
        channels.append({"sampler": si, "target": {"node": 0, "path": "translation"}})
        animations.append({"name": aname, "channels": channels, "samplers": samplers})

        _, _, wm = solve(fn(kf_u))
        c_pt = np.array([0.0, dims["ymin"] + dims["H"] * 0.16, -dims["H"] * 0.12]) if aname == "knockdown" else np.array([0.0, center_y, 0.0])
        im = render_parts(skin_for_render(wm), width=180, height=220, yaw_deg=35.0, pitch_deg=-24.0, center=c_pt, scale=sc_px * (0.82 if aname == "knockdown" else 1.0), bg=(24, 28, 40))
        dr = ImageDraw.Draw(im)
        dr.text((6, 4), aname, fill=(56, 189, 248))
        dr.text((6, 18), f"{dur:.2f}s {'LOOP' if loop else 'ONCE'}", fill=(180, 200, 235))
        kf_renders.append(im)
        mapping.append({"clip_name": aname, "buus_fury_state": state, "duration_sec": dur, "fps": fps, "frame_count": nframes, "loop": loop})

    # Nearest-neighbor sampler keeps retro pixel colors razor-sharp!
    out_g = {
        "asset": {"version": "2.0", "generator": "DBZ Recomp sprite2glb Framework v1.0"},
        "scene": 0, "scenes": [{"nodes": [root_nid]}], "nodes": nodes,
        "meshes": [{"name": f"{name}_Mesh", "primitives": [{"attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "TEXCOORD_0": uv_acc, "JOINTS_0": ji_acc, "WEIGHTS_0": jw_acc}, "indices": ind_acc, "material": 0}]}],
        "skins": [{"name": f"{name}_Skeleton", "skeleton": 0, "joints": list(range(len(joints))), "inverseBindMatrices": ibm_acc}],
        "materials": [{"name": f"{name}_Atlas", "doubleSided": True, "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.85}}],
        "textures": [{"sampler": 0, "source": 0}],
        "samplers": [{"magFilter": 9728, "minFilter": 9728, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": img_bv, "mimeType": "image/png"}],
        "accessors": accs, "bufferViews": bvs, "buffers": [{"byteLength": len(buf)}],
        "animations": animations,
    }
    jb = json.dumps(out_g, separators=(",", ":")).encode("utf-8")
    while len(jb) % 4 != 0: jb += b" "
    while len(buf) % 4 != 0: buf.append(0)
    total = 12 + 8 + len(jb) + 8 + len(buf)
    glb_path = os.path.join(out_dir, f"{name}_animated.glb")
    with open(glb_path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(jb), b"JSON"))
        f.write(jb)
        f.write(struct.pack("<I4s", len(buf), b"BIN\x00"))
        f.write(buf)

    map_path = os.path.join(out_dir, f"{name}_animation_mapping.json")
    with open(map_path, "w", encoding="utf-8") as f:
        json.dump({"character": name, "generator": "sprite2glb v1.0", "rig_bones": [j[0] for j in joints], "animations": mapping}, f, indent=2)

    # 4-view rest preview
    _, _, wm_rest = solve({})
    rp_rest = skin_for_render(wm_rest)
    views = [("front", 0, 0), ("side_R", -90, 0), ("back", 180, 0), ("iso_25d", 35, -24)]
    strip = Image.new("RGB", (4 * 200, 240), (24, 28, 40))
    for i, (lbl, yaw, pitch) in enumerate(views):
        im = render_parts(rp_rest, width=200, height=240, yaw_deg=yaw, pitch_deg=pitch, center=np.array([0, center_y, 0]), scale=sc_px * 1.15, bg=(24, 28, 40))
        ImageDraw.Draw(im).text((8, 6), lbl, fill=(56, 189, 248))
        strip.paste(im, (i * 200, 0))
    strip.save(os.path.join(prev_dir, f"{name}_4views.png"))

    # 7x3 animation sheet
    sheet = Image.new("RGB", (7 * 180, 3 * 220), (24, 28, 40))
    for i, im in enumerate(kf_renders):
        r, c = divmod(i, 7)
        sheet.paste(im, (c * 180, r * 220))
    sheet.save(os.path.join(prev_dir, f"{name}_animations_sheet.png"))

    # 2 showcase GIFs
    for sname in ("walk", "kick"):
        sp = [x for x in specs if x[0] == sname][0]
        frames = []
        for gi in range(10):
            u = gi / 10 if sp[3] else gi / 9
            _, _, wm = solve(sp[5](u))
            im = render_parts(skin_for_render(wm), width=180, height=210, yaw_deg=35.0, pitch_deg=-24.0, center=np.array([0, center_y, 0]), scale=sc_px * 1.05, bg=(24, 28, 40))
            ImageDraw.Draw(im).text((8, 6), f"{name}: {sname}", fill=(56, 189, 248))
            frames.append(im)
        frames[0].save(os.path.join(prev_dir, f"{name}_{sname}.gif"), save_all=True, append_images=frames[1:], duration=max(45, int(sp[1] * 1000 / 10)), loop=0)

    print(f"[sprite2glb] Saved {glb_path} ({total/1024:.1f} KiB, {len(pos)} verts, {len(tris)} tris, {len(animations)} clips, atlas={atlas.shape[0]}x{atlas.shape[1]})")
    return glb_path


def main():
    ap = argparse.ArgumentParser(description="Convert 2D 4-dir sprites into self-contained rigged animated 3D GLB.")
    ap.add_argument("--name", required=True, help="Output character name")
    ap.add_argument("--out", default=os.path.join(ROOT, "sprite2glb", "out"), help="Output directory")
    ap.add_argument("--rom-offset", help="Hex ROM offset of a Buu's Fury sprite array (e.g. 0x427450)")
    ap.add_argument("--front", help="Front view RGBA PNG path")
    ap.add_argument("--back", help="Back view RGBA PNG path")
    ap.add_argument("--side", help="Side view RGBA PNG path (nose pointing left)")
    ap.add_argument("--right", help="Optional opposite side PNG (defaults to mirrored --side)")
    ap.add_argument("--mode", choices=["visual_hull", "relief"], default="visual_hull")
    ap.add_argument("--depth", type=int, default=10, help="Extrusion depth (for relief mode)")
    ap.add_argument("--height", type=float, default=4.2, help="Normalized 3D height")
    ap.add_argument("--preset", choices=["hero", "bulky", "quick"], default="hero")
    args = ap.parse_args()

    if args.rom_offset:
        off = int(args.rom_offset, 0)
        F_raw, B_raw, SL_raw, SR_raw = decode_rom_array_4dir(off)
    elif args.front:
        F_raw = load_rgba(args.front)
        B_raw = load_rgba(args.back) if args.back else None
        SL_raw = load_rgba(args.side) if args.side else None
        SR_raw = load_rgba(args.right) if args.right else None
    else:
        ap.error("Provide either --rom-offset 0xXXXXXX or --front <path.png>.")

    V, F, B, SL, SR = build_voxel_volume(F_raw, B_raw, SL_raw, SR_raw, mode=args.mode, depth_px=args.depth)
    pos, nrm, uv, tris, atlas, vox_ctrs = mesh_voxels(V, F, B, SL, SR, target_height=args.height)
    joints, dims = build_auto_skeleton(pos)
    export_character(args.name, args.out, pos, nrm, uv, tris, atlas, joints, dims, preset=args.preset, vox_ctrs=vox_ctrs)


if __name__ == "__main__":
    main()
