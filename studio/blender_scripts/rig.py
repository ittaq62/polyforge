"""Automatic humanoid rig + animation retargeting (runs inside a background Blender).

Input : a finalized character GLB (Blender Z-up, front towards -Y, feet on z=0), in A-pose or T-pose.
Output: a GLB with
  * a game-engine skeleton named like the Unreal (UE4) mannequin:
      root > pelvis > spine_01 > spine_02 > spine_03 > neck_01 > head
                                          spine_03 > clavicle_l > upperarm_l > lowerarm_l > hand_l   (and _r)
               pelvis > thigh_l > calf_l > foot_l > ball_l                                         (and _r)
  * skin weights (bone heat on a clean voxel proxy, transferred to the real mesh, max 4 influences),
  * the chosen animations of the Quaternius Universal Animation Library 1 & 2 (CC0), retargeted.

Joints are found from the front silhouette of the character (2D runs analysis) plus the 3D surface
(depth of each joint), with human proportions as a fallback.
"""
import math
import os
import re
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as C  # noqa: E402

T0 = time.time()


def progress(x, msg=None):
    print(f"PROGRESS {x:.3f}", flush=True)
    if msg:
        print(f"STAGE {msg}", flush=True)


# ---------------------------------------------------------------------------------------------- skeleton
HIER = [  # (bone, parent)
    ("root", None), ("pelvis", "root"),
    ("spine_01", "pelvis"), ("spine_02", "spine_01"), ("spine_03", "spine_02"),
    ("neck_01", "spine_03"), ("head", "neck_01"),
    ("clavicle_l", "spine_03"), ("upperarm_l", "clavicle_l"), ("lowerarm_l", "upperarm_l"), ("hand_l", "lowerarm_l"),
    ("clavicle_r", "spine_03"), ("upperarm_r", "clavicle_r"), ("lowerarm_r", "upperarm_r"), ("hand_r", "lowerarm_r"),
    ("thigh_l", "pelvis"), ("calf_l", "thigh_l"), ("foot_l", "calf_l"), ("ball_l", "foot_l"),
    ("thigh_r", "pelvis"), ("calf_r", "thigh_r"), ("foot_r", "calf_r"), ("ball_r", "foot_r"),
]
ORDER = [b for b, _ in HIER]
PARENT = dict(HIER)

# bone Z axis (roll) like the UAL / UE skeletons
ROLL_AXIS = {
    "root": (0, 0, 1), "pelvis": (0, -1, 0), "spine_01": (0, -1, 0), "spine_02": (0, -1, 0), "spine_03": (0, -1, 0),
    "neck_01": (0, -1, 0), "head": (0, -1, 0),
    "clavicle": (0, 0, 1), "upperarm": (0, -1, 0), "lowerarm": (0, -1, 0), "hand": (0, -1, 0),
    "thigh": (0, 1, 0), "calf": (0, 1, 0), "foot": (0, 0, -1), "ball": (0, 0, 1),
}

# our bone -> bone of each animation library
UAL1_MAP = {
    "root": "root", "pelvis": "DEF-hips", "spine_01": "DEF-spine.001", "spine_02": "DEF-spine.002",
    "spine_03": "DEF-spine.003", "neck_01": "DEF-neck", "head": "DEF-head",
}
UAL2_MAP = {
    "root": "root", "pelvis": "pelvis", "spine_01": "spine_01", "spine_02": "spine_02", "spine_03": "spine_03",
    "neck_01": "neck_01", "head": "Head",
}
for s, S in (("l", "L"), ("r", "R")):
    UAL1_MAP.update({f"clavicle_{s}": f"DEF-shoulder.{S}", f"upperarm_{s}": f"DEF-upper_arm.{S}",
                     f"lowerarm_{s}": f"DEF-forearm.{S}", f"hand_{s}": f"DEF-hand.{S}",
                     f"thigh_{s}": f"DEF-thigh.{S}", f"calf_{s}": f"DEF-shin.{S}", f"foot_{s}": f"DEF-foot.{S}",
                     f"ball_{s}": f"DEF-toe.{S}"})
    UAL2_MAP.update({f"clavicle_{s}": f"clavicle_{s}", f"upperarm_{s}": f"upperarm_{s}",
                     f"lowerarm_{s}": f"lowerarm_{s}", f"hand_{s}": f"hand_{s}", f"thigh_{s}": f"thigh_{s}",
                     f"calf_{s}": f"calf_{s}", f"foot_{s}": f"foot_{s}", f"ball_{s}": f"ball_{s}"})
LIB_MAPS = {"ual1": UAL1_MAP, "ual2": UAL2_MAP}


# ---------------------------------------------------------------------------------------------- geometry
def surface_points(obj, n=400_000, seed=0):
    """Mesh vertices + area-uniform random samples on the triangles, in world space (N x 3)."""
    me = obj.data
    me.calc_loop_triangles()
    nv, nt = len(me.vertices), len(me.loop_triangles)
    co = np.empty(nv * 3, np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    mw = np.array(obj.matrix_world)
    co = co @ mw[:3, :3].T + mw[:3, 3]
    if nt == 0:
        return co
    tri = np.empty(nt * 3, np.int64)
    me.loop_triangles.foreach_get("vertices", tri)
    tri = tri.reshape(-1, 3)
    a, b, c = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if area.sum() <= 0:
        return co
    rng = np.random.default_rng(seed)
    idx = rng.choice(nt, size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = a[idx] + (b[idx] - a[idx]) * u[:, None] + (c[idx] - a[idx]) * v[:, None]
    return np.concatenate([co, pts])


def _dilate(g):
    o = g.copy()
    o[1:] |= g[:-1]
    o[:-1] |= g[1:]
    p = o.copy()
    p[:, 1:] |= o[:, :-1]
    p[:, :-1] |= o[:, 1:]
    return p


class Silhouette:
    """Front (XZ) silhouette as a boolean image: row = height, column = x."""

    def __init__(self, P, rows=240):
        self.zmin = float(P[:, 2].min())
        self.H = float(P[:, 2].max()) - self.zmin
        self.px = self.H / rows
        self.x0 = float(P[:, 0].min()) - 3 * self.px
        cols = int((float(P[:, 0].max()) - self.x0) / self.px) + 4
        g = np.zeros((rows + 2, cols), bool)
        iz = np.clip(((P[:, 2] - self.zmin) / self.px).astype(int), 0, rows + 1)
        ix = np.clip(((P[:, 0] - self.x0) / self.px).astype(int), 0, cols - 1)
        g[iz, ix] = True
        self.g = ~_dilate(~_dilate(g))  # closing: fills sampling holes, keeps real gaps
        self.rows, self.cols = self.g.shape
        self._runs = {}

    def z(self, r):
        return self.zmin + (r + 0.5) * self.px

    def x(self, c):
        return self.x0 + (c + 0.5) * self.px

    def row(self, z):
        return int(np.clip((z - self.zmin) / self.px, 0, self.rows - 1))

    def col(self, x):
        return int(np.clip((x - self.x0) / self.px, 0, self.cols - 1))

    def runs(self, r):
        if r not in self._runs:
            line = np.concatenate([[0], self.g[r].astype(np.int8), [0]])
            d = np.diff(line)
            self._runs[r] = list(zip(np.where(d == 1)[0].tolist(), (np.where(d == -1)[0] - 1).tolist()))
        return self._runs[r]

    def run_at(self, r, c):
        for a, b in self.runs(r):
            if a <= c <= b:
                return (a, b)
        return None


def _overlap(a, b, tol=1):
    return a[0] <= b[1] + tol and a[1] >= b[0] - tol


def _mid(run):
    return 0.5 * (run[0] + run[1])


class Detector:
    def __init__(self, P):
        self.P = P
        self.S = Silhouette(P)
        self.H = self.S.H
        self.z0 = self.S.zmin
        self.warn = []
        top = P[P[:, 2] > self.z0 + 0.88 * self.H]
        self.cx = float(np.median(top[:, 0])) if len(top) > 50 else 0.5 * (P[:, 0].min() + P[:, 0].max())
        self.c = self.S.col(self.cx)

    # ---- depth (y) of a joint: middle of the front / back surfaces around (x, z)
    def y_at(self, x, z, rx=None, rz=None, default=None):
        P = self.P
        rx = rx or 0.025 * self.H
        rz = rz or 0.015 * self.H
        for _ in range(4):
            m = (np.abs(P[:, 0] - x) < rx) & (np.abs(P[:, 2] - z) < rz)
            if m.sum() >= 30:
                ys = P[m, 1]
                lo, hi = np.percentile(ys, 2), np.percentile(ys, 98)
                return float(0.5 * (lo + hi))
            rx, rz = rx * 1.8, rz * 1.8
        return default if default is not None else float(np.median(P[:, 1]))

    def width_at(self, r):
        run = self.S.run_at(r, self.c)
        return (run[1] - run[0] + 1) * self.S.px if run else 0.0

    # ---- crotch: first row (from the ground) where the centre column is filled
    def find_crotch(self):
        S, c = self.S, self.c
        for r in range(S.row(self.z0 + 0.02 * self.H), S.row(self.z0 + 0.8 * self.H)):
            if S.g[r, max(0, c - 1):c + 2].all():
                return r
        return None

    def track_leg(self, r_crotch, side):
        S, c = self.S, self.c
        centers, runs = {}, {}
        prev = None
        for r in range(r_crotch - 1, -1, -1):
            rr = S.runs(r)
            if prev is None:
                cand = [u for u in rr if (u[0] > c if side > 0 else u[1] < c)]
                cand.sort(key=lambda u: abs(_mid(u) - c))
            else:
                cand = [u for u in rr if _overlap(u, prev)]
                cand.sort(key=lambda u: -(min(u[1], prev[1]) - max(u[0], prev[0])))
            if not cand:
                break
            prev = cand[0]
            centers[r] = S.x(_mid(prev))
            runs[r] = prev
        return centers, runs

    def inner_run(self, r, side, leg_runs):
        """Body run used as the inner boundary on a row: the torso, or the leg below the crotch."""
        if r in leg_runs.get(side, {}):
            return leg_runs[side][r]
        return self.S.run_at(r, self.c)

    def arm_chain(self, side, r_lo, r_hi, leg_runs):
        """Vertical chain of runs separated from the body on one side (an arm hanging in A-pose)."""
        S = self.S
        chains = []  # each: list of (r, run), top to bottom
        active = []
        for r in range(r_hi, r_lo - 1, -1):
            body = self.inner_run(r, side, leg_runs)
            if body is None:
                sides = [u for u in S.runs(r) if (_mid(u) > self.c if side > 0 else _mid(u) < self.c)]
            elif side > 0:
                sides = [u for u in S.runs(r) if u[0] > body[1]]
            else:
                sides = [u for u in S.runs(r) if u[1] < body[0]]
            new_active = []
            used = set()
            for ch in active:
                last = ch[-1][1]
                cand = [u for u in sides if _overlap(u, last) and u not in used]
                if cand:
                    u = max(cand, key=lambda u: min(u[1], last[1]) - max(u[0], last[0]))
                    used.add(u)
                    ch.append((r, u))
                    new_active.append(ch)
                else:
                    chains.append(ch)
            for u in sides:
                if u not in used:
                    new_active.append([(r, u)])
            active = new_active
        chains.extend(active)
        return chains

    def detect(self):
        S, H, z0, cx = self.S, self.H, self.z0, self.cx
        J = {}
        info = {"pose": "A", "legs": "detected", "arms": {}}

        # ------------------------------------------------ legs / crotch
        r_crotch = self.find_crotch()
        legs_ok = r_crotch is not None and S.z(r_crotch) - z0 > 0.18 * H
        leg_centers, leg_runs = {}, {}
        if legs_ok:
            for side in (1, -1):
                leg_centers[side], leg_runs[side] = self.track_leg(r_crotch, side)
                if len(leg_centers[side]) < 0.12 * H / S.px:
                    legs_ok = False
        if not legs_ok:
            info["legs"] = "estimated"
            self.warn.append("Jambes non séparées (robe, manteau long ?) : jambes placées selon les proportions.")
            crotch_z = z0 + 0.46 * H
            r_crotch = S.row(crotch_z)
            leg_runs = {1: {}, -1: {}}
        else:
            crotch_z = S.z(r_crotch)

        # ------------------------------------------------ arms
        torso_top = S.row(z0 + 0.95 * H)
        arms = {}
        for side in (1, -1):
            chains = self.arm_chain(side, 0, torso_top, leg_runs)
            good = []
            for ch in chains:
                top_r, bot_r = ch[0][0], ch[-1][0]
                if top_r < r_crotch - 0.05 * H / S.px or top_r > S.row(z0 + 0.93 * H):
                    continue
                if (top_r - bot_r) * S.px < 0.08 * H:
                    continue
                good.append(ch)
            if good:
                ch = max(good, key=lambda ch: (ch[0][0] - ch[-1][0]))
                arms[side] = ("A", ch)
            else:
                arms[side] = None

        # T-pose / raised arms: the body run gets much wider than the waist somewhere above the crotch
        waist_rows = range(r_crotch + 1, min(S.rows - 1, r_crotch + int(0.12 * H / S.px)))
        waist = [self.width_at(r) for r in waist_rows if self.width_at(r) > 0]
        waist_w = float(np.median(waist)) if waist else 0.25 * H
        for side in (1, -1):
            if arms[side] is not None:
                continue
            best_r, best_ext = None, 0.0
            for r in range(r_crotch + 1, S.row(z0 + 0.93 * H)):
                run = S.run_at(r, self.c)
                if not run:
                    continue
                ext = (S.x(run[1]) - cx) if side > 0 else (cx - S.x(run[0]))
                if ext > best_ext:
                    best_r, best_ext = r, ext
            if best_r is not None and best_ext > 1.6 * waist_w:
                arms[side] = ("T", best_r)

        # ------------------------------------------------ neck / head
        armpit_rows = []
        for side in (1, -1):
            a = arms.get(side)
            if a and a[0] == "A":
                armpit_rows.append(a[1][0][0] + 1)
        armpit_z = S.z(int(np.mean(armpit_rows))) if armpit_rows else crotch_z + 0.52 * (H + z0 - crotch_z)
        mid_r = S.row(0.5 * (armpit_z + z0 + H))
        top_r = S.row(z0 + 0.985 * H)
        rows = list(range(mid_r, top_r))
        widths = [self.width_at(r) for r in rows]
        if rows and max(widths) > 0:
            head_r = rows[int(np.argmax(widths))]
            head_w = max(widths)
            cand = list(range(S.row(armpit_z) + 1, head_r))
            if cand:
                cw = [self.width_at(r) for r in cand]
                neck_r = cand[int(np.argmin(cw))]
                neck_w = min(cw)
            else:
                neck_r, neck_w = head_r, head_w
            if neck_w > 0.85 * head_w or neck_r == head_r:
                neck_z = armpit_z + 0.5 * (S.z(head_r) - armpit_z)
                self.warn.append("Cou peu visible : position du cou estimée.")
            else:
                neck_z = S.z(neck_r)
        else:
            neck_z = armpit_z + 0.5 * (z0 + H - armpit_z)

        # ------------------------------------------------ shoulders + arm joints
        sh_z_list = []
        for side in (1, -1):
            sfx = "l" if side > 0 else "r"
            a = arms.get(side)
            if a and a[0] == "A":
                ch = a[1]
                top_r = ch[0][0]
                body = self.inner_run(top_r, side, leg_runs) or (self.c, self.c)
                T = S.x(body[1] + 0.5) if side > 0 else S.x(body[0] - 0.5)
                # arm axis from the chain centres (top part)
                pts = [(S.x(_mid(u)), S.z(r)) for r, u in ch]
                n_fit = max(3, len(pts) // 3)
                (x1, zA), (x2, zB) = pts[0], pts[min(n_fit, len(pts) - 1)]
                dx, dz = x2 - x1, zA - zB
                alpha = math.atan2(abs(dx), max(dz, 1e-6))  # angle from vertical
                wtop = np.mean([(u[1] - u[0] + 1) * S.px for _, u in ch[:n_fit]])
                r_arm = max(0.012 * H, 0.5 * wtop * math.cos(alpha))
                sh_z = S.z(top_r + 1) + min(max(r_arm / max(math.sin(alpha), 0.3), 0.02 * H), 0.1 * H)
                sh_z = min(sh_z, neck_z - 0.03 * H)
                sh_x = T + side * 0.1 * r_arm
                path = [(sh_x, sh_z)] + pts
                info["arms"][sfx] = {"mode": "A", "angle_deg": round(math.degrees(alpha), 1)}
            elif a and a[0] == "T":
                r_arm_row = a[1]
                # columns from the torso edge outward, tracking the arm's vertical run
                body_r = max(r_crotch + 1, r_arm_row - int(0.1 * H / S.px))
                body = S.run_at(body_r, self.c) or (self.c - 1, self.c + 1)
                T = S.x(body[1]) if side > 0 else S.x(body[0])
                c_start = S.col(T + side * 0.03 * H)
                c_end = S.cols - 1 if side > 0 else 0
                pts, prev = [], None
                for cc in range(c_start, c_end + side, side):
                    col = np.concatenate([[0], S.g[:, cc].astype(np.int8), [0]])
                    d = np.diff(col)
                    vruns = list(zip(np.where(d == 1)[0].tolist(), (np.where(d == -1)[0] - 1).tolist()))
                    vruns = [v for v in vruns if v[1] > r_crotch]
                    if prev is None:
                        cand = [v for v in vruns if v[0] <= r_arm_row + 2 and v[1] >= r_arm_row - 2] or \
                               sorted(vruns, key=lambda v: abs(_mid(v) - r_arm_row))[:1]
                    else:
                        cand = [v for v in vruns if _overlap(v, prev)]
                    if not cand:
                        break
                    prev = cand[0]
                    pts.append((S.x(cc), S.z(_mid(prev))))
                if len(pts) < 3:
                    arms[side] = None
                else:
                    sh_x = T + side * 0.02 * H
                    sh_z = min(pts[0][1], neck_z - 0.03 * H)
                    path = [(sh_x, sh_z)] + pts
                    info["arms"][sfx] = {"mode": "T"}
                    info["pose"] = "T"
            if not arms.get(side):
                # arms glued to the body or not found: hang them along the torso
                self.warn.append(f"Bras {'gauche' if side > 0 else 'droit'} non détaché du corps : position estimée.")
                sh_z = crotch_z + 0.66 * (z0 + H - crotch_z)
                rr = S.run_at(S.row(sh_z - 0.05 * H), self.c)
                T = (S.x(rr[1]) if side > 0 else S.x(rr[0])) if rr else cx + side * 0.12 * H
                sh_x = T - side * 0.03 * H
                L = 0.42 * H
                path = [(sh_x, sh_z), (sh_x + side * 0.04 * H, sh_z - L)]
                info["arms"][sfx] = {"mode": "estimated"}
            # arc-length positions along the path, capped to a plausible arm length
            pts2 = np.array(path)
            seg = np.linalg.norm(np.diff(pts2, axis=0), axis=1)
            cum = np.concatenate([[0], np.cumsum(seg)])
            L = cum[-1]
            L_max = 1.6 * max(sh_z - crotch_z, 0.2 * H)
            if L > L_max:
                self.warn.append("Bras très long (objet tenu en main ?) : longueur du bras limitée.")
                L = L_max

            def along(f):
                t = f * L
                i = int(np.searchsorted(cum, t, side="right") - 1)
                i = min(max(i, 0), len(pts2) - 2)
                k = (t - cum[i]) / max(seg[i], 1e-9)
                return pts2[i] + (pts2[i + 1] - pts2[i]) * min(max(k, 0.0), 1.0)

            sh = Vector((sh_x, self.y_at(sh_x, sh_z), sh_z))
            el2, wr2, tip2 = along(0.40), along(0.72), along(1.0)
            el = Vector((el2[0], self.y_at(el2[0], el2[1]) + 0.006 * H, el2[1]))
            wr = Vector((wr2[0], self.y_at(wr2[0], wr2[1]), wr2[1]))
            tip = Vector((tip2[0], self.y_at(tip2[0], tip2[1], default=wr.y), tip2[1]))
            J[f"upperarm_{sfx}"] = sh
            J[f"lowerarm_{sfx}"] = el
            J[f"hand_{sfx}"] = wr
            J[f"hand_{sfx}_tail"] = wr + (tip - wr) * 0.85
            sh_z_list.append(sh_z)

        sh_z = float(np.mean(sh_z_list))
        if neck_z < sh_z + 0.03 * H:
            neck_z = sh_z + 0.03 * H

        # ------------------------------------------------ spine
        hip_z = crotch_z + 0.14 * (sh_z - crotch_z)
        n0 = max(armpit_z + 0.7 * (neck_z - armpit_z), sh_z + 0.02 * H)
        n0 = min(n0, neck_z - 0.005 * H)
        head_mask = np.abs(self.P[:, 0] - cx) < 0.12 * H
        top_z = float(self.P[head_mask, 2].max()) if head_mask.any() else z0 + H
        hb = neck_z + 0.12 * (top_z - neck_z)
        hb = max(hb, n0 + 0.02 * H)
        L = n0 - hip_z

        def spine_pt(z):
            r = S.row(z)
            run = S.run_at(r, self.c)
            half = 0.5 * (run[1] - run[0] + 1) * S.px if run else 0.1 * H
            return Vector((cx, self.y_at(cx, z, rx=0.5 * half), z))

        J["pelvis"] = spine_pt(hip_z - 0.03 * L)
        J["spine_01"] = spine_pt(hip_z + 0.18 * L)
        J["spine_02"] = spine_pt(hip_z + 0.44 * L)
        J["spine_03"] = spine_pt(hip_z + 0.69 * L)
        J["neck_01"] = spine_pt(n0)
        J["head"] = spine_pt(hb)
        J["head_tail"] = Vector((cx, J["head"].y, hb + 0.85 * (top_z - hb)))

        for side in (1, -1):
            sfx = "l" if side > 0 else "r"
            sh = J[f"upperarm_{sfx}"]
            J[f"clavicle_{sfx}"] = Vector((cx + side * 0.015 * H, J["spine_03"].y - 0.02 * H, sh.z + 0.012 * H))

        # ------------------------------------------------ legs
        P = self.P
        for side in (1, -1):
            sfx = "l" if side > 0 else "r"
            cen = leg_centers.get(side) or {}

            def leg_x(z, default):
                r = S.row(z)
                if r in cen:
                    return cen[r]
                if cen:
                    rr = min(cen, key=lambda k: abs(k - r))
                    if abs(rr - r) * S.px < 0.05 * H:
                        return cen[rr]
                return default

            hip_x = leg_x(crotch_z - 0.03 * H, cx + side * 0.055 * H)
            # foot region: points of that side close to the ground
            side_m = (P[:, 0] - cx) * side > 0.005 * H
            foot = P[side_m & (P[:, 2] < z0 + 0.03 * H)]
            if len(foot) > 50:
                y_tip, y_heel = float(np.percentile(foot[:, 1], 1)), float(np.percentile(foot[:, 1], 99))
                foot_x = float(np.median(foot[:, 0]))
                L_foot = y_heel - y_tip
                ankle_z = None
                for k in range(1, 30):
                    zz = z0 + k * 0.005 * H
                    sl = P[side_m & (np.abs(P[:, 2] - zz) < 0.004 * H) & (np.abs(P[:, 0] - foot_x) < 0.08 * H)]
                    if len(sl) > 20:
                        ext = np.percentile(sl[:, 1], 98) - np.percentile(sl[:, 1], 2)
                        if ext < 0.55 * L_foot:
                            ankle_z = zz * 0.85 + z0 * 0.15
                            break
                ankle_z = min(max(ankle_z or z0 + 0.055 * H, z0 + 0.03 * H), z0 + 0.12 * H)
            else:
                foot_x = hip_x
                y_tip = self.y_at(hip_x, z0 + 0.02 * H) - 0.06 * H
                y_heel = y_tip + 0.14 * H
                ankle_z = z0 + 0.055 * H
                self.warn.append("Pied non trouvé : position estimée.")
            knee_z = ankle_z + 0.51 * (hip_z - ankle_z)
            knee_x = leg_x(knee_z, 0.5 * (hip_x + foot_x))
            ankle_x = leg_x(ankle_z + 0.02 * H, foot_x)
            thigh = Vector((hip_x, J["pelvis"].y, hip_z))
            knee = Vector((knee_x, self.y_at(knee_x, knee_z) - 0.008 * H, knee_z))
            ank_y = self.y_at(ankle_x, ankle_z + 0.04 * H, rz=0.02 * H)
            ankle = Vector((ankle_x, ank_y, ankle_z))
            ball_z = max(z0 + 0.15 * (ankle_z - z0), z0 + 0.008 * H)
            ball = Vector((foot_x, y_tip + 0.28 * (y_heel - y_tip), ball_z))
            ball = Vector((foot_x, min(ball.y, ankle.y - 0.02 * H), ball_z))
            tip = Vector((foot_x, y_tip, ball_z))
            J[f"thigh_{sfx}"], J[f"calf_{sfx}"], J[f"foot_{sfx}"] = thigh, knee, ankle
            J[f"ball_{sfx}"], J[f"ball_{sfx}_tail"] = ball, tip

        info["crotch_z"] = round(crotch_z - z0, 4)
        info["armpit_z"] = round(armpit_z - z0, 4)
        info["neck_z"] = round(neck_z - z0, 4)
        info["height"] = round(H, 4)
        return J, info


# ---------------------------------------------------------------------------------------------- armature
def build_armature(J, H, name="Armature"):
    arm_data = bpy.data.armatures.new(name)
    arm = bpy.data.objects.new(name, arm_data)
    bpy.context.scene.collection.objects.link(arm)
    C.select_only([arm])
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def tail_of(b):
        children = {"pelvis": "spine_01", "spine_01": "spine_02", "spine_02": "spine_03", "spine_03": "neck_01",
                    "neck_01": "head", "upperarm_l": "lowerarm_l", "lowerarm_l": "hand_l",
                    "upperarm_r": "lowerarm_r", "lowerarm_r": "hand_r", "clavicle_l": "upperarm_l",
                    "clavicle_r": "upperarm_r", "thigh_l": "calf_l", "calf_l": "foot_l", "foot_l": "ball_l",
                    "thigh_r": "calf_r", "calf_r": "foot_r", "foot_r": "ball_r"}
        if b in children:
            return J[children[b]]
        if b == "root":
            return Vector((0, 0.25 * H, 0))
        return J[f"{b}_tail"]

    for b, parent in HIER:
        bone = eb.new(b)
        bone.head = Vector((0, 0, 0)) if b == "root" else J[b]
        t = tail_of(b)
        if (t - bone.head).length < 0.005 * H:  # degenerate: give it a small length upwards
            t = bone.head + Vector((0, 0, 0.02 * H))
        bone.tail = t
        if parent:
            bone.parent = eb[parent]
            bone.use_connect = False
        key = b if b in ROLL_AXIS else b.rsplit("_", 1)[0]
        bone.align_roll(Vector(ROLL_AXIS[key]))
        bone.use_deform = b != "root"
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    arm.data.display_type = "STICK"
    arm.show_in_front = True
    return arm


# ---------------------------------------------------------------------------------------------- skinning
def skin(obj, arm, H):
    """Bone heat on a watertight voxel proxy, then transfer of the weights to the real mesh."""
    proxy = obj.copy()
    proxy.data = obj.data.copy()
    proxy.name = "WeightProxy"
    bpy.context.scene.collection.objects.link(proxy)
    proxy.vertex_groups.clear()
    for m in list(proxy.modifiers):
        proxy.modifiers.remove(m)
    C.select_only([proxy])
    rem = proxy.modifiers.new("Remesh", "REMESH")
    rem.mode = "VOXEL"
    rem.voxel_size = H / 130.0
    rem.adaptivity = 0.0
    bpy.ops.object.modifier_apply(modifier=rem.name)
    nf = len(proxy.data.polygons)
    if nf > 50_000:
        dec = proxy.modifiers.new("Decimate", "DECIMATE")
        dec.ratio = 50_000 / nf
        bpy.ops.object.modifier_apply(modifier=dec.name)
    progress(0.35, "Calcul des poids (bone heat)")
    C.select_only([proxy, arm], active=arm)
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")

    # transfer to the real mesh
    obj.vertex_groups.clear()
    for b in arm.data.bones:
        if b.use_deform:
            obj.vertex_groups.new(name=b.name)
    C.select_only([obj])
    dt = obj.modifiers.new("WeightTransfer", "DATA_TRANSFER")
    dt.object = proxy
    dt.use_vert_data = True
    dt.data_types_verts = {"VGROUP_WEIGHTS"}
    dt.vert_mapping = "POLYINTERP_NEAREST"
    dt.layers_vgroup_select_src = "ALL"
    dt.layers_vgroup_select_dst = "NAME"
    bpy.ops.object.modifier_move_to_index(modifier=dt.name, index=0)
    bpy.ops.object.modifier_apply(modifier=dt.name)
    bpy.data.objects.remove(proxy, do_unlink=True)

    fixed = fix_unweighted(obj, arm)
    reach = limit_limb_reach(obj, arm, H)
    C.select_only([obj])
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
    bpy.ops.object.vertex_group_clean(group_select_mode="ALL", limit=0.001)

    obj.parent = arm
    obj.matrix_parent_inverse = arm.matrix_world.inverted()
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    used = {g.name for g in obj.vertex_groups}
    empty = [b.name for b in arm.data.bones if b.use_deform and not _group_has_weights(obj, b.name)]
    return {"unweighted_fixed": fixed, "bones_without_weights": empty, "groups": len(used), "reach_limited": reach}


# how far (x character height) the surface driven by a limb bone can be from it: a limb in clothes or armour
# stays inside; a cape, a long coat or a skirt that touched the limb in the voxel proxy is further
LIMB_REACH = {"thigh": 0.09, "calf": 0.07, "foot": 0.07, "ball": 0.06,
              "upperarm": 0.065, "lowerarm": 0.055, "hand": 0.065}
# arms only: an offset towards the back (+Y) counts this much more, since a cape hangs right behind the hands
# (a leg's calf and a boot's heel are behind their bones too, so legs keep a round reach)
BACK_FACTOR = {"upperarm": 1.6, "lowerarm": 1.6, "hand": 1.6}
TORSO = ("pelvis", "spine_01", "spine_02", "spine_03")


def _segment_distance(co, h, t, back=1.0):
    ab = t - h
    tt = np.clip(((co - h) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
    off = co - (h + tt[:, None] * ab)
    if back != 1.0:
        off[:, 1] = np.where(off[:, 1] > 0, off[:, 1] * back, off[:, 1])
    return np.linalg.norm(off, axis=1)


def limit_limb_reach(obj, arm, H):
    """Weight of an arm or leg bone on vertices far from that limb goes to the nearest torso bone.

    Hands and arms resting against the body are fused with the cape, the coat or the skirt in the voxel proxy,
    so bone heat lets a hand drive half a cape: it then stretches like a sheet at every step. Between 1x and
    1.6x the reach the weight fades out, so the limb itself keeps a smooth border."""
    me = obj.data
    nv = len(me.vertices)
    names = [g.name for g in obj.vertex_groups]
    W = _weights_matrix(obj)
    co = np.empty(nv * 3, np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    mw = np.array(obj.matrix_world)
    co = co @ mw[:3, :3].T + mw[:3, 3]
    am = np.array(arm.matrix_world)
    seg = {}
    for b in arm.data.bones:
        if b.name in names:
            seg[b.name] = (am[:3, :3] @ np.array(b.head_local) + am[:3, 3], am[:3, :3] @ np.array(b.tail_local) + am[:3, 3])
    torso = [n for n in TORSO if n in seg]
    if not torso:
        return {}
    d_torso = np.stack([_segment_distance(co, *seg[n]) for n in torso], axis=1)
    nearest_torso = np.array([names.index(n) for n in torso])[d_torso.argmin(axis=1)]
    before = W.copy()
    moved_info = {}
    for name, (h, t) in seg.items():
        kind = name.rsplit("_", 1)[0]
        if kind not in LIMB_REACH:
            continue
        j = names.index(name)
        r = LIMB_REACH[kind] * H
        f = np.clip((_segment_distance(co, h, t, BACK_FACTOR.get(kind, 1.0)) - r) / (0.6 * r), 0, 1)
        moved = W[:, j] * f
        if moved.max() <= 1e-4:
            continue
        W[:, j] -= moved
        np.add.at(W, (np.arange(nv), nearest_torso), moved)
        moved_info[name] = int((moved > 0.05).sum())
    changed = np.where(np.abs(W - before).max(axis=1) > 1e-6)[0]
    for j, name in enumerate(names):
        col = W[changed, j]
        vg = obj.vertex_groups[name]
        keep = changed[col > 1e-4]
        drop = changed[col <= 1e-4]
        for v, w in zip(keep.tolist(), col[col > 1e-4].tolist()):
            vg.add([v], float(w), "REPLACE")
        if len(drop):
            vg.remove(drop.tolist())
    return moved_info


def _weights_matrix(obj):
    me = obj.data
    nv = len(me.vertices)
    idx = {g.index: i for i, g in enumerate(obj.vertex_groups)}
    W = np.zeros((nv, len(idx)), np.float32)
    for v in me.vertices:
        for ge in v.groups:
            j = idx.get(ge.group)
            if j is not None:
                W[v.index, j] = ge.weight
    return W


def _group_has_weights(obj, name):
    g = obj.vertex_groups.get(name)
    if g is None:
        return False
    gi = g.index
    for v in obj.data.vertices:
        for ge in v.groups:
            if ge.group == gi and ge.weight > 0.01:
                return True
    return False


def fix_unweighted(obj, arm):
    """Vertices left without weight go to the nearest bone segment."""
    me = obj.data
    nv = len(me.vertices)
    tot = np.zeros(nv, np.float32)
    for v in me.vertices:
        s = 0.0
        for ge in v.groups:
            s += ge.weight
        tot[v.index] = s
    bad = np.where(tot < 1e-4)[0]
    if len(bad) == 0:
        return 0
    co = np.empty(nv * 3, np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)[bad]
    mw = np.array(obj.matrix_world)
    co = co @ mw[:3, :3].T + mw[:3, 3]
    bones = [b for b in arm.data.bones if b.use_deform]
    best_d = np.full(len(bad), np.inf)
    best_b = np.zeros(len(bad), np.int64)
    for i, b in enumerate(bones):
        h, t = np.array(b.head_local), np.array(b.tail_local)
        ab = t - h
        tt = np.clip(((co - h) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        d = np.linalg.norm(co - (h + tt[:, None] * ab), axis=1)
        m = d < best_d
        best_d[m] = d[m]
        best_b[m] = i
    for i, b in enumerate(bones):
        ids = bad[best_b == i].tolist()
        if ids:
            obj.vertex_groups[b.name].add(ids, 1.0, "REPLACE")
    return int(len(bad))


# ---------------------------------------------------------------------------------------------- retarget
def import_source(path):
    before_actions = set(bpy.data.actions)
    objs = C.import_glb(path)
    src = next(o for o in objs if o.type == "ARMATURE")
    for o in objs:
        if o.type != "ARMATURE":
            bpy.data.objects.remove(o, do_unlink=True)
    acts = {}
    for a in bpy.data.actions:
        if a not in before_actions:
            key = re.sub(r"\.\d{3}$", "", a.name)
            a.name = "SRC_" + key  # keep the clean names free for the retargeted clips
            acts[key] = a
    if src.animation_data:
        src.animation_data.action = None
    for pb in src.pose.bones:
        pb.matrix_basis = Matrix()
    return src, acts


def assign_action(obj, action):
    ad = obj.animation_data or obj.animation_data_create()
    ad.action = action
    if hasattr(ad, "action_slot") and getattr(action, "slots", None) is not None:
        if ad.action_slot is None and len(action.slots):
            ad.action_slot = action.slots[0]
    return ad


class Retargeter:
    def __init__(self, src, bone_map, tgt):
        self.src, self.tgt, self.map = src, tgt, bone_map
        sw = src.matrix_world
        self.src_rest = {}
        for b, sb in bone_map.items():
            bone = src.data.bones[sb]
            m = sw @ bone.matrix_local
            self.src_rest[b] = (m.to_3x3().normalized().to_quaternion(), m.to_translation(),
                                (sw.to_3x3() @ (bone.tail_local - bone.head_local)).normalized())
        self.tgt_rest = {b.name: b.matrix_local.copy() for b in tgt.data.bones}
        self.tgt_rest_inv = {k: v.inverted_safe() for k, v in self.tgt_rest.items()}
        self.tgt_rest_q = {k: v.to_3x3().normalized().to_quaternion() for k, v in self.tgt_rest.items()}
        self.k_inv = {}
        for b in ORDER:
            bone = tgt.data.bones[b]
            d_t = (bone.tail_local - bone.head_local).normalized()
            d_s = self.src_rest[b][2]
            self.k_inv[b] = d_t.rotation_difference(d_s)  # rotates the target rest direction onto the source one
        # hips translation scale: ratio of pelvis heights
        hs = self.src_rest["pelvis"][1].z
        ht = self.tgt_rest["pelvis"].to_translation().z
        self.k = ht / hs if hs > 1e-6 else 1.0

    def bake(self, action, name, scene):
        src, tgt = self.src, self.tgt
        assign_action(src, action)
        start, end = action.frame_range
        n = max(1, int(round(end - start)))
        new = bpy.data.actions.new(name)
        assign_action(tgt, new)
        prev_q = {}
        sw = src.matrix_world
        for i in range(n + 1):
            t = start + (end - start) * i / n
            fi = int(math.floor(t))
            scene.frame_set(fi, subframe=t - fi)
            M = {}
            for b in ORDER:
                spb = src.pose.bones[self.map[b]]
                sp = sw @ spb.matrix
                src_q, src_t, _ = self.src_rest[b]
                delta = sp.to_3x3().normalized().to_quaternion() @ src_q.inverted()
                R = delta @ self.k_inv[b] @ self.tgt_rest_q[b]
                parent = PARENT[b]
                if parent is None:
                    Pm = self.tgt_rest[b]
                else:
                    Pm = M[parent] @ self.tgt_rest_inv[parent] @ self.tgt_rest[b]
                if b in ("root", "pelvis"):
                    pos = self.tgt_rest[b].to_translation() + (sp.to_translation() - src_t) * self.k
                else:
                    pos = Pm.to_translation()
                Mb = Matrix.LocRotScale(pos, R, Vector((1, 1, 1)))
                M[b] = Mb
                basis = Pm.inverted_safe() @ Mb
                q = basis.to_quaternion()
                if b in prev_q:
                    q.make_compatible(prev_q[b])
                prev_q[b] = q
                pb = tgt.pose.bones[b]
                pb.rotation_quaternion = q
                pb.keyframe_insert("rotation_quaternion", frame=i, group=b)
                if b in ("root", "pelvis"):
                    pb.location = basis.to_translation()
                    pb.keyframe_insert("location", frame=i, group=b)
        tgt.animation_data.action = None
        for pb in tgt.pose.bones:
            pb.matrix_basis = Matrix()
        return new, n


# ---------------------------------------------------------------------------------------------- debug image
def debug_image(det, J, path):
    S = det.S
    img = np.zeros((S.rows, S.cols, 4), np.float32)
    img[..., 3] = 1
    img[S.g] = (0.35, 0.35, 0.4, 1)

    def put(x, z, col, r=2):
        cx, cz = S.col(x), S.row(z)
        img[max(0, cz - r):cz + r + 1, max(0, cx - r):cx + r + 1] = col

    for b, parent in HIER:
        if b == "root":
            continue
        h = J[b]
        put(h.x, h.z, (1, 0.3, 0.2, 1))
    for k, v in J.items():
        if k.endswith("_tail"):
            put(v.x, v.z, (0.2, 0.8, 1, 1), 1)
    put(det.cx, det.z0 + 0.5 * det.H, (0.2, 1, 0.2, 1), 1)
    im = bpy.data.images.new("rigdebug", S.cols, S.rows, alpha=True)
    im.pixels.foreach_set(img.ravel())
    im.filepath_raw = path
    im.file_format = "PNG"
    im.save()


# ---------------------------------------------------------------------------------------------- main
def main():
    args = C.read_args()
    scene = C.reset_scene()
    scene.render.fps = 24
    progress(0.02, "Import du modèle")
    objs = C.import_glb(args["input_glb"])
    obj = C.join_meshes(objs, name=args.get("name") or "Character")
    for o in list(bpy.data.objects):
        if o.type == "ARMATURE":
            bpy.data.objects.remove(o, do_unlink=True)
    obj.vertex_groups.clear()
    for m in list(obj.modifiers):
        obj.modifiers.remove(m)

    progress(0.08, "Détection des articulations")
    P = surface_points(obj)
    det = Detector(P)
    J, info = det.detect()
    H = det.H
    if args.get("debug_png"):
        debug_image(det, J, args["debug_png"])

    progress(0.2, "Construction du squelette")
    arm = build_armature(J, H)
    progress(0.25, "Poids de peau")
    skin_info = skin(obj, arm, H)
    progress(0.6, "Animations")

    clips = []
    anims = args.get("animations") or []
    if anims:
        # mute the skin while baking (much faster)
        for m in obj.modifiers:
            if m.type == "ARMATURE":
                m.show_viewport = False
        libs = {}
        for a in anims:
            libs.setdefault(a["library"], []).append(a)
        sources = {}
        for lib in libs:
            src, acts = import_source(args["libraries"][lib])
            sources[lib] = (src, acts, Retargeter(src, LIB_MAPS[lib], arm))
        done = 0
        for a in anims:
            src, acts, rt = sources[a["library"]]
            action = acts.get(a["action"])
            if action is None:
                print(f"Warning: animation {a['action']} absente de {a['library']}")
                continue
            new, n = rt.bake(action, a.get("name") or a["action"], scene)
            clips.append({"name": new.name, "frames": n, "seconds": round(n / 24.0, 2)})
            done += 1
            progress(0.6 + 0.3 * done / len(anims), f"Animation {new.name}")
        for src, acts, _ in sources.values():
            bpy.data.objects.remove(src, do_unlink=True)
        for act in list(bpy.data.actions):
            if act.name.startswith("SRC_"):
                bpy.data.actions.remove(act)
        for m in obj.modifiers:
            if m.type == "ARMATURE":
                m.show_viewport = True
        ad = arm.animation_data or arm.animation_data_create()
        ad.action = None
        for c in clips:
            act = bpy.data.actions[c["name"]]
            tr = ad.nla_tracks.new()
            tr.name = c["name"]
            st = tr.strips.new(c["name"], 0, act)
            if hasattr(st, "action_slot") and st.action_slot is None and len(getattr(act, "slots", [])):
                st.action_slot = act.slots[0]
        # glTF exports one animation per NLA track; nothing must be left active
        arm.animation_data.action = None
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix()

    progress(0.92, "Export GLB")
    for o in list(bpy.data.objects):
        if o not in (arm, obj):
            bpy.data.objects.remove(o, do_unlink=True)
    arm.name = "Armature"
    scene.frame_set(0)
    C.export_glb(args["output_glb"], [arm, obj], animations=bool(clips))
    st = C.stats(obj)
    res = {
        "ok": True, "bones": len(arm.data.bones), "clips": clips, "pose": info["pose"], "info": info,
        "warnings": det.warn + ([f"Os sans influence : {', '.join(skin_info['bones_without_weights'])}"]
                                if skin_info["bones_without_weights"] else []),
        "skin": skin_info, "joints": {k: [round(v.x, 4), round(v.y, 4), round(v.z, 4)] for k, v in J.items()},
        "triangles": st["triangles"], "seconds": round(time.time() - T0, 1),
    }
    C.write_result(args, res)
    print("RIG OK", res["bones"], "bones,", len(clips), "clips,", res["seconds"], "s")


main()
