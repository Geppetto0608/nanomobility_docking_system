#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Elevator cabin (inside) perception from a 2D scan, in the robot body frame (x forward, y left).

Assumes the robot roughly faces the elevator (|heading error| < ~30 deg).
  back wall  : long line roughly perpendicular to x, ahead, crossing the robot's forward axis
  front wall : the landing-side wall faces (pillar fronts) parallel to the back wall, both sides of the opening
  side walls : lines parallel to the cabin axis, between front and back, outermost on each side
Returns distances along the cabin axis (normal of the back wall).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import math
import numpy as np


def scan_points(ranges, angle_min, angle_inc, r_min=0.3, r_max=5.0, self_x=0.45, self_y=0.42):
    r = np.asarray(ranges, dtype=float)
    a = angle_min + np.arange(len(r)) * angle_inc
    ok = np.isfinite(r) & (r >= r_min) & (r <= r_max)
    P = np.c_[r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])]
    return P[~((np.abs(P[:, 0]) < self_x) & (np.abs(P[:, 1]) < self_y))]


def ransac_lines(P, th=0.025, min_pts=6, gap=0.15, iters=150, rng=None, max_lines=40):
    """sequential RANSAC on ordered scan points -> list of segments dict(c,u,p0,p1,pts)"""
    rng = rng or np.random.default_rng(0)
    segs, idx = [], np.arange(len(P))
    while len(idx) >= min_pts and len(segs) < max_lines:
        Q, best = P[idx], None
        for _ in range(iters):
            i, j = rng.choice(len(Q), 2, replace=False)
            u = Q[j] - Q[i]
            n = np.linalg.norm(u)
            if n < 1e-3:
                continue
            u /= n
            inl = np.abs((Q - Q[i]) @ np.array([-u[1], u[0]])) < th
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < min_pts:
            break
        ii = np.sort(idx[best])
        runs = np.split(ii, np.where(np.linalg.norm(np.diff(P[ii], axis=0), axis=1) > gap)[0] + 1)
        run = max(runs, key=len)
        if len(run) < min_pts:
            idx = np.setdiff1d(idx, ii)
            continue
        c = P[run].mean(0)
        u = np.linalg.svd(P[run] - c)[2][0]
        t = (P[run] - c) @ u
        segs.append(dict(c=c, u=u, p0=c + u * t.min(), p1=c + u * t.max(), pts=P[run], L=t.max() - t.min()))
        idx = np.setdiff1d(idx, run)
    return segs


def fit_line(P):
    c = P.mean(0)
    u = np.linalg.svd(P - c)[2][0]
    return c, u


def fit_wall_band(P, c0, n0, band=0.25, lat_half=None, iters=4, k_mad=2.5, min_pts=15):
    """Average ALL wall points into one line (reflective/zig-zag walls):
    take points within +-band of the initial line (and |lateral| <= lat_half around c0), least-squares fit,
    then iteratively drop outliers (residual > k_mad * MAD). Returns (c, u, n, dist, pts) or None.
    dist = mean distance of the inlier points from the origin along the normal."""
    n0 = n0 / np.linalg.norm(n0)
    u0 = np.array([n0[1], -n0[0]])
    d = (P - c0) @ n0
    sel = np.abs(d) < band
    if lat_half is not None:
        sel &= np.abs((P - c0) @ u0) < lat_half
    Q = P[sel]
    if len(Q) < min_pts:
        return None
    c, u = fit_line(Q)
    for _ in range(iters):
        n = np.array([-u[1], u[0]])
        r = (Q - c) @ n
        mad = np.median(np.abs(r - np.median(r))) + 1e-4
        keep = np.abs(r - np.median(r)) < k_mad * 1.4826 * mad + 0.01
        if keep.sum() < min_pts or keep.all():
            break
        Q = Q[keep]
        c, u = fit_line(Q)
    n = np.array([-u[1], u[0]])
    if n @ n0 < 0:
        n = -n
    return c, u, n, float(np.mean(Q @ n)), Q


def measure_cabin(P, max_head_deg=35.0, min_back_len=0.5, line_tol=0.06, jamb_depth=0.30, back_tol=0.06,
                  min_side_lat=0.6, min_back_dist=1.0, back_band=0.25):
    """returns dict or None.
    axis      : unit vector of the cabin axis (normal of back wall, pointing into the cabin) in body frame
    heading   : angle of axis in body frame (robot heading error = this)
    back      : distance from robot to back wall along axis
    front     : distance from robot to the landing front wall (pillar faces) along axis (None if unseen)
    left/right: lateral distance (along axis-left) of side walls (None if unseen)
    center_lat: lateral offset of the cabin center from the robot (+ = cabin center is to the left)
    """
    segs = ransac_lines(P)
    cos_par = math.cos(math.radians(max_head_deg))
    # back wall: long, ~perpendicular to x, ahead, crossing the forward axis region
    cands = []
    for s in segs:
        n = np.array([-s["u"][1], s["u"][0]])
        if n @ s["c"] < 0:
            n = -n
        if abs(n[0]) < cos_par or s["L"] < min_back_len or s["c"][0] < min_back_dist:
            continue
        cands.append((s, n))
    if not cands:
        return None
    # best supported wall (points within back_tol of its line); the back wall is not perfectly flat
    support = lambda z: int((np.abs((P - z[0]["c"]) @ z[1]) < back_tol).sum())
    s, n = max(cands, key=support)
    c = s["c"]
    for _ in range(3):  # iterative refit on all points near the line (initial estimate)
        on = np.abs((P - c) @ n) < back_tol
        on &= (P @ n) > min_back_dist - 0.2
        c, u = fit_line(P[on])
        n = np.array([-u[1], u[0]])
        if n @ c < 0:
            n = -n
    # final: average ALL back-wall points (+-band) into one line -> robust on reflective, scattered walls
    lat_on = (P[on] - c) @ np.array([n[1], -n[0]])
    fb = fit_wall_band(P, c, n, band=back_band, lat_half=max(0.3, float(np.max(np.abs(lat_on)))))
    if fb is not None:
        c, u, n, _, band_pts = fb
    axis = n
    left = np.array([-axis[1], axis[0]])
    back_pts = band_pts if fb is not None else P[np.abs((P - c) @ axis) < line_tol]
    lat_back = back_pts @ left
    # distance reference point (user rule): depth = the FARTHEST back-wall point from the robot,
    # lateral = the MIDDLE of the back-wall line(s)
    back = float(np.max(back_pts @ axis))
    mid_lat = 0.5 * float(lat_back.min() + lat_back.max())
    res = dict(axis=axis, heading=math.atan2(axis[1], axis[0]), back=back, back_c=c,
               back_ref=axis * back + left * mid_lat, back_mid_lat=mid_lat,
               back_extent=(float(lat_back.min()), float(lat_back.max())), back_pts=back_pts)

    # project every point into (along, lat) cabin coordinates
    al, la = P @ axis, P @ left
    # front wall: segments parallel to back wall, nearer than back-0.8, on both sides of the opening
    fr = []
    for t in segs:
        if abs(t["u"] @ axis) > 0.35 or t["L"] < 0.2:
            continue
        a_ = t["c"] @ axis
        if 0.1 < a_ < back - 0.8:
            fr.append((a_, t))
    res["front"] = None
    if fr:
        lefts = [a for a, t in fr if (t["c"] @ left) > 0.3]
        rights = [a for a, t in fr if (t["c"] @ left) < -0.3]
        if lefts and rights:
            res["front"] = float(0.5 * (min(lefts) + min(rights)))
        else:
            res["front"] = float(min(a for a, t in fr))
    front_inner = (res["front"] + jamb_depth) if res["front"] is not None else 0.0
    res["front_inner"] = front_inner if res["front"] is not None else None

    # side walls: segments parallel to the axis, inside the cabin depth range; outermost per side
    sides_l, sides_r = [], []
    for t in segs:
        if abs(t["u"] @ axis) < 0.9 or t["L"] < 0.25:
            continue
        a_, l_ = t["c"] @ axis, t["c"] @ left
        if not (front_inner - 0.1 < a_ < back + 0.05):
            continue
        # must be inside the cabin: within the back wall's lateral extent (+ margin)
        # (|lat| > min_side_lat: door jambs / door pockets at the opening width are not side walls)
        if min_side_lat < l_ < res["back_extent"][1] + 0.2:
            sides_l.append((l_, t))
        elif res["back_extent"][0] - 0.2 < l_ < -min_side_lat:
            sides_r.append((l_, t))
    res["left"] = float(max(sides_l, key=lambda z: z[0])[0]) if sides_l else None
    res["right"] = float(min(sides_r, key=lambda z: z[0])[0]) if sides_r else None
    res["side_segs"] = [t for _, t in sides_l + sides_r]
    if res["left"] is not None and res["right"] is not None:
        res["center_lat"], res["lat_src"] = 0.5 * (res["left"] + res["right"]), "side walls"
    else:
        res["center_lat"], res["lat_src"] = 0.5 * sum(res["back_extent"]), "back wall extent"
    res["width"] = (res["left"] - res["right"]) if (res["left"] is not None and res["right"] is not None) \
        else res["back_extent"][1] - res["back_extent"][0]
    res["segs"] = segs
    return res
