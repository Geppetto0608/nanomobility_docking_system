#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Elevator pillar detector (perception only, NO motion commands).

/scan_rs_raw (LaserScan, frame body)
  -> ROI filter -> ordered-scan clustering -> sequential RANSAC lines
  -> corner detection (50~120 deg between adjacent lines)
  -> pillar pair (convex or concave corners, door-width apart)
  -> center, horizontal line, perpendicular line, P_start / P_goal

Publishes (frame = scan frame):
  /docking/roi_cloud   PointCloud2  ROI-filtered points
  /docking/markers     MarkerArray  lines, corners, pillars, center, perpendicular, targets
  /docking/center      PoseStamped  center, heading = perpendicular toward elevator
  /docking/p_start     PointStamped
  /docking/p_goal      PointStamped
"""
import os
# numpy BLAS must be single-threaded: multi-threaded BLAS on these tiny matrices spun all cores
# (800% CPU) and starved uart_nano.py (odom dropouts). Must be set before importing numpy.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import itertools
from collections import deque

import numpy as np
import rospy
from geometry_msgs.msg import Point, PointStamped, PoseStamped
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs import point_cloud2
from std_msgs.msg import ColorRGBA, Header
from visualization_msgs.msg import Marker, MarkerArray
from tf.transformations import quaternion_from_euler


class PillarDetector(object):
    def __init__(self):
        g = lambda n, d: rospy.get_param("~" + n, d)
        # ROI
        self.r_min, self.r_max = g("r_min", 0.3), g("r_max", 4.0)
        self.half_fov = np.radians(g("fov_deg", 240.0)) / 2.0
        self.self_x, self.self_y = g("self_x", 0.45), g("self_y", 0.42)  # robot body box (excluded)
        # clustering
        self.cluster_tol, self.cluster_min = g("cluster_tol", 0.2), g("cluster_min", 8)
        # RANSAC
        self.ransac_th, self.ransac_min = g("ransac_th", 0.025), g("ransac_min", 4)
        self.ransac_iter, self.seg_gap = g("ransac_iter", 150), g("seg_gap", 0.15)
        # corners
        self.join_dist = g("join_dist", 0.3)    # intersection may be this far from the sparse face
        self.touch_dist = g("touch_dist", 0.1)  # ...but must touch at least one face
        self.ang_min, self.ang_max = g("ang_min", 50.0), g("ang_max", 120.0)
        # near-pillar recovery from inner corner (pillar side depth / lateral tolerance)
        self.depth_max, self.lat_tol = g("depth_max", 0.8), g("lat_tol", 0.12)
        # method: "gap" (front wall + empty gap, default) or "corner" (50~120 deg corners)
        self.method = g("method", "gap")
        self.wall_min_len = g("wall_min_len", 0.15)  # seed wall segment min length
        self.face_tol = g("face_tol", 0.08)          # |depth| from front line to count as front face
        self.side_len = g("side_len", 0.5)           # front face length used on each side of the gap
        self.side_min_pts = g("side_min_pts", 5)     # min front-face points on each side
        self.gap_margin = g("gap_margin", 0.05)
        self.gap_max_pts = g("gap_max_pts", 3)       # max points IN FRONT of the line inside the gap
        self.front_check = g("front_check", 0.6)     # ...counted only within this depth in front [m]
        self.support_ratio = g("support_ratio", 0.6)  # keep candidates with >= this x best face support
        self.min_deep_pts = g("min_deep_pts", 10)    # min points BEHIND the line inside the gap (recess)
        self.expected_width = g("expected_width", 0.0)  # known pillar-to-pillar width [m], 0 = off
        self.width_tol = g("width_tol", 0.12)
        # pillar pair
        self.w_min, self.w_max = g("width_min", 0.7), g("width_max", 1.6)
        self.range_diff_max = g("range_diff_max", 0.5)
        # targets along perpendicular
        self.start_dist, self.goal_dist = g("start_dist", 1.2), g("goal_dist", 0.0)
        # temporal smoothing
        self.hist = deque(maxlen=g("median_window", 5))
        self.hold_time = g("hold_time", 1.0)
        self.last_ok = rospy.Time(0)
        self.hist_inner = False
        self.rng = np.random.default_rng(0)

        self.pub_cloud = rospy.Publisher("/docking/roi_cloud", PointCloud2, queue_size=1)
        self.pub_mk = rospy.Publisher("/docking/markers", MarkerArray, queue_size=1)
        self.pub_center = rospy.Publisher("/docking/center", PoseStamped, queue_size=1)
        self.pub_start = rospy.Publisher("/docking/p_start", PointStamped, queue_size=1)
        self.pub_goal = rospy.Publisher("/docking/p_goal", PointStamped, queue_size=1)
        rospy.Subscriber(g("scan_topic", "/scan_rs_raw"), LaserScan, self.cb, queue_size=1)
        self.n_frames = self.n_ok = 0

    # ---------------- algorithm ----------------
    def roi(self, msg):
        r = np.asarray(msg.ranges, dtype=float)
        a = msg.angle_min + np.arange(len(r)) * msg.angle_increment
        ok = np.isfinite(r)
        P = np.c_[r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])]
        rr, aa = r[ok], a[ok]
        # 360 deg lidar: range + field-of-view ROI, minus the robot's own body box
        m = (rr >= self.r_min) & (rr <= self.r_max) & (np.abs(aa) <= self.half_fov)
        m &= ~((np.abs(P[:, 0]) < self.self_x) & (np.abs(P[:, 1]) < self.self_y))
        return P[m]

    def cluster(self, P):
        if len(P) == 0:
            return []
        breaks = np.where(np.linalg.norm(np.diff(P, axis=0), axis=1) >= self.cluster_tol)[0] + 1
        return [c for c in np.split(P, breaks) if len(c) >= self.cluster_min]

    @staticmethod
    def pca_line(P):
        c = P.mean(0)
        u = np.linalg.svd(P - c)[2][0]
        return c, u

    def ransac_segments(self, C):
        segs, idx = [], np.arange(len(C))
        while len(idx) >= self.ransac_min:
            Q, best = C[idx], None
            for _ in range(self.ransac_iter):
                i, j = self.rng.choice(len(Q), 2, replace=False)
                u = Q[j] - Q[i]
                n = np.linalg.norm(u)
                if n < 1e-3:
                    continue
                u /= n
                inl = np.abs((Q - Q[i]) @ np.array([-u[1], u[0]])) < self.ransac_th
                if best is None or inl.sum() > best.sum():
                    best = inl
            if best is None or best.sum() < self.ransac_min:
                break
            ii = np.sort(idx[best])
            runs = np.split(ii, np.where(np.linalg.norm(np.diff(C[ii], axis=0), axis=1) > self.seg_gap)[0] + 1)
            run = max(runs, key=len)
            if len(run) < self.ransac_min:
                break
            c, u = self.pca_line(C[run])
            t = (C[run] - c) @ u
            segs.append(dict(c=c, u=u, p0=c + u * t.min(), p1=c + u * t.max(), n=len(run), pts=C[run]))
            idx = np.setdiff1d(idx, run)
        return segs

    # ---------- method "gap": collinear front-wall faces + empty/deep gap between ----------
    def _front_gaps(self, P, c, u):
        """Given a front-wall line (c,u): split points into 'on front face' (|depth|<=tol) and
        find door-width gaps between front-face runs. Returns list of (g0, g1, n)."""
        n = np.array([-u[1], u[0]])
        if n @ c < 0:  # normal points away from robot (toward elevator)
            n = -n
        t, dep = (P - c) @ u, (P - c) @ n
        on = np.abs(dep) <= self.face_tol
        ts = np.sort(t[on])
        if len(ts) < 2:
            return [], n, t, dep, on
        gaps = []
        for i in np.where(np.diff(ts) >= self.w_min)[0]:
            g0, g1 = ts[i], ts[i + 1]
            if g1 - g0 > self.w_max:
                continue
            # need real wall on both sides (not just a stray point)
            nL = ((ts >= g0 - self.side_len) & (ts <= g0)).sum()
            nR = ((ts >= g1) & (ts <= g1 + self.side_len)).sum()
            if nL < self.side_min_pts or nR < self.side_min_pts:
                continue
            inside = (t > g0 + self.gap_margin) & (t < g1 - self.gap_margin)
            # obstacle/person standing in the doorway: only look a limited depth in FRONT of the line
            # (far walls behind/beside an obliquely placed robot also project into the gap's t-range)
            front = inside & (dep < -self.face_tol) & (dep > -self.front_check)
            if front.sum() > self.gap_max_pts:
                continue
            gaps.append((g0, g1))
        return gaps, n, t, dep, on

    def gap_pairs(self, segs, P):
        """User method: front face + empty gap.
        Seed a front-wall line from each RANSAC wall segment, find a door-width gap in the
        front-face points (gap empty or only deeper points), then refit the horizontal line
        on the front-face points next to the gap and re-measure the two pillar edges."""
        out = []
        for s in segs:
            if np.linalg.norm(s["p1"] - s["p0"]) < self.wall_min_len:
                continue
            gaps, n, t, dep, on = self._front_gaps(P, s["c"], s["u"])
            for g0, g1 in gaps:
                # refine: fit line on front-face points within side_len on both sides of the gap
                near = on & (((t >= g0 - self.side_len) & (t <= g0)) | ((t >= g1) & (t <= g1 + self.side_len)))
                c2, u2 = self.pca_line(P[near])
                gaps2, n2, t2, dep2, on2 = self._front_gaps(P, c2, u2)
                mid = 0.5 * (g0 + g1)
                cand = [g for g in gaps2 if g[0] - 0.2 <= (s["c"] + s["u"] * mid - c2) @ u2 <= g[1] + 0.2]
                if not cand:
                    continue
                h0, h1 = cand[0]
                # optional known elevator width (0 = off)
                if self.expected_width > 0 and abs((h1 - h0) - self.expected_width) > self.width_tol:
                    continue
                E0, E1 = c2 + u2 * h0, c2 + u2 * h1
                side = on2 & (((t2 >= h0 - self.side_len) & (t2 <= h0)) | ((t2 >= h1) & (t2 <= h1 + self.side_len)))
                inside = (t2 > h0 + self.gap_margin) & (t2 < h1 - self.gap_margin)
                # the elevator is a recess: a door/cabin surface must be seen BEHIND the gap
                if int((inside & (dep2 > self.face_tol)).sum()) < self.min_deep_pts:
                    continue
                out.append(dict(E=(E0, E1), c=c2, u=u2, n=n2, w=h1 - h0,
                                deep=int((inside & (dep2 > self.face_tol)).sum()), face_pts=P[side],
                                rng=0.5 * (np.linalg.norm(E0) + np.linalg.norm(E1))))
        # merge duplicates (same gap found from several seeds)
        uniq = []
        for g in sorted(out, key=lambda g: -len(g["face_pts"])):
            if all(min(np.linalg.norm(g["E"][0] - h["E"][0]) + np.linalg.norm(g["E"][1] - h["E"][1]),
                       np.linalg.norm(g["E"][0] - h["E"][1]) + np.linalg.norm(g["E"][1] - h["E"][0])) > 0.2 for h in uniq):
                uniq.append(g)
        return uniq

    @staticmethod
    def seg_dist(s, X):
        """distance from point X to segment s"""
        d = s["p1"] - s["p0"]
        L2 = d @ d
        t = 0.0 if L2 < 1e-9 else np.clip((X - s["p0"]) @ d / L2, 0.0, 1.0)
        return np.linalg.norm(X - (s["p0"] + t * d))

    def corners(self, segs):
        out = []
        for s1, s2 in itertools.combinations(segs, 2):
            A = np.c_[s1["u"], -s2["u"]]
            if abs(np.linalg.det(A)) < 1e-3:
                continue
            t = np.linalg.solve(A, s2["c"] - s1["c"])
            X = s1["c"] + t[0] * s1["u"]
            # line intersection must lie near BOTH segments (sparse grazing faces leave a gap)
            d1, d2 = self.seg_dist(s1, X), self.seg_dist(s2, X)
            if max(d1, d2) > self.join_dist or min(d1, d2) > self.touch_dist:
                continue
            far = lambda s: s["p0"] if np.linalg.norm(s["p0"] - X) > np.linalg.norm(s["p1"] - X) else s["p1"]
            f1, f2 = far(s1) - X, far(s2) - X
            if np.linalg.norm(f1) < 1e-3 or np.linalg.norm(f2) < 1e-3:
                continue
            f1n, f2n = f1 / np.linalg.norm(f1), f2 / np.linalg.norm(f2)
            ang = np.degrees(np.arccos(np.clip(f1n @ f2n, -1, 1)))
            if self.ang_min <= ang <= self.ang_max:
                convex = np.linalg.norm(X) < np.linalg.norm(X + (f1n + f2n) * 0.1)
                out.append(dict(X=X, ang=ang, convex=convex, f=(f1n, f2n), src="corner"))
        return out

    def recover_wall_ends(self, cs, segs):
        """For an inner (concave) corner, follow the pillar side face toward the robot and
        take the front-wall segment end there as the near pillar point."""
        out = []
        for c in cs:
            if c["convex"]:
                continue
            X = c["X"]
            # side face direction = the corner leg pointing toward the robot
            j = max(c["f"], key=lambda f: f @ (-X / np.linalg.norm(X)))
            if j @ (-X / np.linalg.norm(X)) < 0.3:
                continue
            nrm = np.array([-j[1], j[0]])
            best = None
            for s in segs:
                for e in (s["p0"], s["p1"]):
                    along, lat = (e - X) @ j, abs((e - X) @ nrm)
                    if 0.15 <= along <= self.depth_max and lat <= self.lat_tol:
                        if best is None or along < best[0]:
                            best = (along, e)
            if best is not None:
                out.append(dict(X=best[1], ang=c["ang"], convex=True, f=c["f"], src="wall_end"))
        return out

    def step_edges(self, segs):
        """Depth-jump edge: two ~parallel faces (front wall / door) offset in depth.
        The nearer face's end next to the gap is the near pillar edge (used when the
        pillar side face itself is not seen)."""
        out = []
        for a, b in itertools.permutations(segs, 2):
            if abs(a["u"] @ b["u"]) < 0.87:  # within ~30 deg
                continue
            nrm = np.array([-a["u"][1], a["u"][0]])
            off = abs((b["c"] - a["c"]) @ nrm)  # depth offset between faces
            if not (0.15 <= off <= self.depth_max):
                continue
            if abs(a["c"] @ nrm) >= abs(b["c"] @ nrm):  # a must be the nearer face
                continue
            ea, eb = min(((ea, eb) for ea in (a["p0"], a["p1"]) for eb in (b["p0"], b["p1"])),
                         key=lambda z: np.linalg.norm(z[0] - z[1]))
            along = abs((eb - ea) @ a["u"])
            if np.linalg.norm(eb - ea) <= self.depth_max + 0.2 and along <= self.lat_tol + 0.1 \
                    and (eb - ea) @ a["u"] * ((ea - a["c"]) @ a["u"]) >= -0.05:
                out.append(dict(X=ea, ang=90.0, convex=True, f=None, src="step"))
        return out

    @staticmethod
    def dedup(cands, tol=0.08):
        """merge candidates closer than tol: prefer real corners, then the one nearer the robot"""
        out = []
        for c in sorted(cands, key=lambda c: (c["src"] != "corner", np.linalg.norm(c["X"]))):
            if all(np.linalg.norm(c["X"] - o["X"]) > tol for o in out):
                out.append(c)
        return out

    def pick_pair(self, cands):
        """Nearest pillar pair: door-width apart, similar range; score = mean range to robot."""
        best = None
        for A, B in itertools.combinations(cands, 2):
            w = np.linalg.norm(A["X"] - B["X"])
            if not (self.w_min <= w <= self.w_max):
                continue
            ra, rb = np.linalg.norm(A["X"]), np.linalg.norm(B["X"])
            if abs(ra - rb) > self.range_diff_max:
                continue
            score = 0.5 * (ra + rb)
            if best is None or score < best[0]:
                best = (score, A, B)
        if best is None:
            return None
        _, A, B = best
        return (A, B) if A["X"][1] > B["X"][1] else (B, A)  # (left, right)

    @staticmethod
    def left_right(E0, E1, n):
        """order two points as (left, right) when looking along n (toward the elevator)"""
        left = np.array([-n[1], n[0]])
        return (E0, E1) if (E0 - E1) @ left > 0 else (E1, E0)

    def detect(self, P, allow_inner=True):
        """Pure detection on ROI points. Returns dict(segs, corners, pair=(L,R) or None, kind, gap)."""
        segs, cs = [], []
        for C in self.cluster(P):
            s = self.ransac_segments(C)
            segs += s
            if self.method != "gap":
                cs += self.corners(s)

        if self.method == "gap":
            gaps = self.gap_pairs(segs, P)
            if not gaps:
                return dict(segs=segs, corners=cs, pair=None, kind=None, gap=None)
            # well-supported candidates only (front-face points), then the nearest one
            best_sup = max(len(x["face_pts"]) for x in gaps)
            strong = [x for x in gaps if len(x["face_pts"]) >= self.support_ratio * best_sup]
            g = min(strong, key=lambda x: x["rng"])
            return dict(segs=segs, corners=cs, pair=self.left_right(g["E"][0], g["E"][1], g["n"]),
                        kind="gap", gap=g)

        # method "corner": near (outer) pillar points = convex corners + recovered wall ends
        near = self.dedup([c for c in cs if c["convex"]] + self.recover_wall_ends(cs, segs) + self.step_edges(segs))
        pair = self.pick_pair(near)
        kind = None
        if pair is not None:
            kind = "near" if all(p["src"] == "corner" for p in pair) else "near*"
        elif allow_inner:
            pair = self.pick_pair([c for c in cs if not c["convex"]])
            kind = "inner" if pair is not None else None
        if pair is not None:
            pair = (pair[0]["X"], pair[1]["X"])
        return dict(segs=segs, corners=cs, pair=pair, kind=kind, gap=None)

    # ---------------- callback ----------------
    def cb(self, msg):
        self.n_frames += 1
        hdr = Header(stamp=msg.header.stamp, frame_id=msg.header.frame_id)
        P = self.roi(msg)
        self.pub_cloud.publish(point_cloud2.create_cloud_xyz32(hdr, np.c_[P, np.zeros(len(P))].tolist()))

        det = self.detect(P, allow_inner=not self.hist)
        segs, cs, kind = det["segs"], det["corners"], det["kind"]
        pair = det["pair"]
        if pair is not None:
            Lx, Rx = pair
            if kind == "inner":
                self.hist_inner = True
            else:
                if self.hist_inner:  # drop inner-corner history as soon as near pillars are seen
                    self.hist.clear()
                    self.hist_inner = False
                self.n_ok += 1
            self.hist.append(np.r_[Lx, Rx])
            self.last_ok = rospy.Time.now()

        result = None
        if self.hist and (rospy.Time.now() - self.last_ok).to_sec() < self.hold_time:
            m = np.median(np.array(self.hist), axis=0)
            Lp, Rp = m[:2], m[2:]
            w = np.linalg.norm(Lp - Rp)
            ctr = (Lp + Rp) / 2
            h = (Lp - Rp) / w
            n = np.array([h[1], -h[0]])
            if n @ ctr < 0:
                n = -n
            result = dict(L=Lp, R=Rp, w=w, ctr=ctr, n=n,
                          start=ctr - n * self.start_dist, goal=ctr + n * self.goal_dist,
                          yaw=np.arctan2(n[1], n[0]), kind=kind if pair else "hold")
        elif self.hist:
            self.hist.clear()
            self.hist_inner = False

        self.publish(hdr, segs, cs, result, det.get("gap"))
        if self.n_frames % 20 == 0:
            if result:
                rospy.loginfo("[pillar] %s  width=%.3f  center=(%.3f, %.3f)  lateral=%.3f  heading=%.1fdeg  rate=%d/%d",
                              result["kind"], result["w"], result["ctr"][0], result["ctr"][1],
                              self.lateral(result), np.degrees(result["yaw"]), self.n_ok, self.n_frames)
            else:
                rospy.logwarn("[pillar] NOT detected  rate=%d/%d", self.n_ok, self.n_frames)

    @staticmethod
    def lateral(res):
        # signed distance of robot (origin) from the perpendicular line (+ = robot left of line)
        n, c = res["n"], res["ctr"]
        return float(n[0] * (0.0 - c[1]) - n[1] * (0.0 - c[0]))

    # ---------------- visualization ----------------
    def publish(self, hdr, segs, cs, res, gap=None):
        arr = MarkerArray()
        clear = Marker(header=hdr, action=Marker.DELETEALL)
        arr.markers.append(clear)

        def mk(ns, mid, typ, rgba, scale):
            m = Marker(header=hdr, ns=ns, id=mid, type=typ, action=Marker.ADD)
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = scale
            m.color = ColorRGBA(*rgba)
            m.lifetime = rospy.Duration(0.5)
            return m

        P = lambda v, z=0.0: Point(float(v[0]), float(v[1]), z)

        lines = mk("ransac_lines", 0, Marker.LINE_LIST, (0.1, 0.4, 1.0, 1.0), 0.03)
        for s in segs:
            lines.points += [P(s["p0"]), P(s["p1"])]
        arr.markers.append(lines)

        for i, c in enumerate(cs):
            col = (1.0, 0.6, 0.0, 1.0) if c["convex"] else (0.7, 0.2, 1.0, 1.0)
            m = mk("corners", i, Marker.SPHERE, col, 0.08)
            m.pose.position = P(c["X"])
            arr.markers.append(m)
            t = mk("corner_angle", i, Marker.TEXT_VIEW_FACING, (1, 1, 1, 1), 0.1)
            t.pose.position = P(c["X"], 0.15)
            t.text = "%.0f" % c["ang"]
            arr.markers.append(t)

        if gap is not None:
            # front-face points used for the horizontal line (yellow) and the gap (dashed red)
            fw = mk("front_face", 0, Marker.POINTS, (1.0, 0.9, 0.0, 1.0), 0.05)
            fw.points = [P(p) for p in gap["face_pts"]]
            arr.markers.append(fw)
            gp = mk("gap", 0, Marker.LINE_LIST, (1.0, 0.2, 0.2, 1.0), 0.015)
            E0, E1 = gap["E"]
            for k in range(10):
                gp.points += [P(E0 + (E1 - E0) * (k / 10.0)), P(E0 + (E1 - E0) * ((k + 0.5) / 10.0))]
            arr.markers.append(gp)

        if res:
            for i, p in enumerate((res["L"], res["R"])):
                m = mk("pillars", i, Marker.CYLINDER, (1, 0, 0, 0.9), 0.12)
                m.scale.z = 0.5
                m.pose.position = P(p, 0.25)
                arr.markers.append(m)
            hl = mk("horizontal", 0, Marker.LINE_STRIP, (0, 1, 0, 1), 0.03)
            hl.points = [P(res["L"]), P(res["R"])]
            arr.markers.append(hl)
            c = mk("center", 0, Marker.CUBE, (0, 1, 0, 1), 0.1)
            c.pose.position = P(res["ctr"])
            arr.markers.append(c)
            pl = mk("perpendicular", 0, Marker.LINE_STRIP, (1, 0, 1, 1), 0.025)
            pl.points = [P(res["ctr"] - res["n"] * (self.start_dist + 1.0)), P(res["ctr"] + res["n"] * 0.6)]
            arr.markers.append(pl)
            for name, p, col in (("p_start", res["start"], (1, 0, 1, 1)), ("p_goal", res["goal"], (0, 1, 1, 1))):
                m = mk(name, 0, Marker.SPHERE, col, 0.15)
                m.pose.position = P(p)
                arr.markers.append(m)
                t = mk(name + "_txt", 0, Marker.TEXT_VIEW_FACING, (1, 1, 1, 1), 0.12)
                t.pose.position = P(p, 0.25)
                t.text = name
                arr.markers.append(t)
            info = mk("info", 0, Marker.TEXT_VIEW_FACING, (1, 1, 0, 1), 0.12)
            info.pose.position = P(res["ctr"], 0.7)
            info.text = "%s  w=%.2fm  lat=%.2fm  yaw=%.1fdeg" % (res["kind"], res["w"], self.lateral(res), np.degrees(res["yaw"]))
            arr.markers.append(info)

            q = quaternion_from_euler(0, 0, res["yaw"])
            ps = PoseStamped(header=hdr)
            ps.pose.position = P(res["ctr"])
            ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = q
            self.pub_center.publish(ps)
            self.pub_start.publish(PointStamped(header=hdr, point=P(res["start"])))
            self.pub_goal.publish(PointStamped(header=hdr, point=P(res["goal"])))

        self.pub_mk.publish(arr)


if __name__ == "__main__":
    rospy.init_node("pillar_detector")
    PillarDetector()
    rospy.spin()
