#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Elevator docking controller (slow, rotate-then-straight).

Sequence
  1. LOCK        : average N detections of /docking/p_start, /docking/p_goal (body frame)
                   and lock them in a fixed "dock" frame.
  2. TURN_START  : rotate in place toward the remembered P_start      (dead reckoning only)
  3. DRIVE_START : drive straight to the remembered P_start            (dead reckoning only)
  4. TURN_GOAL   : rotate toward the remembered P_goal (perpendicular)  (dead reckoning only)
  5. REDETECT    : stop, re-detect the elevator (now facing it) and redefine P_start/P_goal
  6. ALIGN       : rotation-axis correction: heading 90 deg to the pillar line (= perpendicular), by lidar
     LAT_TURN/LAT_DRIVE/LAT_RETURN : if the lateral offset to the center line > lateral_tol: turn 90 deg,
                          drive the offset, turn back (gyro), then ALIGN again (max lateral_max_iter)
  7. DRIVE_GOAL  : drive straight to P_goal (lidar position correction on)
  8. FINAL_ALIGN : rotate onto the perpendicular direction measured by lidar (~final_align)
  9. DONE        : stop

Pose estimate (dock frame) - does NOT use /odom:
  - yaw      : IMU /imu/data (100 Hz). /odom yaw from uart_nano.py is not a heading
               (it uses wheel_data[7], the same field published as battery), and /odom
               itself arrives in bursts with multi-second gaps.
  - position : predicted by integrating our own velocity command (20 Hz) along the IMU yaw.
               On the final straight only, corrected by live lidar detections of P_goal
               (10 Hz) with lag compensation (detector uses a median window).

Safety
  - waits for ENTER before moving (unless ~auto_start:=true); ~dry_run:=true never moves
  - forward obstacle box on /scan_rs_raw while driving (pause, abort after timeout)
  - aborts if: IMU stale, turn error grows (sign problem), no real rotation (IMU) or no real
    translation (lidar) within stall_time, heading error too large while driving
  - Ctrl+C / any abort -> zero velocity (uart_nano also stops after 0.2 s without cmd)

Requires: pillar_detector.py running (publishes /docking/p_start, /docking/p_goal).
"""
import os
# numpy BLAS must be single-threaded: multi-threaded BLAS on tiny matrices spins all cores
# and starves other nodes. Must be set before importing numpy.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import math
import sys
import threading
from collections import deque

import numpy as np
import rospy
from geometry_msgs.msg import Point, PointStamped, Twist
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import ColorRGBA, Header, String
from tf.transformations import euler_from_quaternion
from visualization_msgs.msg import Marker, MarkerArray


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class DockingController(object):
    def __init__(self):
        g = lambda n, d: rospy.get_param("~" + n, d)
        self.cmd_topic = g("cmd_topic", "/cmd_vel_pri")
        self.dry_run = g("dry_run", False)
        self.auto_start = g("auto_start", False)
        self.rate_hz = g("rate", 20.0)
        # speeds (slow)
        self.v_max, self.v_min = g("v_max", 0.10), g("v_min", 0.03)      # m/s
        self.v_goal_max = g("v_goal_max", 0.07)                           # m/s, final approach
        self.w_max, self.w_min = g("w_max", 0.20), g("w_min", 0.06)      # rad/s
        self.k_lin, self.k_ang = g("k_lin", 0.5), g("k_ang", 0.8)
        self.k_head = g("k_head", 0.8)        # line following: heading-error gain [1/s]
        self.k_ct = g("k_ct", 1.2)            # line following: cross-track-error gain [rad/s per m]
        self.max_cross_track = g("max_cross_track", 0.25)  # abort if further than this from the line [m]
        self.w_drive_max = g("w_drive_max", 0.08)
        # tolerances
        self.yaw_tol = math.radians(g("yaw_tol_deg", 1.5))
        self.pos_tol = g("pos_tol", 0.02)
        self.skip_start_dist = g("skip_start_dist", 0.05)  # already at P_start -> skip
        # lock / refine
        self.lock_n = g("lock_samples", 10)
        self.lock_spread = g("lock_max_spread", 0.05)
        self.refine = g("refine_at_start", True)     # re-detect at P_start after turning to the goal
        self.track_goal = g("track_goal", True)      # lidar position correction on the final straight
        self.redetect_tries = 0
        self.skip_dt = False
        self.refine_max_jump = g("refine_max_jump", 0.30)
        # P_goal shift along the perpendicular [m]; 0 = robot center on the pillar line,
        # negative = stop in front of it (e.g. -0.5 when the door is closed)
        self.goal_offset = g("goal_offset", 0.0)
        # lidar position correction
        self.corr_gain = g("corr_gain", 0.3)        # blend per detection (0 = odometry-free dead reckoning only)
        self.corr_max = g("corr_max", 0.10)         # ignore detections implying a jump larger than this [m]
        self.det_lag = g("det_lag", 0.2)            # detector median-window lag [s]
        self.corr_min_dist = g("corr_min_dist", 1.0)  # no correction closer than this to the pillar line
                                                      # (detection becomes unreliable near the pillars)
        self.lat_tol = g("lateral_tol", 0.03)       # lateral offset to the center line fixed at P_start [m]
        self.lat_max_iter = g("lateral_max_iter", 2)
        self.lat_iter = 0
        self.lat_target_o = None
        self.perp_yaw_o = 0.0
        self.line_from = None
        self.goal_line_from = None
        # safety
        self.robot_front = g("robot_front", 0.45)        # body origin -> front bumper [m]
        self.robot_half_w = g("robot_half_width", 0.36)  # half width [m]
        self.stop_dist = g("stop_dist", 0.12)            # obstacle distance in front of bumper
        self.obs_pts = g("obstacle_min_pts", 3)
        self.obs_timeout = g("obstacle_timeout", 10.0)
        self.imu_timeout = g("imu_timeout", 0.2)
        self.diverge_check = math.radians(g("diverge_deg", 8.0))
        self.stall_time = g("stall_time", 4.0)
        self.min_det_hz = g("min_detector_hz", 5.0)   # refuse to start below this (overload)
        self.max_loop_dt = g("max_loop_dt", 0.25)     # control loop period limit [s] (overload)

        self.lock = threading.Lock()
        self.yaw = self.imu_t = None
        self.px = self.py = 0.0
        self.v_cmd = 0.0
        self.last_pred_t = None
        self.hist = deque(maxlen=200)  # (t, x, y, yaw) for lag compensation
        self.scan = None
        self.det = {"p_start": [], "p_goal": []}
        self.collect = False
        self.new_goal_det = None       # latest (stamp, np.array) of /docking/p_goal
        self.start_o = self.goal_o = None  # targets in dock frame (goal includes goal_offset)
        self.goal_raw_o = None             # detected P_goal without offset (for correction)
        self.state = "LOCK"
        self.state_t = None
        self.obs_since = None
        self.best_err = None
        self.err0 = 0.0
        # heading source: integrated gyro (default) or fused orientation
        self.yaw_source = g("yaw_source", "gyro")
        self.gyro_scale = g("gyro_scale", 1.07)  # real robot estimates 1.01~1.13 (lidar vs gyro); ALIGN fixes the rest
        self.gyro_bias = g("gyro_bias", 0.0)   # rad/s, re-estimated while standing still at LOCK
        self.bias_acc = None
        self.gyro_int = 0.0
        self.align_tol = math.radians(g("align_tol_deg", 2.0))
        self.turn_lead = g("turn_lead", 0.3)       # s; stop turning this early (base response lag)
        self.align_settle = g("align_settle", 1.2)  # s; standstill before each lidar bearing measurement
        self.align_max_iter = g("align_max_iter", 8)
        self.final_align = g("final_align", False)  # at the goal: rotate onto the perpendicular direction
        # ALIGN at P_start: "perp" = heading 90 deg to the pillar line (default), "bearing" = point at P_goal
        self.align_mode = g("align_mode", "perp")
        self.wz_meas = 0.0
        self.align_phase, self.align_iter, self.align_yaw = "settle", 0, None
        self.last_goal_det = self.last_start_det = None
        self.align_settle_t = None
        self.meas0 = None              # lidar-implied position at state start (stall check)
        self.meas_last = None
        self.n_corr = 0

        self.pub_cmd = rospy.Publisher(self.cmd_topic, Twist, queue_size=1)
        self.pub_mk = rospy.Publisher("/docking/plan", MarkerArray, queue_size=1)
        self.pub_state = rospy.Publisher("/docking/state", String, queue_size=1, latch=True)
        rospy.Subscriber(g("imu_topic", "/imu/data"), Imu, self.cb_imu, queue_size=50)
        rospy.Subscriber(g("scan_topic", "/scan_rs_raw"), LaserScan, self.cb_scan, queue_size=1)
        rospy.Subscriber("/docking/p_start", PointStamped, lambda m: self.cb_det("p_start", m), queue_size=5)
        rospy.Subscriber("/docking/p_goal", PointStamped, lambda m: self.cb_det("p_goal", m), queue_size=5)
        rospy.on_shutdown(self.stop)

    # ---------------- callbacks ----------------
    def cb_imu(self, m):
        """Heading = integrated gyro z (bias removed). The fused /imu/data orientation is NOT used:
        on the robot it reported only ~1/3 of the real rotation (magnetometer disturbed indoors)."""
        now = rospy.Time.now()
        wz = m.angular_velocity.z
        with self.lock:
            if self.yaw_source == "orientation":
                q = m.orientation
                self.yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])[2]
            else:
                if self.yaw is None:
                    self.yaw = 0.0
                elif self.imu_t is not None:
                    dt = (now - self.imu_t).to_sec()
                    if 0.0 < dt < 0.1:
                        self.yaw += (wz - self.gyro_bias) * self.gyro_scale * dt
                        self.wz_meas = 0.8 * self.wz_meas + 0.2 * (wz - self.gyro_bias) * self.gyro_scale
                        self.gyro_int += (wz - self.gyro_bias) * dt  # unscaled, for calibration log
                if self.bias_acc is not None:
                    self.bias_acc.append(wz)
            self.imu_t = now

    def cb_scan(self, m):
        self.scan = m

    def cb_det(self, key, m):
        p = np.array([m.point.x, m.point.y])
        with self.lock:
            if self.collect:
                self.det[key].append(tuple(p))
            if key == "p_goal":
                self.new_goal_det = (m.header.stamp, p)
                self.last_goal_det = (rospy.Time.now(), p)
            else:
                self.last_start_det = (rospy.Time.now(), p)

    # ---------------- pose estimate ----------------
    def pose(self):
        """(x, y, yaw) in dock frame, or None if the IMU is stale"""
        with self.lock:
            if self.yaw is None or (rospy.Time.now() - self.imu_t).to_sec() > self.imu_timeout:
                return None
            return (self.px, self.py, self.yaw)

    def predict(self):
        """integrate the commanded forward speed along the IMU heading"""
        now = rospy.Time.now()
        with self.lock:
            if self.last_pred_t is not None and self.yaw is not None:
                dt = min((now - self.last_pred_t).to_sec(), 0.2)
                self.px += self.v_cmd * dt * math.cos(self.yaw)
                self.py += self.v_cmd * dt * math.sin(self.yaw)
            self.last_pred_t = now
            if self.yaw is not None:
                self.hist.append((now.to_sec(), self.px, self.py, self.yaw))

    def correct(self):
        """use a fresh lidar detection of the locked P_goal to correct the position"""
        with self.lock:
            d = self.new_goal_det
            self.new_goal_det = None
        if d is None or self.goal_raw_o is None or not self.hist:
            return
        if np.linalg.norm(d[1]) < self.corr_min_dist:
            return
        t_meas = d[0].to_sec() - self.det_lag
        h = min(self.hist, key=lambda e: abs(e[0] - t_meas))
        if abs(h[0] - t_meas) > 0.3:
            return
        _, hx, hy, hyaw = h
        c, s = math.cos(hyaw), math.sin(hyaw)
        g = d[1]
        implied = self.goal_raw_o - np.array([c * g[0] - s * g[1], s * g[0] + c * g[1]])
        delta = implied - np.array([hx, hy])
        self.meas_last = implied
        if self.meas0 is None:
            self.meas0 = implied
        if np.linalg.norm(delta) > self.corr_max:
            return
        with self.lock:
            self.px += self.corr_gain * delta[0]
            self.py += self.corr_gain * delta[1]
        self.n_corr += 1

    # ---------------- helpers ----------------
    @staticmethod
    def body_to_dock(p, o):
        x, y, yaw = o[0], o[1], o[2]
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([x + c * p[0] - s * p[1], y + s * p[0] + c * p[1]])

    @staticmethod
    def dock_to_body(p, o):
        dx, dy = p[0] - o[0], p[1] - o[1]
        c, s = math.cos(o[2]), math.sin(o[2])
        return np.array([c * dx + s * dy, -s * dx + c * dy])

    def collect_detections(self, n, timeout=5.0):
        with self.lock:
            self.det = {"p_start": [], "p_goal": []}
            self.collect = True
            self.bias_acc = []  # robot is standing still while collecting -> estimate gyro bias
        t0 = rospy.Time.now()
        r = rospy.Rate(20)
        while not rospy.is_shutdown():
            with self.lock:
                k = min(len(self.det["p_start"]), len(self.det["p_goal"]))
            if k >= n or (rospy.Time.now() - t0).to_sec() > timeout:
                break
            r.sleep()
        with self.lock:
            self.collect = False
            ps, pg = np.array(self.det["p_start"]), np.array(self.det["p_goal"])
            acc, self.bias_acc = self.bias_acc, None
            if acc is not None and len(acc) >= 50 and self.yaw_source != "orientation":
                self.gyro_bias = float(np.mean(acc))
        el = max((rospy.Time.now() - t0).to_sec(), 1e-3)
        hz = min(len(ps), len(pg)) / el
        if hz < self.min_det_hz:
            rospy.logerr("[dock] detector only %.1f Hz (need >= %.1f). System overloaded? check `top` "
                         "(load avg %s) - not moving.", hz, self.min_det_hz, self.loadavg())
            return None
        if len(ps) < n or len(pg) < n:
            return None
        out = []
        for name, A in (("p_start", ps), ("p_goal", pg)):
            med = np.median(A, axis=0)
            inl = np.linalg.norm(A - med, axis=1) <= self.lock_spread
            if inl.mean() < 0.7:
                rospy.logwarn("[dock] %s unstable: only %d/%d samples within %.2f m of median (robot moving?)",
                              name, inl.sum(), len(A), self.lock_spread)
                return None
            out.append(A[inl].mean(axis=0))
        return out[0], out[1]

    @staticmethod
    def loadavg():
        try:
            return open("/proc/loadavg").read().split()[0]
        except Exception:
            return "?"

    def lateral_to_line(self, o):
        """signed distance of the robot from the perpendicular line (start_o -> goal_o)"""
        d = self.goal_o - self.start_o
        n = np.linalg.norm(d)
        if n < 1e-6:
            return 0.0
        u = d / n
        v = np.array([o[0], o[1]]) - self.start_o
        return float(u[0] * v[1] - u[1] * v[0])

    def apply_goal_offset(self, ps, pg):
        """shift P_goal along the perpendicular (start->goal). negative = stop before the line"""
        d = pg - ps
        n = np.linalg.norm(d)
        return pg if n < 1e-6 else pg + d / n * self.goal_offset

    def obstacle_ahead(self):
        m = self.scan
        if m is None:
            return False
        r = np.asarray(m.ranges, dtype=float)
        a = m.angle_min + np.arange(len(r)) * m.angle_increment
        ok = np.isfinite(r)
        x, y = r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])
        box = (x > self.robot_front) & (x < self.robot_front + self.stop_dist) & (np.abs(y) < self.robot_half_w)
        return int(box.sum()) >= self.obs_pts

    def send(self, v=0.0, w=0.0):
        with self.lock:
            self.v_cmd = 0.0 if self.dry_run else float(v)
        if self.dry_run:
            return
        t = Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        self.pub_cmd.publish(t)

    def stop(self):
        with self.lock:
            self.v_cmd = 0.0
        if not self.dry_run:
            for _ in range(3):
                self.pub_cmd.publish(Twist())

    def set_state(self, s):
        rospy.loginfo("[dock] state: %s -> %s", self.state, s)
        self.state = s
        self.state_t = rospy.Time.now()
        self.best_err = None
        self.meas0 = None
        self.line_from = None
        self.pub_state.publish(String(s))

    def abort(self, why):
        rospy.logerr("[dock] ABORT: %s", why)
        self.stop()
        self.set_state("ABORT")

    # ---------------- control primitives ----------------
    def turn_to(self, o, target):
        """rotate in place toward target point. returns True when aligned"""
        return self.turn_to_yaw(o, math.atan2(target[1] - o[1], target[0] - o[0]))

    def turn_to_yaw(self, o, yaw_ref):
        """rotate in place to yaw_ref (dock frame). Stops early by (measured rate x turn_lead)
        because the base keeps turning ~0.5-1 s after a stop command."""
        e = wrap(yaw_ref - o[2])
        with self.lock:
            wz = abs(self.wz_meas)
        if abs(e) <= max(self.yaw_tol, wz * self.turn_lead):
            self.send(0, 0)
            return True
        if self.best_err is None:
            self.err0 = abs(e)
        self.best_err = abs(e) if self.best_err is None else min(self.best_err, abs(e))
        # divergence: error must not grow (wrong IMU / command sign)
        if abs(e) > self.best_err + self.diverge_check:
            self.abort("yaw error growing (%.1f deg) - check IMU yaw sign" % math.degrees(e))
            return False
        # stall: IMU yaw must actually change
        if (rospy.Time.now() - self.state_t).to_sec() > self.stall_time and self.err0 - self.best_err < math.radians(2.0):
            self.abort("no rotation measured by IMU in %.0fs - check motors / wheel_cmd_nano" % self.stall_time)
            return False
        w = max(self.w_min, min(self.w_max, self.k_ang * abs(e)))
        self.send(0, math.copysign(w, e))
        return False

    def drive_to(self, o, target, v_max, line_from=None):
        """drive straight to target FOLLOWING THE LINE line_from -> target (angular velocity corrects both
        heading error and cross-track error). returns True when arrived"""
        p = np.array([o[0], o[1]])
        if line_from is None:
            line_from = p
        d = np.asarray(target) - np.asarray(line_from)
        L = np.linalg.norm(d)
        u = d / L if L > 1e-6 else np.array([math.cos(o[2]), math.sin(o[2])])
        along = float((np.asarray(target) - p) @ u)                    # remaining distance along the line
        e_ct = float(u[0] * (p[1] - line_from[1]) - u[1] * (p[0] - line_from[0]))  # + = robot left of line
        e_th = wrap(math.atan2(u[1], u[0]) - o[2])                     # line heading - robot heading
        dist = float(np.linalg.norm(np.asarray(target) - p))
        if along <= 0.0 or dist <= self.pos_tol:
            self.send(0, 0)
            return True
        self.best_err = along if self.best_err is None else min(self.best_err, along)
        if along > self.best_err + 0.10:
            self.abort("distance growing (%.2f m)" % along)
            return False
        if abs(e_th) > math.radians(20):
            self.abort("heading error %.1f deg to the line while driving" % math.degrees(e_th))
            return False
        if abs(e_ct) > self.max_cross_track:
            self.abort("cross-track error %.2f m from the line" % e_ct)
            return False
        # stall: lidar must see the robot actually moving (prediction alone would always "move")
        if self.obs_since is None and (rospy.Time.now() - self.state_t).to_sec() > self.stall_time \
                and self.meas0 is not None and self.meas_last is not None \
                and np.linalg.norm(self.meas_last - self.meas0) < 0.02:
            self.abort("no motion seen by lidar in %.0fs - check motors / wheel_cmd_nano" % self.stall_time)
            return False
        if self.obstacle_ahead():
            self.send(0, 0)
            if self.obs_since is None:
                self.obs_since = rospy.Time.now()
                rospy.logwarn("[dock] obstacle ahead - paused")
            elif (rospy.Time.now() - self.obs_since).to_sec() > self.obs_timeout:
                self.abort("obstacle did not clear")
            return False
        if self.obs_since is not None:  # obstacle cleared -> restart progress watchdog
            rospy.loginfo("[dock] path clear - resuming")
            self.obs_since = None
            self.state_t = rospy.Time.now()
            self.best_err = None
            self.meas0 = None
        v = max(self.v_min, min(v_max, self.k_lin * along))
        # line following: steer back onto the line (cross-track) and parallel to it (heading)
        w = self.k_head * e_th - self.k_ct * e_ct
        w = max(-self.w_drive_max, min(self.w_drive_max, w))
        self.send(v, w)
        return False

    def align_lidar(self, o, mode="bearing"):
        """rotation-axis correction: stand still -> measure lidar bearing to P_goal -> turn exactly that
        much with the gyro -> repeat. returns True when aligned, False while working, None if aborted"""
        now = rospy.Time.now()
        if self.align_phase == "turn":
            if self.turn_to_yaw(o, self.align_yaw):
                self.align_phase, self.align_settle_t = "settle", now
            return False
        # settle: stand still so the detector's median window only contains post-stop scans
        self.send(0, 0)
        if self.align_settle_t is None:
            self.align_settle_t = now
        if (now - self.align_settle_t).to_sec() < self.align_settle:
            return False
        fresh = lambda d: d is not None and (now - d[0]).to_sec() < 0.3
        if not (fresh(self.last_goal_det) and fresh(self.last_start_det)):
            if (now - self.align_settle_t).to_sec() > self.align_settle + 5.0:
                self.abort("lost elevator detection during ALIGN")
                return None
            return False
        ps_b, pg_b = self.last_start_det[1], self.last_goal_det[1]
        if mode == "perp":   # heading of the perpendicular line (P_start -> P_goal) in the body frame
            e = math.atan2(pg_b[1] - ps_b[1], pg_b[0] - ps_b[0])
        else:                # bearing to P_goal
            gb = self.apply_goal_offset(ps_b, pg_b)
            e = math.atan2(gb[1], gb[0])
        rospy.loginfo("[dock] %s #%d: lidar %s %.2f deg", self.state, self.align_iter,
                      "perpendicular heading" if mode == "perp" else "bearing to goal", math.degrees(e))
        if abs(e) <= self.align_tol:
            return True
        if abs(e) > math.radians(25):
            self.abort("ALIGN bearing %.1f deg too large - check detection" % math.degrees(e))
            return None
        self.align_iter += 1
        if self.align_iter > self.align_max_iter:
            self.abort("ALIGN did not converge in %d turns (last %.1f deg)" % (self.align_max_iter, math.degrees(e)))
            return None
        self.align_yaw = o[2] + e
        self.align_phase = "turn"
        self.best_err = None
        self.state_t = now  # restart stall watchdog for this small turn
        return False

    # ---------------- visualization ----------------
    def publish_plan(self, o):
        if o is None or self.start_o is None:
            return
        hdr = Header(stamp=rospy.Time.now(), frame_id="body")
        s, gl = self.dock_to_body(self.start_o, o), self.dock_to_body(self.goal_o, o)
        arr = MarkerArray()

        def mk(ns, typ, rgba, sc):
            m = Marker(header=hdr, ns=ns, id=0, type=typ, action=Marker.ADD)
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = sc
            m.color = ColorRGBA(*rgba)
            return m

        path = mk("plan_path", Marker.LINE_STRIP, (0.2, 1.0, 0.2, 0.9), 0.04)
        path.points = [Point(0, 0, 0), Point(s[0], s[1], 0), Point(gl[0], gl[1], 0)]
        arr.markers.append(path)
        for ns, p, col in (("plan_start", s, (1, 0, 1, 1)), ("plan_goal", gl, (0, 1, 1, 1))):
            m = mk(ns, Marker.CYLINDER, col, 0.12)
            m.scale.z = 0.3
            m.pose.position = Point(p[0], p[1], 0.15)
            arr.markers.append(m)
        t = mk("plan_state", Marker.TEXT_VIEW_FACING, (1, 1, 1, 1), 0.15)
        t.pose.position = Point(0, 0, 0.6)
        t.text = self.state + (" (DRY RUN)" if self.dry_run else "")
        arr.markers.append(t)
        self.pub_mk.publish(arr)

    # ---------------- main ----------------
    def wait_pose(self, timeout=5.0):
        t0 = rospy.Time.now()
        while not rospy.is_shutdown() and (rospy.Time.now() - t0).to_sec() < timeout:
            o = self.pose()
            if o is not None:
                return o
            rospy.sleep(0.05)
        return None

    def lock_targets(self):
        o = self.wait_pose()
        if o is None:
            rospy.logerr("[dock] no IMU (/imu/data) - is airy (myahrs) running?")
            return False
        res = self.collect_detections(self.lock_n)
        o = self.wait_pose(1.0)
        if res is None:
            rospy.logerr("[dock] could not get stable detections (is pillar_detector.py running and elevator visible?)")
            return False
        if o is None:
            rospy.logerr("[dock] IMU stale while locking")
            return False
        ps_b, pg_b = res
        self.perp_lock = math.atan2(pg_b[1] - ps_b[1], pg_b[0] - ps_b[0])
        with self.lock:
            self.gyro_int_lock = self.gyro_int
        self.goal_raw_o = self.body_to_dock(pg_b, o)
        pg_b = self.apply_goal_offset(ps_b, pg_b)
        self.start_o, self.goal_o = self.body_to_dock(ps_b, o), self.body_to_dock(pg_b, o)
        rospy.loginfo("[dock] LOCKED  P_start(body)=(%.3f, %.3f) dist=%.2fm   P_goal(body)=(%.3f, %.3f) dist=%.2fm",
                      ps_b[0], ps_b[1], np.linalg.norm(ps_b), pg_b[0], pg_b[1], np.linalg.norm(pg_b))
        rospy.loginfo("[dock] plan: turn %.1f deg -> drive %.2f m -> turn %.1f deg -> drive %.2f m",
                      math.degrees(math.atan2(ps_b[1], ps_b[0])), np.linalg.norm(ps_b),
                      math.degrees(wrap(math.atan2(pg_b[1] - ps_b[1], pg_b[0] - ps_b[0]) - math.atan2(ps_b[1], ps_b[0]))),
                      np.linalg.norm(pg_b - ps_b))
        return True

    def run(self):
        rospy.loginfo("[dock] cmd_topic=%s  dry_run=%s  v_max=%.2f  w_max=%.2f  goal_offset=%.2f",
                      self.cmd_topic, self.dry_run, self.v_max, self.w_max, self.goal_offset)
        rospy.sleep(1.0)
        if not self.lock_targets():
            return
        self.set_state("LOCKED")
        self.publish_plan(self.pose())

        if self.dry_run:
            rospy.loginfo("[dock] DRY RUN: plan shown in RViz (/docking/plan). Not moving. Ctrl+C to exit.")
            r = rospy.Rate(5)
            while not rospy.is_shutdown():
                self.publish_plan(self.pose())
                r.sleep()
            return

        if not self.auto_start:
            try:
                input("\n>>> Check the plan in RViz (/docking/plan). Press ENTER to start moving (Ctrl+C to cancel) ")
            except EOFError:
                rospy.logerr("[dock] no terminal for confirmation; use _auto_start:=true")
                return
            # re-lock right before moving (robot may have been touched)
            if not self.lock_targets():
                return

        with self.lock:
            self.px = self.py = 0.0  # dock frame was defined at the last lock with the robot at (0,0)
        d0 = np.linalg.norm(self.dock_to_body(self.start_o, self.pose()))
        self.set_state("TURN_START" if d0 > self.skip_start_dist else "TURN_GOAL")
        r = rospy.Rate(self.rate_hz)
        t_prev, slow = rospy.Time.now(), 0
        while not rospy.is_shutdown() and self.state not in ("DONE", "ABORT"):
            now = rospy.Time.now()
            loop_dt, t_prev = (now - t_prev).to_sec(), now
            slow = slow + 1 if (loop_dt > self.max_loop_dt and not self.skip_dt) else 0
            self.skip_dt = False
            if slow >= 3:
                self.abort("control loop too slow (%.2fs, load avg %s) - system overloaded" % (loop_dt, self.loadavg()))
                break
            self.predict()
            # lidar correction only on the final straight (robot faces the elevator then);
            # while turning/driving to P_start the structure may be out of view -> dead reckoning only
            if self.state == "DRIVE_GOAL" and self.track_goal:
                self.correct()
            else:
                with self.lock:
                    self.new_goal_det = None
            o = self.pose()
            if o is None:
                self.abort("IMU stale")
                break
            st = self.state
            if st == "TURN_START":
                if self.turn_to(o, self.start_o):
                    self.set_state("DRIVE_START")
            elif st == "DRIVE_START":
                if self.line_from is None:
                    self.line_from = np.array([o[0], o[1]])
                if self.drive_to(o, self.start_o, self.v_max, self.line_from):
                    self.set_state("TURN_GOAL")
            elif st == "TURN_GOAL":
                # rotate toward the REMEMBERED P_goal (= along the remembered perpendicular)
                if self.turn_to(o, self.goal_o):
                    self.set_state("REDETECT" if self.refine else "DRIVE_GOAL")
            elif st == "REDETECT":
                # robot now faces the elevator: re-detect the structure and redefine the goal
                self.send(0, 0)
                if (rospy.Time.now() - self.state_t).to_sec() > 1.5:  # base keeps turning ~1 s after stop
                    res = self.collect_detections(self.lock_n)
                    o = self.pose()
                    self.last_pred_t = None  # robot stopped while collecting: don't integrate
                    self.skip_dt = True      # the blocking collect is not an overload
                    if res is None or o is None:
                        self.redetect_tries += 1
                        if self.redetect_tries >= 3:
                            self.abort("elevator not re-detected at P_start (3 tries)")
                        else:
                            rospy.logwarn("[dock] re-detect failed, retry %d/3", self.redetect_tries)
                            self.state_t = rospy.Time.now()
                        continue
                    ps_b, pg_b = res
                    raw_new = self.body_to_dock(pg_b, o)
                    g_new = self.body_to_dock(self.apply_goal_offset(ps_b, pg_b), o)
                    jump = np.linalg.norm(g_new - self.goal_o)
                    if jump > self.refine_max_jump:
                        self.abort("re-detected goal differs %.2f m from remembered one (> %.2f) - check detection"
                                   % (jump, self.refine_max_jump))
                        continue
                    self.goal_o, self.goal_raw_o = g_new, raw_new
                    self.start_o = self.body_to_dock(ps_b, o)
                    gb = self.dock_to_body(self.goal_o, o)
                    lat = self.lateral_to_line(o)
                    rospy.loginfo("[dock] re-detected: goal moved %.3f m, heading error to goal %.1f deg, "
                                  "lateral offset from perpendicular %.3f m",
                                  jump, math.degrees(math.atan2(gb[1], gb[0])), lat)
                    # gyro calibration hint: robot rotation measured by lidar (perpendicular direction
                    # in body frame at LOCK vs now) vs integrated gyro since LOCK
                    perp_now = math.atan2(pg_b[1] - ps_b[1], pg_b[0] - ps_b[0])
                    rot_lidar = wrap(self.perp_lock - perp_now)
                    rot_gyro = self.gyro_int - self.gyro_int_lock
                    if abs(rot_gyro) > math.radians(10):
                        rospy.loginfo("[dock] rotation since LOCK: lidar %.1f deg, gyro %.1f deg -> suggested _gyro_scale:=%.3f "
                                      "(now %.3f, bias %.4f rad/s)", math.degrees(rot_lidar), math.degrees(rot_gyro),
                                      rot_lidar / rot_gyro, self.gyro_scale, self.gyro_bias)
                    self.align_settle_t = None
                    self.align_phase, self.align_iter = "settle", 0
                    self.set_state("ALIGN")
            elif st == "ALIGN":
                # rotation-axis correction using the LIVE lidar bearing to P_goal (robot faces the elevator)
                done = self.align_lidar(o, mode=self.align_mode)
                if done is None:
                    continue
                if done:
                    # re-anchor targets in the dock frame at this exact pose (robot stopped, aligned)
                    o = self.pose()
                    ps_b, pg_b = self.last_start_det[1], self.last_goal_det[1]
                    self.goal_raw_o = self.body_to_dock(pg_b, o)
                    gb = self.apply_goal_offset(ps_b, pg_b)
                    # final straight follows the CENTER LINE P_start -> P_goal (line following removes the
                    # remaining small lateral offset while driving)
                    gb_drive = gb
                    self.goal_o = self.body_to_dock(gb_drive, o)
                    self.start_o = self.body_to_dock(ps_b, o)
                    self.goal_line_from = self.start_o
                    rospy.loginfo("[dock] aligned (%s): goal in body (%.3f, %.3f) -> drive straight %.3f m, "
                                  "lateral offset to the center line %.3f m", self.align_mode, gb[0], gb[1],
                                  gb_drive[0], gb[1])
                    if self.align_mode == "perp" and abs(gb[1]) > self.lat_tol and self.lat_iter < self.lat_max_iter:
                        # sideways onto the center line: turn 90 deg -> drive |offset| -> ALIGN again
                        self.lat_iter += 1
                        self.lat_target_o = self.body_to_dock(np.array([0.0, gb[1]]), o)
                        self.perp_yaw_o = o[2]  # current heading == perpendicular (just aligned)
                        rospy.loginfo("[dock] lateral fix #%d: %.3f m %s", self.lat_iter, abs(gb[1]),
                                      "left" if gb[1] > 0 else "right")
                        self.set_state("LAT_TURN")
                        continue
                    if abs(gb[1]) > self.lat_tol:
                        rospy.logwarn("[dock] lateral offset %.3f m remains after %d fixes", gb[1], self.lat_iter)
                    self.set_state("DRIVE_GOAL")
            elif st == "LAT_TURN":
                if self.turn_to(o, self.lat_target_o):
                    self.set_state("LAT_DRIVE")
            elif st == "LAT_DRIVE":
                if self.line_from is None:
                    self.line_from = np.array([o[0], o[1]])
                if self.drive_to(o, self.lat_target_o, self.v_goal_max, self.line_from):
                    self.stop()
                    self.set_state("LAT_RETURN")
            elif st == "LAT_RETURN":
                # turn back to the remembered perpendicular heading (gyro) so the elevator is in view again
                if self.turn_to_yaw(o, self.perp_yaw_o):
                    self.align_settle_t = None
                    self.align_phase, self.align_iter = "settle", 0
                    self.set_state("ALIGN")
            elif st == "DRIVE_GOAL":
                if self.drive_to(o, self.goal_o, self.v_goal_max, self.goal_line_from):
                    self.stop()
                    e = self.dock_to_body(self.goal_o, o)
                    rospy.loginfo("[dock] reached goal. residual (body): x=%.3f y=%.3f  (lidar corrections: %d)",
                                  e[0], e[1], self.n_corr)
                    if self.final_align:
                        self.align_settle_t = None
                        self.align_phase, self.align_iter = "settle", 0
                        self.set_state("FINAL_ALIGN")
                        continue
                    self.set_state("DONE")
                    e = self.dock_to_body(self.goal_o, o)
                    rospy.loginfo("[dock] DONE. residual to goal (body): x=%.3f y=%.3f  (lidar corrections: %d)",
                                  e[0], e[1], self.n_corr)
            elif st == "FINAL_ALIGN":
                # rotate in place so the robot heading matches the perpendicular line (ready to enter)
                done = self.align_lidar(o, mode="perp")
                if done is None:
                    continue
                if done:
                    self.stop()
                    self.set_state("DONE")
                    rospy.loginfo("[dock] DONE (final heading aligned to the perpendicular)")
            self.publish_plan(o)
            r.sleep()
        self.stop()


if __name__ == "__main__":
    rospy.init_node("docking_controller")
    try:
        DockingController().run()
    except rospy.ROSInterruptException:
        pass
    sys.exit(0)
