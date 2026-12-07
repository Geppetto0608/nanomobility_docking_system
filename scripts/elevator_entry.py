#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Elevator ENTRY: robot is docked in front of the elevator (after docking_controller.py) and the door is OPEN.
Drive into the cabin and stop at the cabin center, aligned with the cabin axis. Inside perception = back wall
and side walls of the cabin (scripts/cabin_perception.py).

Sequence
  1. C_MEASURE   : stand still, measure the cabin (back wall, landing front wall). Abort if the door looks closed.
  2. C_ALIGN     : heading perpendicular to the back wall (stand still -> lidar measure -> gyro turn, repeat)
  3. C_ENTER     : follow the cabin axis straight in; stop when the LIVE back-wall distance reaches
                   (back - front_inner)/2  (= cabin center depth). front_inner = landing wall + jamb depth.
  4. C_SIDE      : stand still inside, measure both side walls -> lateral offset of the cabin center
  5. LAT_TURN / LAT_DRIVE / LAT_RETURN : if |offset| > lateral_tol: turn 90 deg, drive the offset, turn back
  6. C_FINAL     : heading perpendicular to the back wall again
  7. C_APPROACH  : straight on to ~stop_back_dist (robot center to back wall, default 0.50 m), then C_FINAL again
  8. DONE        : report back-wall distance, lateral offset, heading

Pose: integrated gyro + commanded speed (see docking_controller.py). Safety: ENTER confirmation (unless
~auto_start), forward obstacle box (people inside -> pause), stall/divergence/overload checks, Ctrl+C stops.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import math
import sys

import numpy as np
import rospy
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA, Header
from visualization_msgs.msg import Marker, MarkerArray

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cabin_perception as cp  # noqa: E402
from docking_controller import DockingController, wrap  # noqa: E402


class ElevatorEntry(DockingController):
    def __init__(self):
        DockingController.__init__(self)
        g = lambda n, d: rospy.get_param("~" + n, d)
        self.jamb_depth = g("jamb_depth", 0.30)          # landing wall face -> cabin inside [m]
        self.min_cabin_depth = g("min_cabin_depth", 1.0)  # back - front_inner must exceed (door open)
        self.min_cabin_width = g("min_cabin_width", 0.9)
        self.center_bias = g("center_depth_bias", 0.0)   # + = stop deeper than the geometric center [m]
        # FINAL stop: robot center (body origin) this far from the back wall [m]. Lateral fix / alignment are done
        # first at the cabin center depth (room to turn), then the robot only drives straight to this distance.
        self.stop_back = g("stop_back_dist", 0.50)
        self.approached = False
        self.enter_v = g("enter_speed", 0.07)
        self.stop_lead = g("stop_lead", 0.8)              # s; base response lag compensation for stopping
        self.measure_n = g("measure_scans", 8)
        self.lat_tol = g("lateral_tol", 0.05)
        self.pub_cabin = rospy.Publisher("/docking/cabin", MarkerArray, queue_size=1)
        self.cab = None             # last stationary cabin measurement (dict, body frame at that time)
        self.target_back = None     # back-wall distance at the cabin center
        self.travel_cap_o = None    # dead-reckoned safety cap point for C_ENTER
        self.last_vis_t = rospy.Time(0)
        # forward obstacle box OFF by default for entry: reflections around the doorway (sill / door frame)
        # kept triggering it. Entry relies on the back wall only (+ door-closing check below).
        self.entry_obstacle_check = g("obstacle_check", False)
        self.door_close_tol = g("door_close_tol", 0.4)  # m; ahead nearer than expected by this -> stop
        self.door_since = None
        self.last_back_near = None
        self.back0 = None

    # ---------------- perception ----------------
    def points_from(self, m):
        return cp.scan_points(m.ranges, m.angle_min, m.angle_increment, r_max=5.0,
                              self_x=self.robot_front, self_y=self.robot_half_w + 0.06)

    def measure(self, m):
        # outside: the back wall is > 1 m away (excludes the landing wall at ~0.6 m);
        # inside (after C_ENTER started): the back wall may be as close as 0.5 m
        mb = 1.0 if self.state in ("C_MEASURE", "C_ALIGN") else (0.3 if self.approached else 0.5)
        return cp.measure_cabin(self.points_from(m), jamb_depth=self.jamb_depth, min_back_dist=mb)

    def measure_still(self, n=None):
        """median cabin measurement over n fresh scans while standing still (also re-estimates gyro bias)"""
        n = n or self.measure_n
        with self.lock:
            self.bias_acc = []
        res, last_seq, t0 = [], None, rospy.Time.now()
        while not rospy.is_shutdown() and len(res) < n and (rospy.Time.now() - t0).to_sec() < 5.0:
            m = self.scan
            if m is not None and m.header.seq != last_seq:
                last_seq = m.header.seq
                c = self.measure(m)
                if c is not None:
                    res.append(c)
            rospy.sleep(0.02)
        with self.lock:
            acc, self.bias_acc = self.bias_acc, None
            if acc and len(acc) >= 50 and self.yaw_source != "orientation":
                self.gyro_bias = float(np.mean(acc))
        self.last_pred_t = None
        self.skip_dt = True
        if len(res) < max(3, n // 2):
            return None
        med = lambda k: float(np.median([r[k] for r in res if r[k] is not None])) \
            if any(r[k] is not None for r in res) else None
        out = dict(res[-1])
        for k in ("back", "front", "left", "right", "center_lat", "width", "heading"):
            out[k] = med(k)
        if out["front"] is not None:
            out["front_inner"] = out["front"] + self.jamb_depth
        return out

    def live_back(self, expect=None):
        """back-wall distance from the latest scan, same rule as cabin_perception:
        back-wall points (band around the expected wall, inside the cabin width) -> depth of the FARTHEST point.
        robot is ~aligned with the cabin axis here, so depth = body x."""
        m = self.scan
        if m is None or self.cab is None:
            return None
        P = self.points_from(m)
        e0, e1 = self.cab["back_extent"]
        # stay 0.15 m inside the back wall's ends: near the corners the SIDE walls run toward the robot
        lat_ok = (P[:, 1] > e0 + 0.15) & (P[:, 1] < e1 - 0.15)
        if expect is None:
            sel = lat_ok & (np.abs(P[:, 1]) < 0.3) & (P[:, 0] > 0.3)
            if sel.sum() < 5:
                return None
            xs = np.sort(P[sel, 0])
            expect = float(np.median(xs[-max(5, len(xs) // 3):]))
        sel = lat_ok & (np.abs(P[:, 0] - expect) < 0.30) & (P[:, 0] > 0.3)
        if sel.sum() < 8:
            return None
        X = P[sel, 0]
        # drop isolated far outliers (multipath behind the wall) before taking the farthest point
        med = np.median(X)
        mad = np.median(np.abs(X - med)) + 1e-3
        X = X[X < med + 3.0 * 1.4826 * mad + 0.02]
        self.last_back_near = float(np.percentile(X, 5))  # nearest parts of the wall (handrails etc.)
        return float(np.max(X))

    def obstacle_ahead(self):
        if not self.entry_obstacle_check:
            return False
        return DockingController.obstacle_ahead(self)

    # ---------------- generic "measure still -> gyro turn" heading alignment ----------------
    def align_cabin(self, o):
        """returns True aligned / False working / None aborted"""
        now = rospy.Time.now()
        if self.align_phase == "turn":
            if self.turn_to_yaw(o, self.align_yaw):
                self.align_phase, self.align_settle_t = "settle", now
            return False
        self.send(0, 0)
        if self.align_settle_t is None:
            self.align_settle_t = now
        if (now - self.align_settle_t).to_sec() < self.align_settle:
            return False
        c = getattr(self, "skip_first_measure", None) or self.measure_still(5)
        self.skip_first_measure = None
        if c is None:
            self.abort("cabin not visible during alignment (door closed?)")
            return None
        self.cab = c
        e = c["heading"]
        rospy.loginfo("[entry] %s #%d: heading error to cabin axis %.2f deg", self.state, self.align_iter, math.degrees(e))
        if abs(e) <= self.align_tol:
            return True
        if abs(e) > math.radians(30):
            self.abort("heading error %.1f deg too large" % math.degrees(e))
            return None
        self.align_iter += 1
        if self.align_iter > self.align_max_iter:
            self.abort("alignment did not converge")
            return None
        o = self.pose()
        self.align_yaw = o[2] + e
        self.align_phase = "turn"
        self.best_err = None
        self.state_t = rospy.Time.now()
        return False

    def start_align(self, state):
        self.align_settle_t = None
        self.align_phase, self.align_iter = "settle", 0
        self.set_state(state)

    # ---------------- RViz ----------------
    def publish_cabin(self, c, target_back=None):
        if c is None:
            return
        hdr = Header(stamp=rospy.Time.now(), frame_id="body")
        arr = MarkerArray()
        arr.markers.append(Marker(header=hdr, action=Marker.DELETEALL))
        ax = c["axis"]
        lf = np.array([-ax[1], ax[0]])

        def mk(ns, typ, rgba, sc, mid=0):
            m = Marker(header=hdr, ns=ns, id=mid, type=typ, action=Marker.ADD)
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = sc
            m.color = ColorRGBA(*rgba)
            m.lifetime = rospy.Duration(1.0)
            return m

        P = lambda v, z=0.0: Point(float(v[0]), float(v[1]), z)
        bw = mk("back_wall", Marker.POINTS, (1, 0.3, 0.3, 1), 0.05)
        bw.points = [P(p) for p in c["back_pts"]]
        arr.markers.append(bw)
        e0, e1 = c["back_extent"]
        box = mk("cabin_box", Marker.LINE_STRIP, (0.3, 0.8, 1, 1), 0.03)
        fi = c["front_inner"] if c.get("front_inner") is not None else c["back"] - 1.5
        L = c["left"] if c["left"] is not None else e1
        R = c["right"] if c["right"] is not None else e0
        box.points = [P(ax * fi + lf * L), P(ax * c["back"] + lf * L), P(ax * c["back"] + lf * R), P(ax * fi + lf * R),
                      P(ax * fi + lf * L)]
        arr.markers.append(box)
        tb = target_back if target_back is not None else 0.5 * (c["back"] - fi)
        ctr = ax * (c["back"] - tb) + lf * c["center_lat"]
        m = mk("cabin_center", Marker.CYLINDER, (0, 1, 0.3, 0.9), 0.15)
        m.scale.z = 0.4
        m.pose.position = P(ctr, 0.2)
        arr.markers.append(m)
        t = mk("cabin_info", Marker.TEXT_VIEW_FACING, (1, 1, 0, 1), 0.12)
        t.pose.position = P(ctr, 0.7)
        t.text = "%s  back=%.2f  lat=%.2f (%s)  head=%.1fdeg  W=%.2f" % (
            self.state, c["back"], c["center_lat"], c["lat_src"], math.degrees(c["heading"]), c["width"])
        arr.markers.append(t)
        self.pub_cabin.publish(arr)

    # ---------------- main ----------------
    def run(self):
        rospy.loginfo("[entry] cmd_topic=%s dry_run=%s speed=%.2f jamb_depth=%.2f obstacle_box=%s", self.cmd_topic,
                      self.dry_run, self.enter_v, self.jamb_depth, self.entry_obstacle_check)
        if self.wait_pose() is None:
            rospy.logerr("[entry] no IMU")
            return
        rospy.sleep(1.0)
        self.set_state("C_MEASURE")
        c = self.measure_still(10)
        if c is None:
            rospy.logerr("[entry] cabin not detected (back wall not visible) - is the door open?")
            return
        self.cab = c
        if c["front"] is None:
            rospy.logerr("[entry] landing front wall not found - cannot locate the cabin entrance")
            return
        depth = c["back"] - c["front_inner"]
        if depth < self.min_cabin_depth or c["width"] < self.min_cabin_width:
            rospy.logerr("[entry] cabin too small (depth %.2f, width %.2f) - door closed or wrong target?", depth, c["width"])
            return
        if self.stop_back < self.robot_front + 0.03:
            rospy.logerr("[entry] stop_back_dist %.2f m < robot_front %.2f + 0.03 m -> the bumper would touch the back "
                         "wall. Increase _stop_back_dist or set the real _robot_front.", self.stop_back, self.robot_front)
            return
        self.target_back = 0.5 * depth - self.center_bias
        travel = c["back"] - self.target_back
        rospy.loginfo("[entry] cabin: back %.3f m, landing wall %.3f m, inside from %.3f m, depth %.2f, width %.2f, "
                      "heading err %.1f deg, center lat %.3f (%s)", c["back"], c["front"], c["front_inner"], depth,
                      c["width"], math.degrees(c["heading"]), c["center_lat"], c["lat_src"])
        rospy.loginfo("[entry] plan: align -> drive %.2f m in (stop at back-wall distance %.2f m) -> side walls / lateral "
                      "fix -> align -> straight to back-wall distance %.2f m (bumper ~%.2f m from the wall)",
                      travel, self.target_back, self.stop_back, self.stop_back - self.robot_front)
        self.publish_cabin(c, self.target_back)

        if self.dry_run:
            rospy.loginfo("[entry] DRY RUN: cabin shown in RViz (/docking/cabin). Not moving.")
            r = rospy.Rate(2)
            while not rospy.is_shutdown():
                m = self.scan
                if m is not None:
                    self.publish_cabin(self.measure(m))
                r.sleep()
            return
        if not self.auto_start:
            try:
                input("\n>>> Door OPEN and cabin clear? Check RViz (/docking/cabin). ENTER to go in (Ctrl+C cancel) ")
            except EOFError:
                rospy.logerr("[entry] no terminal for confirmation; use _auto_start:=true")
                return

        with self.lock:
            self.px = self.py = 0.0
        self.start_align("C_ALIGN")
        if abs(c["heading"]) <= self.align_tol:
            # already aligned at C_MEASURE: skip the settle/measure cycle (the door may close soon)
            self.align_settle_t = rospy.Time.now() - rospy.Duration(self.align_settle + 1.0)
            self.skip_first_measure = c
        else:
            self.skip_first_measure = None
        r = rospy.Rate(self.rate_hz)
        t_prev, slow = rospy.Time.now(), 0
        while not rospy.is_shutdown() and self.state not in ("DONE", "ABORT"):
            now = rospy.Time.now()
            loop_dt, t_prev = (now - t_prev).to_sec(), now
            slow = slow + 1 if (loop_dt > self.max_loop_dt and not self.skip_dt) else 0
            self.skip_dt = False
            if slow >= 3:
                self.abort("control loop too slow (%.2fs, load %s)" % (loop_dt, self.loadavg()))
                break
            self.predict()
            o = self.pose()
            if o is None:
                self.abort("IMU stale")
                break
            st = self.state

            if st in ("C_ALIGN", "C_FINAL"):
                done = self.align_cabin(o)
                if done is None:
                    continue
                if done and st == "C_ALIGN":
                    # plan the straight entry along the (now aligned) heading
                    c = self.cab
                    self.target_back = 0.5 * (c["back"] - c["front_inner"]) - self.center_bias
                    travel = c["back"] - self.target_back
                    o = self.pose()
                    h = np.array([math.cos(o[2]), math.sin(o[2])])
                    self.line_from = np.array([o[0], o[1]])
                    self.enter_line_from = self.line_from.copy()
                    self.travel_cap_o = self.line_from + h * (travel + 0.30)
                    self.back0 = c["back"]
                    rospy.loginfo("[entry] aligned. entering: %.2f m (stop at back %.2f m)", travel, self.target_back)
                    self.set_state("C_ENTER")
                elif done and st == "C_FINAL" and not self.approached and self.stop_back < self.target_back - 0.03:
                    c = self.cab
                    o = self.pose()
                    h = np.array([math.cos(o[2]), math.sin(o[2])])
                    self.line_from = np.array([o[0], o[1]])
                    self.approach_from = self.line_from.copy()
                    self.approach_back0 = c["back"]
                    self.travel_cap_o = self.line_from + h * (c["back"] - self.stop_back + 0.10)
                    rospy.loginfo("[entry] centered. approaching the back wall: %.3f -> %.3f m", c["back"], self.stop_back)
                    self.approached = True
                    self.set_state("C_APPROACH")
                elif done and st == "C_FINAL":
                    self.stop()
                    self.set_state("DONE")
                    c = self.measure_still(10)
                    if c is not None:
                        self.publish_cabin(c, self.target_back)
                        rospy.loginfo("[entry] DONE. back wall %.3f m (target %.3f), lateral offset to cabin center %.3f m "
                                      "(%s), heading err %.2f deg, cabin width %.2f",
                                      c["back"], self.stop_back if self.approached else self.target_back, c["center_lat"], c["lat_src"],
                                      math.degrees(c["heading"]), c["width"])

            elif st == "C_ENTER":
                trav = float(np.linalg.norm(np.array([o[0], o[1]]) - self.enter_line_from))
                expect = self.back0 - trav
                # stop distance: back-wall points around the expected wall -> farthest point
                lb = self.live_back(expect)
                # door-closing check: whatever is straight ahead (not limited to the expected wall band)
                ahead = self.live_back(None)
                if ahead is not None and ahead < expect - self.door_close_tol:
                    lb = ahead
                    self.send(0, 0)
                    if self.door_since is None:
                        self.door_since = now
                        rospy.logwarn("[entry] ahead %.2f m but back wall expected at %.2f m - door closing or "
                                      "object - STOP", lb, expect)
                    elif (now - self.door_since).to_sec() > 5.0:
                        self.abort("door closed / object in the cabin (ahead %.2f m, expected %.2f m)" % (lb, expect))
                    r.sleep()
                    continue
                if self.door_since is not None:
                    rospy.loginfo("[entry] clear again - resuming")
                    self.door_since = None
                    self.state_t = now
                    self.best_err = None
                if (now - self.last_vis_t).to_sec() > 0.45:
                    rospy.loginfo_throttle(1.0, "[entry] entering: back wall %s m (target %.3f)" %
                                           (None if lb is None else round(lb, 3), self.target_back))
                # stop early by (speed x stop_lead): the base keeps rolling ~0.8 s after a stop command
                if lb is not None and lb <= self.target_back + self.enter_v * self.stop_lead:
                    self.stop()
                    rospy.loginfo("[entry] reached center depth: back wall %.3f m", lb)
                    self.set_state("C_SIDE")
                    continue
                if self.drive_to(o, self.travel_cap_o, self.enter_v, self.enter_line_from):
                    self.abort("travelled the planned distance + 0.30 m without seeing the center depth (lidar)")

            elif st == "C_APPROACH":
                trav0 = float(np.linalg.norm(np.array([o[0], o[1]]) - self.approach_from))
                lb = self.live_back(self.approach_back0 - trav0)
                if lb is not None and lb <= self.stop_back + self.enter_v * self.stop_lead:
                    self.stop()
                    rospy.loginfo("[entry] at final depth: back wall %.3f m", lb)
                    self.start_align("C_FINAL")
                elif lb is not None and self.last_back_near is not None and \
                        self.last_back_near < self.robot_front + 0.03 + self.enter_v * self.stop_lead:
                    # distance uses the FARTHEST wall point; protect the bumper against the NEAREST wall parts
                    self.stop()
                    rospy.logwarn("[entry] nearest back-wall parts at %.2f m (bumper %.2f m) - stopping here "
                                  "(farthest %.2f m)", self.last_back_near, self.robot_front, lb)
                    self.start_align("C_FINAL")
                elif self.drive_to(o, self.travel_cap_o, self.enter_v, self.approach_from):
                    self.abort("travelled the planned approach + 0.10 m without reaching the stop distance (lidar)")

            elif st == "C_SIDE" and (now - self.state_t).to_sec() < 1.5:
                self.send(0, 0)  # let the base settle (it keeps moving ~1 s after a stop command)
            elif st == "C_SIDE":
                c = self.measure_still(10)
                if c is None:
                    self.abort("cabin not visible from inside")
                    continue
                self.cab = c
                self.publish_cabin(c, self.target_back)
                off = c["center_lat"]
                rospy.loginfo("[entry] inside: left wall %s, right wall %s -> cabin center lateral %.3f m (%s), back %.3f",
                              None if c["left"] is None else round(c["left"], 3),
                              None if c["right"] is None else round(c["right"], 3), off, c["lat_src"], c["back"])
                if abs(off) > self.lat_tol and self.lat_iter < self.lat_max_iter:
                    self.lat_iter += 1
                    self.perp_yaw_o = o[2] + c["heading"]
                    lf = np.array([-c["axis"][1], c["axis"][0]])
                    self.lat_target_o = self.body_to_dock(lf * off, o)
                    rospy.loginfo("[entry] lateral fix #%d: %.3f m %s", self.lat_iter, abs(off), "left" if off > 0 else "right")
                    self.set_state("LAT_TURN")
                else:
                    self.start_align("C_FINAL")

            elif st == "LAT_TURN":
                if self.turn_to(o, self.lat_target_o):
                    self.set_state("LAT_DRIVE")
            elif st == "LAT_DRIVE":
                if self.line_from is None:
                    self.line_from = np.array([o[0], o[1]])
                if self.drive_to(o, self.lat_target_o, self.enter_v, self.line_from):
                    self.stop()
                    self.set_state("LAT_RETURN")
            elif st == "LAT_RETURN":
                if self.turn_to_yaw(o, self.perp_yaw_o):
                    self.set_state("C_SIDE")

            if (now - self.last_vis_t).to_sec() > 0.5 and self.state in ("C_ENTER", "C_APPROACH") and self.scan is not None:
                self.last_vis_t = now
                cc = self.measure(self.scan)
                if cc is not None:
                    self.publish_cabin(cc, self.target_back)
            r.sleep()
        self.stop()


if __name__ == "__main__":
    rospy.init_node("elevator_entry")
    try:
        ElevatorEntry().run()
    except rospy.ROSInterruptException:
        pass
    sys.exit(0)
