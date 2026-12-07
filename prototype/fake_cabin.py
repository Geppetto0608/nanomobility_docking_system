#!/usr/bin/env python3
"""Fake robot + raycast 2D lidar in an elevator lobby/cabin (geometry measured on the real elevator).
Run on a SEPARATE master (e.g. ROS_MASTER_URI=http://localhost:11411). World x = cabin axis.
Robot: 0.3 s dead time + 0.5 s lag, gyro scale 0.93 + bias, 5% wheel slip. Publishes /scan_rs_raw, /imu/data."""
import rospy, math, numpy as np, collections, sys
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Imu, LaserScan
rospy.init_node('fake_cabin')
x, y, th = 0.0, float(sys.argv[1]) if len(sys.argv) > 1 else 0.03, math.radians(float(sys.argv[2]) if len(sys.argv) > 2 else -3.5)
F, J, B, YL, YR, D = 0.57, 0.30, 2.74, 0.92, -1.02, 0.47
W = [((F, D), (F, 2.5)), ((F, -D), (F, -2.5)),                 # landing front wall (pillar faces)
     ((F, D), (F + J, D)), ((F, -D), (F + J, -D)),             # jambs
     ((F + J, D), (F + J, YL)), ((F + J, -D), (F + J, YR)),     # cabin front wall (inside)
     ((F + J, YL), (B, YL)), ((F + J, YR), (B, YR)),            # cabin side walls
     ((B, YR), (B, YL)),                                       # back wall
     ((-1.5, -2.5), (-1.5, 2.5))]                              # wall behind the robot
W = np.array([[a[0], a[1], b[0], b[1]] for a, b in W])
door_t = float(sys.argv[3]) if len(sys.argv) > 3 else -1  # seconds after start: door closes (test)
DOOR = np.array([[F + J - 0.02, -D, F + J - 0.02, D]]); t_start = None
ang = -math.pi + np.arange(1441) * 0.0043633
cmdq = collections.deque(); v = w = va = wa = 0.0; tcmd = rospy.Time(0)
def cb(m):
    global tcmd; tcmd = rospy.Time.now(); cmdq.append((rospy.Time.now().to_sec() + 0.3, m.linear.x, m.angular.z))
rospy.Subscriber('/cmd_vel_pri', Twist, cb)
pi = rospy.Publisher('/imu/data', Imu, queue_size=10); ps = rospy.Publisher('/scan_rs_raw', LaserScan, queue_size=1)
def raycast():
    global W
    if door_t > 0 and t_start and rospy.Time.now().to_sec() - t_start > door_t and len(W) < 11:
        W = np.vstack([W, DOOR]); print('DOOR CLOSED', flush=True)
    d = np.c_[np.cos(ang + th), np.sin(ang + th)]
    o = np.array([x, y]); best = np.full(len(ang), np.inf)
    for x1, y1, x2, y2 in W:
        s = np.array([x2 - x1, y2 - y1]); q = np.array([x1, y1]) - o
        den = d[:, 0] * s[1] - d[:, 1] * s[0]
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (q[0] * s[1] - q[1] * s[0]) / den; u = (q[0] * d[:, 1] - q[1] * d[:, 0]) / den
        ok = (np.abs(den) > 1e-9) & (t > 0) & (u >= 0) & (u <= 1)
        best = np.where(ok & (t < best), t, best)
    best = best + np.random.normal(0, 0.008, len(best))
    best[best > 10] = np.inf
    return best
r = rospy.Rate(100); k = 0; log = rospy.Time.now(); t_start = rospy.Time.now().to_sec()
while not rospy.is_shutdown():
    nowt = rospy.Time.now().to_sec()
    while cmdq and cmdq[0][0] <= nowt: _, v, w = cmdq.popleft()
    if (rospy.Time.now() - tcmd).to_sec() > 0.5: v = w = 0.0
    va += (v - va) * 0.02; wa += (w - wa) * 0.02
    x += 0.95 * va * 0.01 * math.cos(th); y += 0.95 * va * 0.01 * math.sin(th); th += wa * 0.01
    im = Imu(); im.header.stamp = rospy.Time.now(); im.orientation.w = 1.0
    im.angular_velocity.z = 0.93 * wa + 0.0025 + np.random.normal(0, 0.002); pi.publish(im)
    k += 1
    if k % 10 == 0:
        sc = LaserScan(); sc.header.stamp = rospy.Time.now(); sc.header.frame_id = 'body'; sc.header.seq = k
        sc.angle_min = -math.pi; sc.angle_increment = 0.0043633; sc.ranges = raycast().tolist(); ps.publish(sc)
    if (rospy.Time.now() - log).to_sec() > 1.0:
        log = rospy.Time.now(); print('SIM pose x=%.3f y=%.3f yaw=%.2f  (cabin center x=%.3f y=%.3f)' % (x, y, math.degrees(th), (F + J + B) / 2, (YL + YR) / 2), flush=True)
    r.sleep()
