#!/usr/bin/env python3
"""Fake robot (actuator: 0.3 s dead time + 0.5 s lag; IMU: orientation reports 1/3 of rotation, gyro scale 0.9 + bias 0.0026 rad/s, like the real one) for testing docking_controller on a SEPARATE master. Elevator center at world (2.3,0.2),
perpendicular +x. Robot starts at (0,0) yaw -30deg. Detection blacked out while |yaw-to-elevator|>60deg
(simulates losing the structure during turns). Wheel slip 5% on linear."""
import rospy, math, numpy as np
from geometry_msgs.msg import Twist, PointStamped
from sensor_msgs.msg import Imu, LaserScan
from tf.transformations import quaternion_from_euler
rospy.init_node('fake_robot')
x,y,th=0.0,0.0,math.radians(-30); v=w=0.0; tcmd=rospy.Time(0)
C=np.array([2.3,0.2]); n=np.array([1.0,0.0]); start=C-n*1.2; goal=C
import collections
cmdq=collections.deque(); va=wa=0.0
def cb(m):
    global tcmd; tcmd=rospy.Time.now(); cmdq.append((rospy.Time.now().to_sec()+0.3, m.linear.x, m.angular.z))
rospy.Subscriber('/cmd_vel_pri',Twist,cb)
pi=rospy.Publisher('/imu/data',Imu,queue_size=10); ps=rospy.Publisher('/docking/p_start',PointStamped,queue_size=5)
pg=rospy.Publisher('/docking/p_goal',PointStamped,queue_size=5); psc=rospy.Publisher('/scan_rs_raw',LaserScan,queue_size=1)
def tob(p):
    d=p-np.array([x,y]); c,s=math.cos(th),math.sin(th); return c*d[0]+s*d[1], -s*d[0]+c*d[1]
r=rospy.Rate(100); k=0; log=rospy.Time.now()
while not rospy.is_shutdown():
    nowt=rospy.Time.now().to_sec()
    while cmdq and cmdq[0][0]<=nowt: _,v,w=cmdq.popleft()
    if (rospy.Time.now()-tcmd).to_sec()>0.5: v=w=0.0
    va+= (v-va)*0.01/0.5; wa+=(w-wa)*0.01/0.5
    dt=0.01; x+=0.95*va*dt*math.cos(th); y+=0.95*va*dt*math.sin(th); th+=wa*dt
    q=quaternion_from_euler(0,0,th/3.0); im=Imu(); im.header.stamp=rospy.Time.now(); im.orientation.x,im.orientation.y,im.orientation.z,im.orientation.w=q
    im.angular_velocity.z=0.9*wa+0.0026+np.random.normal(0,0.002); pi.publish(im)
    k+=1
    if k%10==0:
        sc=LaserScan(); sc.header.stamp=rospy.Time.now(); sc.header.frame_id='body'; sc.angle_min=-3.14; sc.angle_increment=0.01; sc.ranges=[float('inf')]*628; psc.publish(sc)
        L=tob(C+np.array([0,0.52])); R=tob(C-np.array([0,0.52]))
        vis=all(abs(math.atan2(b,a))<math.radians(120) and math.hypot(a,b)>0.3 for a,b in (L,R)) and abs(math.atan2(*tob(C)[::-1]))<math.radians(60)
        if vis:
            for pub,p in ((ps,start),(pg,goal)):
                a,b=tob(p); m=PointStamped(); m.header.stamp=rospy.Time.now(); m.header.frame_id='body'
                m.point.x=a+np.random.normal(0,0.005); m.point.y=b+np.random.normal(0,0.005); pub.publish(m)
    if (rospy.Time.now()-log).to_sec()>1.0:
        log=rospy.Time.now(); print('SIM pose x=%.3f y=%.3f yaw=%.1f v=%.2f w=%.2f'%(x,y,math.degrees(th),v,w),flush=True)
    r.sleep()
