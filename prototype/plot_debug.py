"""Plot detector internals for one recorded frame.
usage: python3 prototype/plot_debug.py scans.npz out.png [frame] [method]"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offline_test as T
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
npz, out = sys.argv[1], sys.argv[2]
fr = int(sys.argv[3]) if len(sys.argv) > 3 else -1
D = T.make_detector(sys.argv[4] if len(sys.argv) > 4 else 'gap')
d = np.load(npz); P = D.roi(T.Scan(d['r'][fr], d['a'])); det = D.detect(P)
plt.figure(figsize=(9, 9)); plt.scatter(P[:, 0], P[:, 1], s=4, c='gray')
for s in det['segs']: plt.plot(*np.c_[s['p0'], s['p1']], 'b-', lw=1.5)
g = det['gap']
if g is not None:
    plt.scatter(g['face_pts'][:, 0], g['face_pts'][:, 1], s=14, c='gold', label='front face')
    E0, E1 = g['E']; plt.plot(*np.c_[E0, E1], 'r--', lw=2, label='gap')
    for E in g['E']: plt.plot(*E, 'r*', ms=20)
    ctr = (E0 + E1) / 2; n = g['n']
    plt.plot(*np.c_[ctr - n * 2.0, ctr + n * 0.6], 'm-', label='perpendicular'); plt.plot(*ctr, 'gs', ms=10)
    plt.plot(*(ctr - n * 1.2), 'mD', ms=10)
plt.plot(0, 0, 'r^', ms=12); plt.gca().set_aspect('equal'); plt.grid(alpha=.4); plt.legend(loc='upper left')
plt.title('%s frame %d: %s' % (os.path.basename(npz), fr, det['kind'])); plt.savefig(out, dpi=80)
