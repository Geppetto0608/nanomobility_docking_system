"""Offline test of scripts/pillar_detector.py on recorded scans.
usage: python3 prototype/offline_test.py [scans.npz] [method: gap|corner]"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import pillar_detector as pd

PARAMS = dict(r_min=.3, r_max=4, half_fov=np.radians(120), self_x=.45, self_y=.42, cluster_tol=.2, cluster_min=8, ransac_th=.025, ransac_min=4, ransac_iter=150,
              seg_gap=.15, join_dist=.3, touch_dist=.1, ang_min=50, ang_max=120, w_min=.7, w_max=1.6, depth_max=.8,
              lat_tol=.12, range_diff_max=.5, method='gap', wall_min_len=.15, face_tol=.08, side_len=.5, side_min_pts=5,
              gap_margin=.05, gap_max_pts=3, front_check=.6, support_ratio=.6, min_deep_pts=10, expected_width=0.0, width_tol=.12)


def make_detector(method='gap'):
    D = pd.PillarDetector.__new__(pd.PillarDetector)
    for k, v in PARAMS.items():
        setattr(D, k, v)
    D.method = method
    D.rng = np.random.default_rng(1)
    return D


class Scan(object):
    def __init__(self, r, a):
        self.ranges, self.angle_min, self.angle_increment = r, a[0], a[1] - a[0]


if __name__ == '__main__':
    npz = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'elevator_scan30.npz')
    D = make_detector(sys.argv[2] if len(sys.argv) > 2 else 'gap')
    d = np.load(npz); a = d['a']
    res, kinds = [], {}
    for k, r in enumerate(d['r']):
        det = D.detect(D.roi(Scan(r, a)))
        kinds[det['kind']] = kinds.get(det['kind'], 0) + 1
        if det['pair'] is None:
            print(k, 'NONE'); continue
        res.append(np.r_[det['pair'][0], det['pair'][1]])
    print('method=%s' % D.method, kinds)
    if res:
        r = np.array(res)
        for nm, sl in (('L', slice(0, 2)), ('R', slice(2, 4))):
            print(nm, 'mean', r[:, sl].mean(0).round(3), 'std mm', (r[:, sl].std(0) * 1000).round(1))
        c = (r[:, :2] + r[:, 2:]) / 2
        w = np.linalg.norm(r[:, :2] - r[:, 2:], axis=1)
        print('center', c.mean(0).round(3), 'std mm', (c.std(0) * 1000).round(1), ' width %.3f std mm %.1f' % (w.mean(), w.std() * 1000))
