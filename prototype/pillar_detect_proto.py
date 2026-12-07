import numpy as np, sys
rng=np.random.default_rng(0)
d=np.load(sys.argv[1]); a=d['a']; R=d['r']
def pts(r):
    ok=np.isfinite(r); P=np.c_[r[ok]*np.cos(a[ok]), r[ok]*np.sin(a[ok])]
    # 1) ROI filter: front, drop robot body
    m=(P[:,0]>0.5)&(P[:,0]<4.0)&(np.abs(P[:,1])<2.5); return P[m]
def cluster(P,tol=0.2,mn=8):   # 2) ordered-scan euclidean clustering
    out=[];cur=[P[0]]
    for p in P[1:]:
        if np.linalg.norm(p-cur[-1])<tol: cur.append(p)
        else: out.append(np.array(cur)); cur=[p]
    out.append(np.array(cur)); return [c for c in out if len(c)>=mn]
def fit(P):  # PCA line: point, unit dir
    c=P.mean(0); u=np.linalg.svd(P-c)[2][0]; return c,u
def ransac_segments(C,th=0.025,mn=4,gap=0.15,it=150):  # 3) sequential RANSAC lines
    segs=[]; idx=np.arange(len(C))
    while len(idx)>=mn:
        Q=C[idx]; best=None
        for _ in range(it):
            i,j=rng.choice(len(Q),2,replace=False); u=Q[j]-Q[i]; n=np.linalg.norm(u)
            if n<1e-3: continue
            u/=n; dist=np.abs((Q-Q[i])@np.array([-u[1],u[0]])); inl=dist<th
            if best is None or inl.sum()>best.sum(): best=inl
        if best is None or best.sum()<mn: break
        ii=idx[best]; ii=np.sort(ii)
        # split by gaps along scan order into contiguous runs
        runs=np.split(ii,np.where(np.linalg.norm(np.diff(C[ii],axis=0),axis=1)>gap)[0]+1)
        run=max(runs,key=len)
        if len(run)<mn: break
        c,u=fit(C[run]); t=(C[run]-c)@u
        segs.append(dict(i0=run.min(),c=c,u=u,p0=c+u*t.min(),p1=c+u*t.max(),n=len(run)))
        idx=np.setdiff1d(idx,run)
    return sorted(segs,key=lambda s:s['i0'])
def corners(segs,join=0.15,amin=50,amax=120):  # 4) corner = adjacent lines @ 50~120deg
    out=[]
    import itertools
    for s1,s2 in itertools.combinations(segs,2):
        D=[(np.linalg.norm(p-q),p,q) for p in (s1['p0'],s1['p1']) for q in (s2['p0'],s2['p1'])]
        dmin,e1,e2=min(D,key=lambda z:z[0])
        if dmin>join: continue
        A=np.c_[s1['u'],-s2['u']]
        if abs(np.linalg.det(A))<1e-3: continue
        t=np.linalg.solve(A,s2['c']-s1['c']); X=s1['c']+t[0]*s1['u']
        f1=(s1['p0'] if np.linalg.norm(s1['p0']-X)>np.linalg.norm(s1['p1']-X) else s1['p1'])-X
        f2=(s2['p0'] if np.linalg.norm(s2['p0']-X)>np.linalg.norm(s2['p1']-X) else s2['p1'])-X
        ang=np.degrees(np.arccos(np.clip(f1@f2/np.linalg.norm(f1)/np.linalg.norm(f2),-1,1)))
        if amin<=ang<=amax:
            convex = np.linalg.norm(X) < np.linalg.norm(X+(f1/np.linalg.norm(f1)+f2/np.linalg.norm(f2))*0.1)  # bisector points away from robot
            out.append(dict(X=X,ang=ang,convex=convex,f1=f1,f2=f2))
    return out
def pick_pair(cs,wmin=0.7,wmax=1.6):   # 5) pillar pair: convex corners, door-width apart, ~facing robot
    best=None
    for i in range(len(cs)):
        for j in range(i+1,len(cs)):
            A,B=cs[i],cs[j]
            if not(A['convex'] and B['convex']): continue
            w=np.linalg.norm(A['X']-B['X'])
            if not(wmin<=w<=wmax): continue
            score=abs(np.linalg.norm(A['X'])-np.linalg.norm(B['X']))  # symmetry-ish
            if best is None or score<best[0]: best=(score,A,B,w)
    return best
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
res=[]
for k,r in enumerate(R):
    P=pts(r); cl=cluster(P); segs=[s for C in cl for s in ransac_segments(C)]
    cs=[c for C in cl for c in corners(ransac_segments(C))]
    pr=pick_pair(cs)
    if pr is None: print(k,"no pair", [(np.round(c['X'],2),round(c['ang']),c['convex']) for c in cs]); continue
    _,A,B,w=pr; L,Rr=(A,B) if A['X'][1]>B['X'][1] else (B,A)
    ctr=(L['X']+Rr['X'])/2; h=(L['X']-Rr['X'])/w; n=np.array([h[1],-h[0]]); n*=np.sign(n@ctr)  # normal pointing toward elevator
    yaw=np.degrees(np.arctan2(n[1],n[0]))
    res.append(np.r_[ctr,w,yaw])
    print(f"{k}: L={np.round(L['X'],3)}({L['ang']:.0f}deg) R={np.round(Rr['X'],3)}({Rr['ang']:.0f}deg) width={w:.3f} center={np.round(ctr,3)} heading={yaw:.1f}deg")
    if k==int(sys.argv[3]) if len(sys.argv)>3 else k==len(R)-1:
        plt.figure(figsize=(9,9)); plt.scatter(P[:,0],P[:,1],s=3,c='gray')
        for s in segs: plt.plot(*np.c_[s['p0'],s['p1']],'b-',lw=2)
        for c in cs: plt.plot(*c['X'],'o',c='orange' if c['convex'] else 'purple',ms=8)
        for c in (L,Rr): plt.plot(*c['X'],'r*',ms=18)
        plt.plot(*np.c_[L['X'],Rr['X']],'g-',lw=2); plt.plot(*ctr,'gs',ms=10)
        p_start=ctr-n*1.2; p_goal=ctr+n*0.0
        plt.plot(*np.c_[ctr-n*2.2,ctr+n*0.6],'m--'); plt.plot(*p_start,'mD',ms=10); plt.plot(*p_goal,'kD',ms=8)
        plt.plot(0,0,'r^',ms=12); plt.gca().set_aspect('equal'); plt.grid(alpha=.4); plt.xlim(-0.3,3.5); plt.ylim(-2,2)
        plt.title('blue=RANSAC lines, orange=convex corner, purple=concave, red*=pillars, magenta=perp line'); plt.savefig(sys.argv[2],dpi=90)
if res: r=np.array(res); print("std center(mm):",np.round(r[:,:2].std(0)*1000,1)," std width(mm):",round(r[:,2].std()*1000,1)," std yaw(deg):",round(r[:,3].std(),2))
