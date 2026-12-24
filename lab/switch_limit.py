"""How much can smarter switching save at most? Compares simple rules with the best choices in hindsight. 5 seconds.

    uv run lab/switch_limit.py
"""
import numpy as np, itertools
P={'s':(.3,.03,2.5),'b':(1.5,.075,7.5)}; SH=.8; T=10; NEW=800; OUT=200
rng=np.random.default_rng(1); N=600
def chats(kind):
    if kind=='mixed': lv=rng.uniform(.5,.95,N)[:,None]; return np.clip(rng.normal(lv,.15,(N,T)),.05,.95)
    lv=rng.choice([.55,.93],(N,1),p=[.4,.6]); return np.clip(rng.normal(lv,.05,(N,T)),.05,.95)   # easy or hard for the whole chat
def call(m,hist,warm):
    i,c,o=P[m]; eff=SH*c+(1-SH)*i; w=np.minimum(warm,hist); return (w*eff+(hist-w+NEW)*i+OUT*o)/1e6
def run(choose,ps,start):
    N=len(ps); ws=np.zeros(N); wb=np.zeros(N); cost=np.zeros(N); right=np.zeros(N); cur=np.zeros(N,bool)
    for t in range(T):
        h=start+t*(NEW+OUT)+0.0; cs,cb=call('s',h,ws),call('b',h,wb)
        big=choose(t,h,ws,wb,ps[:,t],cur,cs,cb); cost+=np.where(big,cb,cs); right+=np.where(big,.95,ps[:,t]); wb=np.where(big,h+NEW,wb); ws=np.where(big,ws,h+NEW); cur=big
    return right.mean()/T,cost.mean()
SEQ=np.array(list(itertools.product([0,1],repeat=T)),bool)
def seqcost(start):
    ws=np.zeros(len(SEQ)); wb=ws.copy(); c=ws.copy()
    for t in range(T):
        h=start+t*(NEW+OUT)+0.0; b=SEQ[:,t]; c+=np.where(b,call('b',h,wb),call('s',h,ws)); wb=np.where(b,h+NEW,wb); ws=np.where(b,ws,h+NEW)
    return c
def at(pts,q):
    pts=sorted(pts); f=[c for r,c in pts if r>=q]
    for (r1,c1),(r2,c2) in itertools.combinations(pts,2):
        if r1<q<=r2: f.append(c1+(c2-c1)*(q-r1)/(r2-r1))
    return min(f)
V=np.geomspace(.0005,3,45)
for kind in('mixed','steady'):
  ps=chats(kind)
  for start in(0,10000,40000):
    sc=seqcost(start); gain=(.95-ps)@SEQ.T.astype(float)+ps.sum(1)[:,None]
    hind=[]
    for v in V:
        k=(v*gain-sc).argmax(1); hind.append((gain[np.arange(N),k].mean()/T,sc[k].mean()))
    warmcost=lambda h:(call('s',h,h),call('b',h,h))
    un=[run(lambda t,h,ws,wb,p,cur,cs,cb:v*(.95-p)>warmcost(h)[1]-warmcost(h)[0],ps,start) for v in V]
    now=[run(lambda t,h,ws,wb,p,cur,cs,cb:v*(.95-p)>cb-cs,ps,start) for v in V]     # full cold price in this turn only
    def spread(v):   # cold part shared over the turns it will still help, difficulty so far as the forecast
        seen=[]
        def f(t,h,ws,wb,p,cur,cs,cb):
            seen.append(p); typical=np.mean(seen,0); a,b=warmcost(h); left=T-t
            up=(cb-b)-(cs-a); g=v*(.95-p)-(b-a); later=np.maximum(v*(.95-typical)-(b-a),0)*(left-1)
            return g+np.where(up>0,later,0)-up>0
        return f
    sp=[run(spread(v),ps,start) for v in V]
    big=run(lambda t,h,ws,wb,p,cur,cs,cb:np.ones(N,bool),ps,start)
    for lost in(.01,.03): print(f'{kind:6} start {start:6} lose {lost:.0%}: big ${big[1]:.4f} | ignore {at(un,big[0]-lost)/big[1]-1:+.1%} | price now {at(now,big[0]-lost)/big[1]-1:+.1%} | price + look ahead {at(sp,big[0]-lost)/big[1]-1:+.1%} | best possible {at(hind,big[0]-lost)/big[1]-1:+.1%}')
