import os, sys, numpy as np
sys.path.insert(0, r'C:/Users/mobil/Desktop/GitLab')
from backtest import load_symbol, OVERSOLD, OVERBOUGHT

SYM='BTCUSDT'; DD=r'C:/Users/mobil/Downloads/OHCL Downloder/data/futures'
d = load_symbol(SYM, DD)
r5,r15,r1h,r4h = d['r5'],d['r15'],d['r1h'],d['r4h']
N=len(r5)
al,ash = 20.0,80.0

ready_long=False; ready_short=False
n_arm_l=0; n_arm_s=0; n_trig_l=0; n_trig_s=0
events=[]
for i in range(N):
    if np.isnan(r5[i]): continue
    rs=np.array([r5[i],r15[i],r1h[i],r4h[i]])
    if np.any(np.isnan(rs)): continue
    avg=rs.mean()
    if avg<=al:
        if not ready_long:
            ready_long=True; ready_short=False; n_arm_l+=1
    if avg>=ash:
        if not ready_short:
            ready_short=True; ready_long=False; n_arm_s+=1
    if ready_long:
        if np.all(rs>=OVERSOLD):
            n_trig_l+=1
            events.append(('L',i,avg,rs.copy()))
            if ready_long: ready_long=False  # mirror: trigger consumes
    if ready_short:
        if np.all(rs<=OVERBOUGHT):
            n_trig_s+=1
            events.append(('S',i,avg,rs.copy()))
            ready_short=False

print('armed_long',n_arm_l,'armed_short',n_arm_s)
print('trigger_long',n_trig_l,'trigger_short',n_trig_s)
print('first 8 trigger events (dir,i,avg,rs):')
for e in events[:8]:
    print('  ',e[0],e[1],round(e[2],2),np.round(e[3],2).tolist())
# gap between consecutive trigger_long closes
li=[e[1] for e in events if e[0]=='L']
if len(li)>1:
    g=np.diff(li)
    print('trigger_long median gap (bars):',np.median(g),'min',g.min(),'max',g.max())
