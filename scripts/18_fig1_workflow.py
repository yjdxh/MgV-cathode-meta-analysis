"""Figure 1 (workflow schematic) -> results/figures/Fig1_workflow.png"""
import os, matplotlib
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams['font.family']=[os.environ.get('FIGFONT','DejaVu Sans'),'DejaVu Sans']
fig,ax=plt.subplots(figsize=(10,3.6)); ax.axis('off'); ax.set_xlim(0,10); ax.set_ylim(0,3.6)
def box(x,y,w,h,t,c):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.12',fc=c,ec='#333',lw=.8)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=8.2)
def arr(x1,y1,x2,y2): ax.annotate('',(x2,y2),(x1,y1),arrowprops=dict(arrowstyle='->',lw=1.1,color='#333'))
box(0.1,1.2,1.8,1.2,'OpenAlex search\n2015–2026\n160 records\n→ 122 screened\n→ 113 full texts','#e8eef7')
box(2.3,1.2,1.9,1.2,'Data extraction\n(text & tables only)\n86 studies, 679 records\nprovenance per value','#e8eef7')
arr(1.95,1.8,2.25,1.8); arr(4.25,1.8,4.55,1.8)
box(4.6,2.45,2.5,0.95,'(i) Cross-study prediction\n7 learners, random vs\nstudy-grouped CV; ICC','#fde0dd')
box(4.6,1.33,2.5,0.95,'(ii) Within-study pairs\nmodified vs own control\nlnRR, mixed models','#fde0dd')
box(4.6,0.2,2.5,0.95,'(iii) Rate exponent $b$\n$C \\propto I^{b}$ per sample\nRF + permutation test','#fde0dd')
for y in (2.9,1.8,0.68): arr(4.25,1.8,4.55,y) if y!=1.8 else None
for y in (2.9,1.8,0.68): arr(7.15,y,7.55,y)
box(7.6,2.45,2.3,0.95,'Between-study variance\ndominates absolute capacity','#f0f0f0')
box(7.6,1.33,2.3,0.95,'Strategy ranking;\ngain depends on\ncontrol strength','#f0f0f0')
box(7.6,0.2,2.3,0.95,'Near-universal $b$ ≈ −0.32;\nnot explained by structure','#f0f0f0')
plt.rcParams['font.family']=[os.environ.get('FIGFONT','DejaVu Sans'),'DejaVu Sans']
import pathlib
out=os.environ.get('FIGOUT',str(pathlib.Path(__file__).resolve().parents[1]/'results'/'figures'))
os.makedirs(out,exist_ok=True)
fig.savefig(out+'/Fig1_workflow.png',dpi=int(os.environ.get('FIGDPI',300)),bbox_inches='tight')
