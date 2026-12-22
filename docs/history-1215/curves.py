from pathlib import Path
import sys,json,os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
root=Path(sys.argv[1])
if os.name=='nt':
    font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
    plt.rcParams['font.family']='Microsoft YaHei'
plt.rcParams['axes.unicode_minus']=False
colors={'text':'#304667','real':'#00897b','random':'#d45b2c','constant':'#9864c3'}
labels={'text':'纯文字 LoRA','real':'历史拼音 + LoRA','random':'固定随机编码 + LoRA','constant':'常量编码 + LoRA'}
fig,ax=plt.subplots(1,2,figsize=(12,5.1),dpi=155)
fig.subplots_adjust(left=.067,right=.97,top=.71,bottom=.21,wspace=.21)
fig.text(.035,.90,'历史拼音能帮助预测下一个 token 吗？',fontsize=18,weight='bold',color='#132f48')
for mode,c in colors.items():
    path=root/f'zh-{mode}-42/curve.jsonl'
    if not path.exists(): continue
    data=[json.loads(l) for l in path.read_text().splitlines()]
    for a,key in zip(ax,['train_window','dev']):
        points=[(r['tokens']/10000,r[key]) for r in data if key in r and r['step']>1]
        if points:
            x,y=zip(*points)
            a.plot(x,y,label=labels[mode],color=c,lw=2,marker='o',ms=4 if key=='dev' else 2.5,alpha=.92)
for a,title in zip(ax,['训练 NLL · 分段均值','验证 NLL · 全部 3,000 句']):
    a.set_title(title,loc='left',fontsize=12,pad=10)
    a.grid(axis='y',color='#d8e2e9',alpha=.8)
    a.spines[:].set_visible(False)
    a.tick_params(length=0,labelsize=9,pad=6)
    a.set_xlabel('已训练 token 数（万）',labelpad=7)
    a.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:.3f}'))
    if a==ax[0]:
        a.set_xticks([0,28.4384,56.8768,85.3152],['0','28.4','56.9','85.3'])
    else:
        a.set_xticks([28.4384,56.8768,85.3152],['28.4','56.9','85.3'])
fig.legend(*ax[0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.027,.881),ncol=4,frameon=False,fontsize=10)
fig.text(.035,.038,'Qwen3-1.7B-Base    /    14,000 句训练    /    种子 42    /    越低越好。验证集每轮评估一次，未完成的轮次不画点。',color='#536b80',fontsize=9)
fig.savefig(root.parent/'history.png',facecolor='white')
