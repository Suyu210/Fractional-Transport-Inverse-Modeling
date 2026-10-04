"""Recompute descriptive metrics and draw the strict comparison from archived predictions.

This does not refit parameters or rerun the PDE. Run from an editable checkout.
"""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def main():
    source = ROOT / 'reports/archive/barnett_knudsen_fixed_strict_20260815'
    observations = np.genfromtxt(source / 'predictions_at_observations.csv', delimiter=',', names=True)
    curves = np.genfromtxt(source / 'production_curves.csv', delimiter=',', names=True)
    figures = ROOT / 'reports/figures'
    tables = ROOT / 'reports/tables'
    figures.mkdir(exist_ok=True)
    tables.mkdir(exist_ok=True)
    models = [('integer_rate','Integer','#263859','-'),
              ('diffusion_nf_fractional_rate','Diffusion + NF fractional','#007f82','--'),
              ('full_fractional_rate','Full fractional','#b35920',':')]
    rows=[]
    for key,label,_,_ in models:
        for split,mask in [('training', observations['is_training']==1),
                           ('post_800',observations['is_training']==0)]:
            error=observations[key][mask]-observations['observed_rate'][mask]
            rows.append({'model':label,'split':split,'n':int(mask.sum()),
                         'rmse':float(np.sqrt(np.mean(error**2))),
                         'mae':float(np.mean(np.abs(error))),
                         'sse':float(np.sum(error**2))})
    with (tables/'strict_metrics_recomputed.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.1),gridspec_kw={'width_ratios':[1.35,1]})
    ax=axes[0]
    ax.axvspan(800,1600,color='#e7edf5',alpha=.7)
    for key,label,color,style in models:
        ax.plot(curves['time_day'],curves[key],label=label,color=color,ls=style,lw=1.8)
    train=observations['is_training']==1
    ax.scatter(observations['time_day'][train],observations['observed_rate'][train],s=22,c='#333333',label='17 fitting observations',zorder=4)
    ax.scatter(observations['time_day'][~train],observations['observed_rate'][~train],s=27,facecolors='white',edgecolors='#333333',label='8 post-800-day observations',zorder=4)
    ax.axvline(800,color='#637387',lw=.8)
    ax.set(xlabel='Time (days)',ylabel='Production rate ($10^5$ m$^3$/day)',xlim=(0,1600),title='Strict protocol: curves nearly coincide')
    ax.legend(fontsize=8,frameon=False)
    ax=axes[1]
    for key,label,color,style in models[1:]:
        ax.plot(curves['time_day'],curves[key]-curves['integer_rate'],label=label,color=color,ls=style,lw=1.6)
    ax.axhline(0,color='#999999',lw=.7)
    ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
    ax.set(xlabel='Time (days)',ylabel='Rate difference from integer',xlim=(0,1600),title='Small conditional effect of spatial orders')
    ax.set_title('Small conditional effect of spatial orders', pad=24)
    ax.legend(fontsize=8,frameon=False)
    fig.suptitle('Same 10 x 6 grid; corrected closure; common parameters frozen',fontsize=12)
    fig.tight_layout()
    fig.savefig(figures/'strict_comparison.png',dpi=180)
    plt.close(fig)
    print(f'Wrote {len(rows)} metric rows and strict_comparison.png from archived predictions.')

if __name__=='__main__':
    main()
