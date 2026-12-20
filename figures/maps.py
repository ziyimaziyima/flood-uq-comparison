"""Maps of JS divergence, MAE, mean depth bias, PFM bias and STD bias for one site.

Usage: python figures/maps.py --site inverurie|glasgow
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm,SymLogNorm,ListedColormap,LinearSegmentedColormap
from matplotlib.ticker import FormatStrFormatter,MaxNLocator
from scipy.ndimage import gaussian_filter1d

from data import OUT,load

SITES={'inverurie':dict(city='Inverurie',river='Don',dims=(2,3),pad=.60,inset=[.22,.62,.43,.25]),
       'glasgow':dict(city='Glasgow',river='Clyde',dims=(3,5),pad=0,inset=[.20,.20,.55,.27])}
METHODS=('AK','MFMC','MLMC')
CITY,RIVER,DIMS,PAD,INSET='Inverurie','Don',(2,3),.60,[.22,.62,.43,.25]
def badge(ax,letter):
    ax.text(.015,.985,f'({letter})',transform=ax.transAxes,ha='left',va='top',fontsize=10,zorder=100,bbox=dict(fc='white',ec='black',lw=.5,pad=1.5))

def save(fig,out,name,dpi):
    for ext in ('png','pdf'):fig.savefig(out/f'{name}.{ext}',dpi=dpi,bbox_inches='tight',facecolor='white')
    plt.close(fig);print(f'saved {out/name}.png',flush=True)

def spatial(ax,a,key,cmap,norm=None,vmin=None,vmax=None,crop=None):
    crop=crop or (slice(None),slice(None));wet=a['wet'][crop]
    ax.imshow(np.ma.masked_where(~wet,np.ones(wet.shape,np.uint8)),cmap=ListedColormap(['#c9c9c9']),vmin=0,vmax=1)
    val=a[key][crop]
    if key=='mae':val=np.maximum(val,1e-5)
    im=ax.imshow(np.ma.masked_where(~wet|~np.isfinite(val),val),cmap=cmap,norm=norm,vmin=vmin,vmax=vmax,interpolation='nearest')
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_color('black');spine.set_linewidth(.8)
    return im

def crop_case(a,margin=20):
    mask=(a['pfm_true']>0)|(a['pfm_pred']>0)
    if not mask.any():return (slice(None),slice(None))
    y,x=np.where(mask);return (slice(max(0,y.min()-margin),min(mask.shape[0],y.max()+margin+1)),slice(max(0,x.min()-margin),min(mask.shape[1],x.max()+margin+1)))

def simple_maps(cases,out,dpi,mean=True,only=None):
    bluegrayred=LinearSegmentedColormap.from_list('blue_gray_red',['#2166ac','#67a9cf','#808080','#ef8a62','#b2182b'],N=257)
    jobs=[('mae','MAE','MAE (m; log scale)'),('js','JS','JS divergence (natural log)')]
    if mean:jobs.append(('mean_bias','Mean_depth_bias','Mean depth bias (method − FMC; m)'))
    for key,name,label in jobs:
        if only is not None and key!=only:continue
        prepared={k:a for k,a in cases.items() if key!='mae' or k[1]!='MLMC'}
        columns=len(prepared)//2
        fig,axes=plt.subplots(2,columns,figsize=(10.4 if columns==2 else 13.2,6.0 if key=='mean_bias' and CITY=='Glasgow' else (7.7 if key=='js' and CITY=='Glasgow' else 8.9)),facecolor='white')
        fig.subplots_adjust(left=.075,right=.92,top=.96,bottom=.12,wspace=.07,hspace=.13)
        cmap='viridis';norm=None;vmin=vmax=None
        if key=='mae':norm=LogNorm(1e-5,1,clip=True)
        elif key=='js':vmin=0;vmax=.35
        else:norm=SymLogNorm(linthresh=.01,linscale=1,vmin=-.1,vmax=.1);cmap=bluegrayred
        for j,((d,m),a) in enumerate(prepared.items()):
            ax=axes.flat[j];im=spatial(ax,a,key,cmap,norm,vmin,vmax);badge(ax,chr(97+j))
            ax.set_title((m if j<columns else "") if key=="js" else f'{RIVER}-{d}D {m}: {name.replace("_"," ")}',fontsize=11)
            if j%columns==0:ax.set_ylabel(f'{RIVER}-{d}D',fontsize=13,labelpad=9)
        if key=='mae':
            cb=fig.colorbar(im,cax=fig.add_axes([.18,.05,.70,.025]),orientation='horizontal',extend='both');cb.set_ticks([1e-5,1e-4,1e-3,1e-2,1e-1,1])
        else:cb=fig.colorbar(im,cax=fig.add_axes([.945,.15,.018,.73]),extend='both' if key in ('js','mean_bias') else 'neither')
        cb.set_label(label)
        if key in ('js','mean_bias'):cb.ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f' if key=='js' else '%.3f'))
        dd='_'.join(f'{d}D' for d in DIMS)
        stems={'MAE':f'{CITY}_AK_MFMC_MAE_accuracy_boxed','JS':f'{CITY}_JS_{dd}_AK_MFMC_MLMC','Mean_depth_bias':f'{CITY}_mean_depth_bias'}
        save(fig,out,stems[name],dpi)

def pfm_distribution(cases,out,dpi,max_points):
    cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('white')
    norm=SymLogNorm(linthresh=.1,vmin=-10,vmax=10)
    fig=plt.figure(figsize=(16,15));grid=fig.add_gridspec(4,len(METHODS),height_ratios=[2.4,1.8]*2,left=.07,right=.86,bottom=.06,top=.95,wspace=.28,hspace=.32)
    for di,d in enumerate(DIMS):
        for mi,m in enumerate(METHODS):
            a=cases[d,m];valid=a['wet'];bias=a['pfm_bias'];v=bias[valid]
            edges=np.arange(-40,40.25,.25);h,_=np.histogram(np.clip(v,-40,40),edges)
            den=gaussian_filter1d(h.astype(float),4,mode='constant');den/=max(den.sum()*.25,1e-15);x=(edges[:-1]+edges[1:])/2
            ax=fig.add_subplot(grid[di*2,mi]);crop=crop_case(a,10);shown=np.where(valid,bias,np.nan)[crop]
            if PAD:shown=np.pad(shown,((0,0),(int(shown.shape[1]*PAD),0)),constant_values=np.nan)
            im=ax.imshow(shown,cmap=cmap,norm=norm,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
            ax.set_title(f'{RIVER}-{d}D {m}: PFM bias');badge(ax,chr(97+di*2*len(METHODS)+mi))
            inset=ax.inset_axes(INSET,zorder=5)
            for i in range(len(x)-1):inset.fill_between(x[i:i+2],den[i:i+2],color=cmap(norm((x[i]+x[i+1])/2)),lw=0)
            inset.plot(x,den,c='#555555',lw=.45);inset.set(xlim=(-40,40),ylim=(0,max(den.max()*1.12,.001)),xticks=[-40,-20,0,20,40])
            inset.set_xticklabels(['≤−40','−20','0','20','≥40']);inset.set_xlabel('PFM bias (percentage points)',fontsize=8);inset.set_ylabel('Probability\ndensity',fontsize=8)
            inset.yaxis.set_major_locator(MaxNLocator(2));inset.yaxis.set_major_formatter(FormatStrFormatter('%.1f'));inset.tick_params(labelsize=7)
            for sp in ('top','right'):inset.spines[sp].set_visible(False)
            ax=fig.add_subplot(grid[di*2+1,mi]);x=a['pfm_true'][valid]*100;y=a['pfm_pred'][valid]*100
            if len(x)>max_points:
                ix=np.random.default_rng(20260925).choice(len(x),max_points,replace=False);x=x[ix];y=y[ix]
            ax.scatter(x,y,s=.2,c='#ed198c',alpha=.35,rasterized=True)
            ax.plot([0,100],[0,100],'k--',lw=.8,label='1:1');ax.plot([0,80],[20,100],c='#008577',ls='--',lw=.7,label='+20 pp');ax.plot([20,100],[0,80],c='red',ls='--',lw=.7,label='−20 pp')
            ax.set(xlim=(0,100),ylim=(0,100),xlabel='FMC PFM (%)',ylabel=f'{m} PFM (%)');ax.set_aspect('equal');ax.set_xticks([0,25,50,75,100]);ax.set_yticks([0,25,50,75,100]);ax.legend(loc='lower right',fontsize=7,frameon=False);ax.grid(alpha=.12)
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.0f'));ax.yaxis.set_major_formatter(FormatStrFormatter('%.0f'));badge(ax,chr(97+di*2*len(METHODS)+len(METHODS)+mi))
    cb=fig.colorbar(im,cax=fig.add_axes([.90,.23,.018,.54]),extend='both');cb.set_label('PFM bias: method − FMC (percentage points)')
    save(fig,out,f'{CITY}_PFM_bias_with_distribution',dpi)

def std_figure(cases,out,dpi,max_points):
    fig,axes=plt.subplots(4,len(METHODS),figsize=(12.5,13));fig.subplots_adjust(left=.08,right=.90,top=.965,bottom=.055,wspace=.18,hspace=.26)
    norm=SymLogNorm(linthresh=.001,linscale=1,vmin=-.1,vmax=.1)
    for di,d in enumerate(DIMS):
        lim=max(.01,max(float(max(cases[d,m]['std_true'][cases[d,m]['wet']].max(),cases[d,m]['std_pred'][cases[d,m]['wet']].max())) for m in METHODS))
        for mi,m in enumerate(METHODS):
            a=cases[d,m];ax=axes[di*2,mi];im=spatial(ax,a,'std_bias','RdBu_r',norm);badge(ax,chr(97+di*2*len(METHODS)+mi));ax.set_title(f'{RIVER}-{d}D {m}: STD difference',fontsize=10)
            valid=a['wet'];x=a['std_true'][valid];y=a['std_pred'][valid]
            if len(x)>max_points:
                ix=np.random.default_rng(20260925).choice(len(x),max_points,replace=False);x=x[ix];y=y[ix]
            ax=axes[di*2+1,mi];ax.scatter(x,y,s=1.4,c='#ef3b9d',alpha=.2,edgecolors='none',rasterized=True);xx=np.array([0,lim])
            ax.plot(xx,xx,'k--',lw=1.1,label='1:1');ax.plot(xx,xx+.1,'g--',lw=.9,label='+0.1 m');ax.plot(xx,xx-.1,'r--',lw=.9,label='−0.1 m')
            ax.set(xlim=(0,lim),ylim=(0,lim),xlabel='STD estimated by FMC (m)',ylabel=f'STD estimated by {m} (m)');ax.set_aspect('equal');ax.grid(alpha=.15);ax.legend(loc='lower right',frameon=False,fontsize=7)
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'));ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'));badge(ax,chr(97+di*2*len(METHODS)+len(METHODS)+mi))
    cb=fig.colorbar(im,cax=fig.add_axes([.935,.18,.016,.64]),extend='both');cb.set_ticks([-.1,-.01,-.001,0,.001,.01,.1]);cb.set_label('STD difference (method − FMC; m, symlog)');cb.ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    save(fig,out,f'{CITY}_STD_difference_and_scatter_AK_MFMC_MLMC',dpi)


def run(site):
    global CITY,RIVER,DIMS,PAD,INSET
    s=SITES[site];CITY,RIVER,DIMS,PAD,INSET=s['city'],s['river'],s['dims'],s['pad'],s['inset']
    out=OUT/CITY
    out.mkdir(parents=True,exist_ok=True)
    cases={}
    for d in DIMS:
        for m in METHODS:
            keys=['pfm_true','pfm_pred','mean_bias','js','pfm_bias','std_true','std_pred','std_bias']
            if m!='MLMC':keys+=['mae']
            a,s,path=load(CITY,f'{d}D',m,keys)
            a['settings']=s
            cases[d,m]=a
        ref=cases[d,'MFMC']
        for m in METHODS:
            a=cases[d,m]
            assert a['settings']['N']==ref['settings']['N']
            assert np.allclose(a['pfm_true'],ref['pfm_true'],equal_nan=True)
            a['wet']=ref['pfm_true']>0
    for key in ('mae','js','mean_bias'):
        simple_maps(cases,out,220,only=key)
    pfm_distribution(cases,out,220,60000)
    std_figure(cases,out,220,60000)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--site',choices=list(SITES),required=True)
    run(p.parse_args().site)

