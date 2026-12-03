"""Offline report figures, download kit, and a deterministic network replay."""
import base64
from html import escape
from io import BytesIO
import json
from pathlib import Path
import zipfile

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.collections import LineCollection
import networkx as nx
import numpy as np

from diffusion.data import cumulative_counts
from .momentum import SCHEMA
from .wave import MODELS, curve_table

COLORS = {'Observed':'#102e40', 'Momentum GNN':'#058b80', 'Activity only':'#8663a9',
          'Recent rate':'#c68c31', 'IC':'#4d86b3', 'LT':'#b66c83'}
HERE = Path(__file__).resolve().parent


def theme():
    plt.rcParams.update({'figure.figsize':(12,4.3), 'figure.dpi':125, 'font.size':10,
        'axes.spines.top':False, 'axes.spines.right':False, 'axes.edgecolor':'#b0c1ca',
        'axes.labelcolor':'#284456', 'text.color':'#183747', 'xtick.color':'#48616f',
        'ytick.color':'#48616f', 'axes.grid':True, 'grid.color':'#e1e9ed',
        'grid.alpha':.8, 'axes.axisbelow':True, 'savefig.facecolor':'white',
        'savefig.bbox':'tight', 'font.family':'DejaVu Sans'})


class Presentation:
    def __init__(self, export_dir=None):
        self.export_dir = Path(export_dir) if export_dir else None
        self.files, self.captions = {}, {}
        if self.export_dir:
            (self.export_dir / 'figures').mkdir(parents=True, exist_ok=True)
        theme()

    def figure(self, fig, slug, caption):
        fig.tight_layout(pad=1.7)
        png, svg = BytesIO(), BytesIO()
        fig.savefig(png, format='png', dpi=200)
        fig.savefig(svg, format='svg', metadata={'Date':None})
        plt.close(fig)
        self.files[f'figures/{slug}.png'] = png.getvalue()
        self.files[f'figures/{slug}.svg'] = svg.getvalue()
        self.captions[slug] = caption
        if self.export_dir:
            for suffix in ('png','svg'):
                (self.export_dir / 'figures' / f'{slug}.{suffix}').write_bytes(self.files[f'figures/{slug}.{suffix}'])
        p64, s64 = base64.b64encode(png.getvalue()).decode(), base64.b64encode(svg.getvalue()).decode()
        return (f'<figure class="wave-figure" id="{slug}"><img src="data:image/png;base64,{p64}" alt="{escape(caption)}"/>'
                f'<figcaption>{escape(caption)}<span class="wave-downloads">'
                f'<a download="{slug}.png" href="data:image/png;base64,{p64}">PNG</a>'
                f'<a download="{slug}.svg" href="data:image/svg+xml;base64,{s64}">SVG</a></span></figcaption></figure>')

    def kit(self, result, manifest):
        files = dict(self.files)
        for key in ('metrics','selected','local_scores','reconstruction'):
            files[f'{key}.csv'] = result[key].to_csv(index=False).encode()
        files['curves.csv'] = curve_table(result).to_csv(index=False).encode()
        files['feature_schema.json'] = json.dumps(SCHEMA,indent=2).encode()
        files['manifest.json'] = json.dumps(manifest,indent=2).encode()
        files['CAPTIONS.txt'] = '\n\n'.join(f'{key}\n{value}' for key,value in self.captions.items()).encode()
        files['READ_ME.txt'] = (
            'Higgs diffusion presentation kit\n\n'
            'All times are UTC hours since July 1, 2012. Adoption = first observed RT.\n'
            'Forecasts: fit only before each origin; all models start from the same observed history.\n'
            'Each origin is a separate fit; no real future states enter autonomous simulations.\n'
            'Bands: 10th-90th percentiles of 50 simulation draws, not model confidence intervals.\n'
            'Reconstruction: all-week fitted and observed-state refreshed; not a held-out forecast.\n'
            'Network drawings show 160 topology-selected users; models use all 5,000.\n'
            'This is exploratory research on one already inspected event.\n'
            'Use the HTML player to download a chosen animation frame as PNG or SVG.\n'
            'metrics.csv contains all origins, models, and 6/12/24-hour horizons.\n'
            'No graph advantage is established merely by closely following aggregate activity.\n').encode()
        output=BytesIO()
        with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as archive:
            for name,content in files.items(): archive.writestr(name,content)
        if self.export_dir:
            (self.export_dir/'presentation-kit.zip').write_bytes(output.getvalue())
            (self.export_dir/'captions.txt').write_bytes(files['CAPTIONS.txt'])
        encoded=base64.b64encode(output.getvalue()).decode()
        return ('<div class="wave-kit"><div><strong>Ready for your slides</strong>'
                '<span>High-resolution PNGs, editable SVGs, captions, result tables, and feature schema.</span></div>'
                f'<a download="higgs-presentation-kit.zip" href="data:application/zip;base64,{encoded}">Download presentation kit</a></div>')


def overview(presentation, first_hours, origins):
    hours=np.arange(169)
    counts=cumulative_counts(first_hours,hours)
    new=np.r_[0,np.diff(counts)]
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.4))
    axes[0].fill_between(hours,new,color=COLORS['Momentum GNN'],alpha=.14)
    axes[0].plot(hours,new,color=COLORS['Momentum GNN'],lw=2)
    axes[0].set(title='The wave: new people joining each hour',ylabel='First-time retweeters / hour')
    axes[1].plot(hours,counts,color=COLORS['Observed'],lw=2.5)
    axes[1].set(title='The total: adoption accumulates',ylabel='Cumulative first-time retweeters')
    for ax in axes:
        for origin in origins:
            ax.axvline(origin,color='#809ba9',lw=.8,ls='--')
            ax.text(origin,ax.get_ylim()[1]*.94,str(origin),ha='center',va='top',fontsize=8,color='#627e8f')
        ax.set(xlim=(0,168),xticks=np.arange(0,169,24),xlabel='Hour boundary since July 1, 2012 · UTC')
    return presentation.figure(fig,'01_observed_wave',
        'Observed first-RT adoption in the 5,000-user sample. Left: new adopters in the hour ending at each boundary. Right: cumulative adoption. Dashed lines mark the four forecast origins; they are not training/test splits shared by every forecast.')


def forecasts(presentation,result,cumulative=False):
    fig,axes=plt.subplots(2,2,figsize=(12.5,7.6))
    for ax,(origin,forecast) in zip(axes.flat,result['forecasts'].items()):
        horizon=12
        t=np.arange(horizon+1) if cumulative else np.arange(1,horizon+1)
        observed=forecast['observed'][:horizon+1]
        values=observed-observed[0] if cumulative else np.diff(observed)
        ax.plot(t,values,color=COLORS['Observed'],lw=2.7,label='Observed',zorder=6,marker='o',ms=3)
        for name in ('Recent rate','Activity only','Momentum GNN'):
            draws=forecast['predictions'][name][:,:horizon+1]
            values=draws-draws[:,0,None] if cumulative else np.diff(draws,axis=1)
            ax.plot(t,values.mean(0),color=COLORS[name],label=name,lw=2,
                    ls='--' if name=='Activity only' else '-')
            if name=='Momentum GNN':
                ax.fill_between(t,np.quantile(values,.1,axis=0),np.quantile(values,.9,axis=0),color=COLORS[name],alpha=.12)
        ax.set(title=f'Origin {origin}h · {int(observed[0]):,} observed adopters',
               xlabel='Hours after the forecast begins',
               ylabel='New adopters since origin' if cumulative else 'New adopters / hour',
               xlim=(0,12),xticks=(0,3,6,9,12))
        ax.set_ylim(bottom=0)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=4,bbox_to_anchor=(.5,1.025),frameon=False)
    return presentation.figure(fig,'03_forecast_totals' if cumulative else '02_forecast_hourly',
        ('Twelve-hour autonomous forecasts from four matched origins. '
         + ('Cumulative new adopters start at zero at each origin, so the initial observed population cannot conceal forecast error. '
            if cumulative else 'Hourly new adopters expose errors in the shape and timing of the wave. ')
         + 'Each panel has its own vertical scale. Lines are 50-draw means; the GNN band is the 10th–90th simulation percentile. Activity-only and GNN overlap at hour 84 because both select the zero-residual checkpoint.'))


def comparison(presentation,result):
    metrics=result['metrics']
    table=metrics.query('horizon == 12').pivot(index='model',columns='origin',values='cumulative_rmse').reindex(MODELS)
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.8),gridspec_kw={'width_ratios':[1.25,1]})
    values=table.to_numpy()
    im=axes[0].imshow(values,cmap='Blues',norm=LogNorm(vmin=max(.5,values.min()),vmax=max(1,values.max())),aspect='auto')
    for row in range(len(table)):
        for col in range(len(table.columns)):
            axes[0].text(col,row,f'{values[row,col]:.1f}',ha='center',va='center',fontsize=11,
                color='white' if im.norm(values[row,col])>.63 else '#102e40')
    axes[0].set(xticks=range(len(table.columns)),xticklabels=table.columns,yticks=range(len(table)),yticklabels=table.index,
                xlabel='Forecast origin (hour)',title='12-hour cumulative RMSE · users')
    axes[0].grid(False)
    fig.colorbar(im,ax=axes[0],fraction=.04,pad=.04,label='RMSE (log color scale; lower is better)')
    for name in MODELS:
        means=metrics.query('model == @name').groupby('horizon').cumulative_rmse.mean()
        axes[1].plot(means.index,means.values,'o-',label=name,color=COLORS[name],lw=2)
    axes[1].set(title='Longer forecasts accumulate more error',xlabel='Forecast horizon (hours)',
                ylabel='Mean cumulative RMSE across four origins (users)',xticks=(6,12,24),ylim=(0,None))
    axes[1].legend(fontsize=8)
    return presentation.figure(fig,'04_all_models_and_horizons',
        'All five models start from the same observed state at each origin. IC/LT are retuned on the preceding 24-hour curve and restarted; they are not the old hour-24 benchmark. Right: equal-weight mean error over the four origins, not independent-event evidence. Lower RMSE is better.')


def reconstruction(presentation,result):
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.3))
    for ax in axes:
        for name,series in result['reconstruction'].groupby('model'):
            ax.plot(series.hour,series.expected_new,label=name,color=COLORS[name],lw=2,ls='--' if name=='Activity only' else '-')
        ax.plot(series.hour,series.observed_new,color=COLORS['Observed'],lw=2,label='Observed',zorder=5)
        ax.set(xlabel='Hour boundary · UTC',ylabel='First-time retweeters / hour',ylim=(0,None))
        ax.legend(fontsize=9)
    axes[0].set(title='Retrospective reconstruction · all-week fit',xlim=(24,168))
    axes[1].set(title='A closer look at the burst · NOT a forecast',xlim=(72,100))
    return presentation.figure(fig,'05_retrospective_reconstruction',
        'Retrospective representation demo: both learned models fit all user-hours from 24 through 167 for 128 epochs and receive observed states at every hour. These are in-sample expected hourly adoptions, not autonomous trajectories or held-out forecasts. No reconstruction weights are used in the forecast panels.')


def replay_layout(graph,node_ids):
    # Select by topology only: 40 hubs plus 120 seeded random other users.
    degree=np.asarray(graph.sum(0)).ravel()+np.asarray(graph.sum(1)).ravel()
    hubs=np.argsort(degree,kind='stable')[-40:]
    others=np.setdiff1d(np.arange(len(node_ids)),hubs)
    selected=np.sort(np.r_[hubs,np.random.default_rng(42).choice(others,min(120,len(others)),replace=False)])
    local=graph[selected][:,selected]
    network=nx.from_scipy_sparse_array(local.maximum(local.T))
    # Lay out connected components separately so one isolated user cannot shrink
    # the entire visible network. A radial spread keeps dense hubs readable.
    components=sorted(nx.connected_components(network),key=len,reverse=True)
    xy=np.zeros((len(selected),2))
    core=sorted(components[0])
    positions=nx.spring_layout(network.subgraph(core),seed=42,iterations=90,k=.35)
    core_xy=np.array([positions[i] for i in core])
    core_xy-=np.median(core_xy,axis=0)
    radius=np.linalg.norm(core_xy,axis=1)
    scaled=.85*np.sqrt(radius/max(radius.max(),1e-8))
    core_xy*= (scaled/np.maximum(radius,1e-8))[:,None]
    xy[core]=core_xy
    peripheral=sorted(set(network)-set(core))
    for i,node in enumerate(peripheral):
        angle=2*np.pi*i/max(len(peripheral),1)
        xy[node]=[.98*np.cos(angle),.98*np.sin(angle)]
    edges=np.array(list(network.edges()),dtype=int).reshape(-1,2)
    if len(edges)>450:
        edges=edges[np.random.default_rng(42).choice(len(edges),450,replace=False)]
    return dict(selected=selected,xy=xy,edges=edges)


def snapshots(presentation,layout,node_ids,first_hours):
    fig,axes=plt.subplots(1,3,figsize=(12.5,4.2))
    xy,edges=layout['xy'],layout['edges']
    for ax,hour in zip(axes,(72,84,96)):
        ax.add_collection(LineCollection(xy[edges],colors='#b0c5cb',linewidths=.5,alpha=.5))
        active=first_hours[layout['selected']]<hour
        ax.scatter(xy[:,0],xy[:,1],s=np.where(active,22,10),c=np.where(active,COLORS['Momentum GNN'],'#d5e1e5'),zorder=3)
        ax.set(xlim=(-1.1,1.1),ylim=(-1.1,1.1),aspect='equal',title=f'Hour {hour} · {int((first_hours<hour).sum()):,} / {len(node_ids):,} active')
        ax.axis('off')
    return presentation.figure(fig,'06_network_storyboard',
        'Observed network storyboard with fixed positions. Teal means the user has already made a first RT; gray means not yet. Only 160 topology-selected users and at most 450 undirected display edges are drawn. Training uses the complete directed 5,000-user induced graph. Edges do not identify causal retweet transmissions.')


def replay_html(result,layout,node_ids,first_hours,export_dir=None):
    selected,xy=layout['selected'],layout['xy']
    times=lambda array: [round(float(v),4) if np.isfinite(v) else None for v in array]
    observed=cumulative_counts(first_hours,np.arange(169))
    payload=dict(n_nodes=len(node_ids),runs=result['config']['runs'],
        nodes=[dict(id=int(node_ids[i]),x=round(float(pos[0]),5),y=round(float(pos[1]),5)) for i,pos in zip(selected,xy)],
        edges=layout['edges'].tolist(),observed_times=times(first_hours[selected]),
        observed=observed.tolist(),new=np.r_[0,np.diff(observed)].tolist(),forecasts={})
    for origin,forecast in result['forecasts'].items():
        models={}
        for name,draws in forecast['predictions'].items():
            changes=np.column_stack((np.zeros(len(draws)),np.diff(draws,axis=1)))
            models[name]=dict(mean=draws.mean(0).round(3).tolist(),
                new_mean=changes.mean(0).round(3).tolist(),new_p10=np.quantile(changes,.1,axis=0).round(3).tolist(),
                new_p90=np.quantile(changes,.9,axis=0).round(3).tolist(),
                times=times(forecast['traces'][name][selected]) if name in forecast['traces'] else None)
        payload['forecasts'][str(origin)]=models
    serialized=json.dumps(payload,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    if export_dir:
        (Path(export_dir)/'replay_data.json').write_text(serialized)
    origins=''.join(f'<option value="{h}" {"selected" if h==96 else ""}>{h}h</option>' for h in result['config']['origins'])
    names=''.join(f'<option {"selected" if n=="Momentum GNN" else ""}>{n}</option>' for n in MODELS)
    return f'''<section class="wave-player" id="wave-replay" aria-label="Interactive event and forecast replay">
<div class="wave-controls">
<label>View<select id="wave-mode"><option value="replay">Observed event replay</option><option value="forecast">Autonomous forecast</option></select></label>
<label data-forecast-control hidden>Origin<select id="wave-origin">{origins}</select></label>
<label data-forecast-control hidden>Model<select id="wave-model">{names}</select></label>
<label data-forecast-control hidden>Horizon<select id="wave-horizon"><option>6</option><option selected>12</option><option>24</option></select></label>
<label class="wave-truth-label" data-forecast-control hidden><input type="checkbox" id="wave-truth" checked>Reveal actual future</label>
<button id="wave-demo" type="button">Try the hour-96 forecast</button></div>
<svg id="wave-stage" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 650" role="img" aria-label="Higgs diffusion replay" style="font-family:system-ui,-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif"></svg>
<div class="wave-transport"><button id="wave-play" type="button">Play</button><button id="wave-reset" type="button">Reset</button>
<input id="wave-hour" type="range" min="0" max="168" value="60" step="1" aria-label="Replay hour">
<output id="wave-readout" for="wave-hour"></output><label>Speed <select id="wave-speed" aria-label="Playback speed"><option value="1">1×</option><option value="2" selected>2×</option><option value="4">4×</option></select></label></div>
<p id="wave-note"></p><div class="wave-tools"><button id="wave-svg" type="button">Download frame SVG</button><button id="wave-png" type="button">Download frame PNG</button></div>
<noscript>The animation requires JavaScript. Static figures and download links below remain available.</noscript></section>
<script type="application/json" id="wave-replay-data">{serialized}</script>
<script id="wave-replay-script">{(HERE/'replay.js').read_text()}</script>'''
