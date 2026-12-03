"""Build a brief offline presentation from saved results only; no training."""
import base64
import hashlib
import json

import numpy as np
from html import escape
from io import BytesIO
from pathlib import Path
import re
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'presentation-assets'
OUT.mkdir(exist_ok=True)
source = (ROOT / 'experiments/gnn/gnn.html').read_text()
encoded = re.search(r'href="data:application/zip;base64,([^"]+)"', source)[1]
kit = zipfile.ZipFile(BytesIO(base64.b64decode(encoded)))
captions = {}
for block in kit.read('CAPTIONS.txt').decode().split('\n\n'):
    slug, caption = block.split('\n', 1)
    captions[slug] = caption

plt.rcParams.update({'font.size': 12, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.figsize': (12, 5)})
colors = {'Observed': '#172f42', 'IC': '#377dab', 'LT': '#b56378',
          'Momentum GNN': '#008c7e', 'Activity only': '#8663a9', 'Recent rate': '#c68c31'}
wave = pd.read_csv(BytesIO(kit.read('metrics.csv')))
curves = pd.read_csv(BytesIO(kit.read('curves.csv')))
selected = pd.read_csv(BytesIO(kit.read('selected.csv')))
manifest = json.loads(kit.read('manifest.json'))
replay = json.loads(re.search(
    r'<script id="wave-replay-data" type="application/json">(.*?)</script>', source, re.S)[1])
full_observed = np.asarray(replay['observed'])
np.testing.assert_equal(len(full_observed), manifest['config']['end'] + 1)
for origin, series in curves[curves.model == 'Momentum GNN'].groupby('origin'):
    np.testing.assert_array_equal(series.observed, full_observed[series.hour.to_numpy(dtype=int)])

# Fail before publishing a comparison with stale model code or inconsistent scores.
for name in ('diffusion/data.py', 'experiments/gnn/momentum.py', 'experiments/gnn/wave.py',
             'experiments/gnn/training.py', 'experiments/heuristic/models.py',
             'experiments/heuristic/experiment.py'):
    if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != manifest['source_sha256'][name]:
        raise ValueError(f'Saved forecast is stale: {name}; rebuild the GNN report first')
expected = {(o, h, m) for o in manifest['config']['origins']
            for h in manifest['config']['horizons'] for m in colors if m != 'Observed'}
if wave.duplicated(['origin', 'horizon', 'model']).any() or set(
        wave[['origin', 'horizon', 'model']].itertuples(index=False, name=None)) != expected:
    raise ValueError('Missing, duplicated, or unexpected forecast metrics')
for row in wave.itertuples():
    series = curves[(curves.origin == row.origin) & (curves.model == row.model)].sort_values('lead')
    np.testing.assert_array_equal(series.lead, np.arange(max(manifest['config']['horizons']) + 1))
    np.testing.assert_allclose(series.hour, row.origin + series.lead)
    np.testing.assert_allclose(series.iloc[0]['mean'], series.iloc[0].observed)
    error = (series['mean'] - series.observed).to_numpy()[1:row.horizon+1]
    hourly_error = np.diff(series['mean'].to_numpy()[:row.horizon+1]) - np.diff(series.observed.to_numpy()[:row.horizon+1])
    np.testing.assert_allclose(
        [np.sqrt(np.mean(error**2)), np.abs(error).mean(), error[-1],
         np.sqrt(np.mean(hourly_error**2)), np.abs(hourly_error).mean(),
         series.iloc[row.horizon].observed - series.iloc[0].observed,
         series.iloc[row.horizon]['mean'] - series.iloc[0]['mean']],
        [row.cumulative_rmse, row.cumulative_mae, row.final_error, row.hourly_rmse,
         row.hourly_mae, row.observed_new, row.predicted_new])
    reference = curves[(curves.origin == row.origin) & (curves.model == 'Momentum GNN')].sort_values('lead')
    np.testing.assert_array_equal(series.observed, reference.observed)


# The narrative includes specific findings: reject a new run that invalidates them.
short = wave[wave.horizon == 12].pivot(index='origin', columns='model', values='cumulative_rmse')
long = wave[wave.horizon == 24].pivot(index='origin', columns='model', values='cumulative_rmse')
checks = [
    short.loc[72].idxmin() == 'LT',
    all(short.loc[o, 'Momentum GNN'] < short.loc[o, m] for o in (84, 96, 108) for m in ('IC', 'LT')),
    all(short.loc[o, 'Activity only'] < short.loc[o, 'Momentum GNN'] for o in (72, 96, 108)),
    short.loc[84, 'Activity only'] == short.loc[84, 'Momentum GNN'],
    all(long.loc[o, 'Momentum GNN'] > long.loc[o, 'Recent rate'] for o in (72, 96, 108)),
    all(f'{short.loc[96, m]:.1f}' == value for m, value in
        [('Momentum GNN', '25.7'), ('Recent rate', '39.1'), ('Activity only', '23.6')]),
]
for name in ('Activity only', 'Momentum GNN'):
    checkpoint = selected[(selected.origin == 84) & (selected.model == name)]
    checks.append(len(checkpoint) == 1 and checkpoint.iloc[0].epoch == 0)
if not all(checks):
    raise ValueError('Saved results changed: update the presentation narrative before publishing')


for name in kit.namelist():
    if name.endswith('.png'):
        (OUT / Path(name).name).write_bytes(kit.read(name))
for name in ('metrics.csv', 'curves.csv', 'selected.csv', 'manifest.json', 'feature_schema.json'):
    (OUT / ('wave_' + name)).write_bytes(kit.read(name))


def save(fig, slug, caption, rect=None):
    fig.tight_layout(rect=rect)
    fig.savefig(OUT / f'{slug}.png', dpi=200, facecolor='white')
    plt.close(fig)
    captions[slug] = caption

# Full event context uses observations from this same report, with separate
# forecast segments rather than stitching independently initialized runs.
fig, ax = plt.subplots(figsize=(13, 6))
ax.plot(np.arange(len(full_observed)), full_observed, color=colors['Observed'],
        lw=3, label='Observed · full week', zorder=5)
origin_colors = ('#008c7e', '#c68c31', '#8663a9', '#377dab')
for origin, color in zip(manifest['config']['origins'], origin_colors):
    series = curves[(curves.origin == origin) & (curves.model == 'Momentum GNN')].sort_values('hour')
    ax.plot(series.hour, series['mean'], color=color, lw=2.3, ls='--',
            label=f'Momentum GNN · {origin}h origin')
    ax.fill_between(series.hour, series.p10, series.p90, color=color, alpha=.10)
    ax.scatter([origin], [full_observed[origin]], color=color, s=65,
               edgecolor='white', zorder=6)
    ax.axvline(origin, color=color, lw=.8, ls=':', alpha=.5)
ax.set(title='Full-week adoption · separate 24-hour Momentum GNN forecasts',
       xlabel='Hour since July 1, 2012 (UTC)',
       ylabel='Cumulative first-time retweeters (users)',
       xlim=(0, manifest['config']['end']), ylim=(0, None), xticks=np.arange(0, 169, 24))
ax.legend(loc='upper left', fontsize=10)
save(fig, '10_full_week_overview',
     'Observed adoption across the full 168-hour week in the same 5,000-user sample. '
     'Each dashed Momentum GNN segment is a separately fitted 24-hour forecast, '
     'initialized at its colored dot from observed history at 72, 84, 96, or 108 hours. '
     'Lines are 50-draw means; shading is the 10th–90th simulation percentile. '
     'These segments overlap and are not stitched into a continuous forecast. '
     'There are no saved forecasts before hour 72 or after hour 132.')

# The heuristic onboarding retains its clearly separate historical experiment.
h = pd.read_csv(ROOT / 'experiments/heuristic/benchmark/curves.csv')
fig, ax = plt.subplots()
ax.plot(h.hour, h.observed, color=colors['Observed'], lw=3, label='Observed')
for name in ('IC', 'LT'):
    ax.plot(h.hour, h[f'{name}_mean'], label=name, color=colors[name], lw=2)
    ax.fill_between(h.hour, h[f'{name}_p10'], h[f'{name}_p90'], color=colors[name], alpha=.12)
ax.axvline(72, color='#777777', ls='--', label='Fitting ends (72h)')
ax.set(xlabel='Hour since July 1, 2012 (UTC)', ylabel='Cumulative first-time retweeters (users)',
       title='Historical heuristic continuation · initialize at 24h', xlim=(24,168))
ax.legend(loc='upper left', fontsize=10)
save(fig, '07_heuristic_continuation',
     'Historical IC/LT benchmark only. Fit boundaries 25–72; score boundaries 73–168. '
     '50-draw means and 10th–90th simulation percentiles. The pre-72h segment is fitted, '
     'not held out. These scores must not be ranked against the current short forecasts.')

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for ax, origin in zip(axes.flat, manifest['config']['origins']):
    frame = curves[(curves.origin == origin) & (curves.lead <= 12)]
    observed = frame[frame.model == 'Momentum GNN'].sort_values('lead')
    initial = observed.iloc[0].observed
    ax.plot(observed.lead, observed.observed - initial, color=colors['Observed'], lw=3, label='Observed')
    for name in colors:
        if name == 'Observed':
            continue
        series = frame[frame.model == name].sort_values('lead')
        ax.plot(series.lead, series['mean'] - initial, label=name, color=colors[name],
                lw=2, ls='--' if name == 'Activity only' else '-')
        if name == 'Momentum GNN':
            ax.fill_between(series.lead, series.p10 - initial, series.p90 - initial,
                            color=colors[name], alpha=.14)
    ax.set(title=f'Origin {origin}h · next 12 hours', xlabel='Hours after forecast origin',
           ylabel='New adopters since origin', xlim=(0, 12), ylim=(0, None))
handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=6, fontsize=10)
save(fig, '08_matched_forecasts',
     'Current Momentum GNN and four controls, all initialized at each observed origin. '
     'Twelve-hour autonomous forecasts; 50-draw means, Momentum GNN 10th–90th simulation band. '
     'Panels use different vertical scales. Activity only and Momentum GNN coincide at 84h '
     'because both select epoch zero. IC restarts all observed adopters with fresh attempts; '
     'this is a restart baseline, not a continuation of their original transmission histories.',
     rect=(0, 0, 1, .94))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for name in colors:
    if name == 'Observed':
        continue
    rows = wave[(wave.model == name) & (wave.horizon == 12)].sort_values('origin')
    for ax, key in zip(axes, ('cumulative_rmse', 'final_error')):
        ax.plot(rows.origin, rows[key], 'o-', color=colors[name], label=name)
axes[0].set(title='12-hour curve error', ylabel='Cumulative RMSE (users)')
axes[1].set(title='12-hour endpoint error', ylabel='Predicted minus observed (users)')
axes[1].axhline(0, color='#777777', ls='--')
for ax in axes:
    ax.set(xlabel='Forecast origin (hour)', xticks=manifest['config']['origins'])
axes[0].legend(fontsize=9)
save(fig, '09_matched_errors',
     'Current models at the same 12-hour horizon. Left: cumulative RMSE (lower is better). '
     'Right: signed endpoint error (closer to zero is better). Connecting lines guide the eye '
     'between separately fitted origins; they are not trajectories or independent-event evidence.')

def figure(slug):
    return f'<figure><a href="presentation-assets/{slug}.png"><img src="presentation-assets/{slug}.png" alt="{escape(captions[slug])}"></a><figcaption>{escape(captions[slug])} <a href="presentation-assets/{slug}.png" download>Download PNG</a></figcaption></figure>'

style = '''body{margin:0;background:#f5f3ee;color:#183142;font:18px/1.6 system-ui,sans-serif}main{max-width:1060px;margin:auto;padding:50px 28px}nav{display:flex;gap:24px;flex-wrap:wrap;border-bottom:1px solid #bdc8cb;padding-bottom:18px}a{color:#007b70}h1{font-size:clamp(32px,5vw,52px);line-height:1.12;max-width:950px}h2{font-size:28px;line-height:1.3;margin-top:42px}h3{font-size:20px}p,li{max-width:900px}figure{margin:30px 0}img{width:100%;height:auto;background:white}figcaption,footer{font-size:13px;color:#536775}.lead{font-size:23px}.takeaway{border-left:4px solid #008c7e;padding:14px 24px;background:#e7eeea}.eyebrow{font-size:13px;text-transform:uppercase;letter-spacing:2px}.columns{display:grid;grid-template-columns:1fr 1fr;gap:32px}table{border-collapse:collapse;width:100%;background:white;font-size:16px}td,th{padding:12px;text-align:right;border-bottom:1px solid #dce2e4}td:first-child,th:first-child{text-align:left}@media(max-width:650px){.columns{grid-template-columns:1fr}table{font-size:12px}td,th{padding:6px}}@media print{body{background:white}nav,.print{display:none}main{padding:0}figure,table,.takeaway{break-inside:avoid}h2{break-after:avoid}}'''
nav = '<nav><a href="presentation.html">Start</a><a href="heuristics-onboarding.html">01 Heuristics</a><a href="gnn-onboarding.html">02 GNN</a><a href="synthesis.html">03 Synthesis</a></nav>'
def page(file, title, body):
    (ROOT / file).write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title><style>{style}</style></head><body><main>{nav}<p class="eyebrow">Higgs diffusion · initial presentation draft</p><h1>{title}</h1>{body}<footer>Built from saved repository results. No retraining. Exploratory evidence from one previously inspected event. Figures are available in presentation-assets/.</footer></main></body></html>')

page('presentation.html', 'How far can network diffusion models take us?', '''
<p class="lead">Simple diffusion rules establish a baseline. Activity-based pipelines improve some short forecasts. The added value of graph structure remains unproven.</p>
<h2>A six-slide story</h2><ol>
<li><b>Question & data:</b> predict first-time retweet adoption during the Higgs event, July 1–7, 2012.</li>
<li><b>Heuristics:</b> independent cascade (IC) and linear threshold (LT) turn neighbor exposure into adoption.</li>
<li><b>Baseline result:</b> IC follows the cumulative curve better than LT, but both miss substantial adoption.</li>
<li><b>GNN:</b> combine recent activity with directed neighbor information to estimate adoption probability.</li>
<li><b>Matched short forecasts:</b> at the 12-hour horizon, neural pipelines beat IC/LT at later origins; activity alone explains much of the gain.</li>
<li><b>Conclusion:</b> forecast origin and horizon change the ranking; no consistent graph advantage yet.</li></ol>
<p>Read <a href="heuristics-onboarding.html">Heuristics</a> → <a href="gnn-onboarding.html">GNN</a> → <a href="synthesis.html">Synthesis</a>. Each page includes slide-ready claims, figures, and caveats. Click any figure for its PNG.</p>
''' + figure('01_observed_wave') + '''<p>Common data: a topology-only breadth-first sample of 5,000 users and 217,777 directed influence edges. Adoption means the actor’s first observed RT, not every retweet. The sample is not representative of all Twitter users; edges do not establish causal transmission.</p>''')

page('heuristics-onboarding.html', '01 / Heuristics: diffusion through fixed rules', '''
<p class="lead">IC models one-shot transmission; LT models accumulated social exposure.</p>
<div class="columns"><div><h2>Independent cascade</h2><p>Each newly active user gets one independent attempt to activate each inactive outgoing neighbor, with probability <i>p</i>. Successful users become the next frontier. Adoption is permanent.</p></div>
<div><h2>Linear threshold</h2><p>Each user draws a fixed threshold uniformly from 0 to 1. They adopt when the active fraction of incoming neighbors, multiplied by a fitted scale, reaches that threshold. Adoption is permanent.</p></div></div>
<h2>What was fitted?</h2><p>Initialize from 47 observed adopters at hour 24. Fit each rule’s strength and simulation-step duration to cumulative adoption at boundaries 25–72. Continue autonomously and score boundaries 73–168. Future observed adopters are never inserted into the simulation.</p>
''' + figure('07_heuristic_continuation') + '''
<div class="takeaway"><b>Say this:</b> “IC had lower held-out cumulative RMSE than LT: 792.9 versus 1,891.4 users. Both underpredicted final adoption, by 870.4 and 2,131.5 users respectively.”</div>
<h2>Why this is a useful baseline</h2><p>The rules are interpretable and expose what a fixed network-spread mechanism can explain. They do not model new external arrivals or changing news intensity. Their simulation step is mapped to hours through fitting; it is not an intrinsic real-time mechanism.</p>
<p><a href="experiments/heuristic/heuristic_models.html">Full heuristic report</a> · <a href="experiments/heuristic/benchmark/metrics.csv">Saved metrics</a></p>''')

page('gnn-onboarding.html', '02 / GNN: learn adoption from activity and neighbors', '''
<p class="lead">The current momentum GNN predicts each inactive user’s next-hour adoption probability, then simulates how those adoptions change the next hour’s inputs.</p>
<h2>Inputs → prediction → rollout</h2><ol><li><b>Recent activity:</b> 1-, 3-, and 6-hour adoption counts/rates, growth ratios, and the fraction already active.</li>
<li><b>Graph information:</b> user in/out degree, incoming-neighbor adoption and recency, and mean neighbor degree. A fixed directed mean aggregation gathers raw neighbor features before the neural network; it is not a stack of learned message-passing layers.</li>
<li><b>Prediction:</b> a small neural network learns a bounded adjustment to a recent-rate base hazard, producing an adoption probability.</li>
<li><b>Simulation:</b> sample new adoptions; advance all features using simulated states only. Run 50 trajectories.</li></ol>
<h2>The controls matter</h2><p><b>Activity only</b> receives the same global activity features but no graph features. <b>Recent rate</b> holds the initial three-hour adoption rate fixed; the neural base hazard instead updates with simulated activity and adds smoothing. IC and LT are retuned and reinitialized at each origin. IC gives every observed adopter fresh transmission attempts, so these are restart controls for this specific setup.</p>
<p>Forecast origins: 72, 84, 96, and 108 hours; horizons: 6, 12, and 24 hours. Neural checkpoints are selected on the last six pre-origin hours, then refitted on all pre-origin examples. The week was already inspected, so this remains exploratory.</p>
''' + figure('02_forecast_hourly') + '''
<div class="takeaway"><b>Say this:</b> “At hour 96, the GNN’s 12-hour cumulative RMSE was 25.7 users, versus 39.1 for recent rate—but activity-only learning was better at 23.6. The activity-based pipeline helps here; this comparison does not isolate learning from its moving base hazard or establish a graph advantage.”</div>
<p>At hour 84, both neural models select epoch zero and coincide with the moving recent-rate hazard; no learned adjustment contributes to that result. At hour 72, all models miss the unseen surge.</p>
<details><summary>Two GNN experiments: keep them distinct</summary><p>The earlier continuation GNN uses active state, degree, elapsed time, and mean neighbor features. It starts at hour 24, trains at hours 24–47, selects at 48–59, calibrates at 60–71, and scores boundaries 73–168. It is not the current momentum GNN.</p><p>The all-week reconstruction figure is an in-sample demonstration with observed-state refresh, not a held-out forecast. Keep it out of a forecast-performance claim.</p></details>
<p><a href="experiments/gnn/gnn.html">Full GNN report and replay</a> · <a href="experiments/gnn/preburst.html">Earlier continuation report</a></p>''')

table = wave.query('horizon == 12').pivot(index='model',columns='origin',values='cumulative_rmse').reindex(['Recent rate','Activity only','Momentum GNN','IC','LT'])
table.columns = [f'{n}h origin' for n in table.columns]
page('synthesis.html', '03 / Synthesis: current Momentum GNN forecasts', '''
<p class="lead">This comparison uses the current Momentum GNN throughout. Recent activity helps some short forecasts, but these results do not establish a consistent benefit from graph features.</p>
<h2>1. The full event at a glance</h2><p>The solid curve shows the entire observed week. Each dashed curve shows what the current Momentum GNN predicted for the next 24 hours from a different starting point. Colored dots mark where forecasts begin; each starts from the actual observed total at that hour.</p>
''' + figure('10_full_week_overview') + '''
<p>This is a full-week view of the event with short forecast windows, not a single week-long forecast. The pre-surge forecast misses the burst; the forecast starting at hour 84 carries the burst forward too strongly. Later forecasts begin with more observed history.</p>
<h2>2. Compare the same forecast task</h2><p>All five models start from observed history at hours 72, 84, 96, or 108 and predict the next 12 hours autonomously. Each origin is a separate fit using pre-origin data. The earlier hour-24 GNN benchmark is not used in these plots.</p>
''' + figure('08_matched_forecasts') + '''
<p>These compare complete pipelines, not architecture alone. The neural models permit adoption without active neighbors; IC/LT require exposure. IC restarts every observed adopter with a fresh transmission attempt at each origin. This restart assumption can create a large initial jump. IC/LT fit the preceding 24-hour curve; neural checkpoints use pre-origin next-hour prediction loss.</p>
<h2>3. Errors depend on origin and horizon</h2><p>Cumulative RMSE in users over the next 12 hours; lower is better.</p>
''' + table.to_html(float_format=lambda n: f'{n:,.1f}', border=0) + '''
<p><small>Source: <a href="presentation-assets/wave_metrics.csv">metrics embedded in the saved GNN report</a>. These short-horizon errors are not comparable to the historical hour-24 continuation scores.</small></p>
''' + figure('09_matched_errors') + figure('04_all_models_and_horizons') + '''
<ul><li><b>Before the surge (72h):</b> LT is best among these models, but every model substantially misses the burst.</li><li><b>Later origins (84/96/108h):</b> momentum GNN beats the refitted IC/LT controls at the 12-hour horizon.</li><li><b>Graph contribution:</b> activity only ties the GNN at 84h and beats it at the other three origins for 12-hour cumulative RMSE.</li></ul>
<p>At 84h both neural models select epoch zero: their learned residual is zero, so this result is a moving, smoothed recent-rate hazard, not evidence of learned graph effects. The Recent rate control instead holds its initial rate fixed without the same smoothing. At 24-hour horizons, Momentum GNN is worse than fixed Recent rate at 72h, 96h, and 108h; the 12-hour ranking does not generalize to every horizon.</p>
<div class="takeaway"><b>Closing slide:</b> “Simple diffusion rules are useful baselines. Recent activity improves some short forecasts, but the results do not yet show that graph structure adds consistent predictive value. Predicting the onset of a new surge remains the hardest task.”</div>
<h2>Scope of this draft</h2><p>One previously inspected event; a nonrepresentative graph sample; four correlated forecast origins. Simulation bands describe stochastic trajectories, not uncertainty across events or fitted models. The current Momentum GNN results use one graph sample. The archived earlier GNN sensitivity runs do not establish repeated-sample evidence for this model. Prompted agents have no results yet and are excluded.</p>
<p>Historical reference only: <a href="experiments/gnn/preburst.html">earlier graph GNN continuation</a>. It is a different model and protocol, retained for provenance.</p>
<p>Next evidence to collect: predeclare a matched protocol on fresh events or time periods, repeat graph samples for every family, add a moving smoothed-rate control with its neural residual fixed at zero at every origin, and test graph features against activity-only controls. These additional experiments have not been run.</p>''')

# Remove only superseded generated comparison assets; benchmarks remain preserved.
for obsolete in ('08_continuation_synthesis.png', '09_error_tradeoff.png'):
    (OUT / obsolete).unlink(missing_ok=True)

(OUT / 'CAPTIONS.txt').write_text('\n\n'.join(f'{slug}.png\n{caption}' for slug,caption in captions.items()) + '\n')
print(f'Built four HTML pages and {len(captions)} PNGs in {OUT}')
