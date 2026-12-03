"""Build a brief offline presentation from saved results only; no training."""
import base64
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
for name in kit.namelist():
    if name.endswith('.png'):
        (OUT / Path(name).name).write_bytes(kit.read(name))
for name in ('metrics.csv', 'manifest.json', 'feature_schema.json'):
    (OUT / ('wave_' + name)).write_bytes(kit.read(name))

plt.rcParams.update({'font.size': 12, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.figsize': (12, 5)})
colors = {'Observed': '#172f42', 'IC': '#377dab', 'LT': '#b56378', 'GNN': '#008c7e'}
h = pd.read_csv(ROOT / 'experiments/heuristic/benchmark/curves.csv')
g = pd.read_csv(ROOT / 'experiments/gnn/benchmark/curves.csv')
assert h[['hour', 'observed']].equals(g[['hour', 'observed']])

def save(fig, slug, caption):
    fig.tight_layout()
    fig.savefig(OUT / f'{slug}.png', dpi=200, facecolor='white')
    plt.close(fig)
    captions[slug] = caption

for names, slug in [(('IC', 'LT'), '07_heuristic_continuation'),
                    (('IC', 'LT', 'GNN'), '08_continuation_synthesis')]:
    fig, ax = plt.subplots()
    ax.plot(h.hour, h.observed, color=colors['Observed'], lw=3, label='Observed')
    for name in names:
        frame = g if name == 'GNN' else h
        ax.plot(frame.hour, frame[f'{name}_mean'], label=name, color=colors[name], lw=2)
        ax.fill_between(frame.hour, frame[f'{name}_p10'], frame[f'{name}_p90'], color=colors[name], alpha=.12)
    ax.axvline(72, color='#777777', ls='--', label='Fitting ends (72h)')
    ax.set(xlabel='Hour since July 1, 2012 (UTC)', ylabel='Cumulative first-time retweeters (users)',
           title='Hour-24 autonomous continuation · seed 42 · 5,000 users', xlim=(24,168))
    ax.legend(loc='upper left', fontsize=10)
    save(fig, slug, 'Source: preserved heuristic and GNN benchmark/curves.csv; July 1–7, 2012. '
         '50-draw means and 10th–90th simulation percentiles. Initialize at hour 24; score boundaries 73–168. '
         'The continuation GNN is the earlier model, not the momentum GNN. Fitting procedures differ by family.')

metrics = pd.concat([pd.read_csv(ROOT / 'experiments/heuristic/benchmark/metrics.csv').query("model in ['IC','LT']"),
                     pd.read_csv(ROOT / 'experiments/gnn/benchmark/metrics.csv').query("model == 'GNN'")]).set_index('model')
fig, axes = plt.subplots(1,2,figsize=(12,4.7))
for ax, key, title in zip(axes, ('test_rmse','final_error'), ('Curve error: lower is better','Final-size error: closer to zero is better')):
    bars = ax.bar(metrics.index, metrics[key], color=[colors[n] for n in metrics.index])
    ax.bar_label(bars, fmt='%.1f', padding=4)
    ax.axhline(0,color='#777777',lw=.8)
    ax.set(title=title, ylabel='Users', xlabel='Continuation model')
    ax.margins(y=.2)
save(fig, '09_error_tradeoff', 'Source: preserved benchmark metrics.csv files; seed 42. Left: cumulative RMSE over boundaries 73–168. '
     'Right: predicted minus observed cumulative adoption at hour 168. A good endpoint does not guarantee good timing.')

def figure(slug):
    return f'<figure><a href="presentation-assets/{slug}.png"><img src="presentation-assets/{slug}.png" alt="{escape(captions[slug])}"></a><figcaption>{escape(captions[slug])} <a href="presentation-assets/{slug}.png" download>Download PNG</a></figcaption></figure>'

style = '''body{margin:0;background:#f5f3ee;color:#183142;font:18px/1.6 system-ui,sans-serif}main{max-width:1060px;margin:auto;padding:50px 28px}nav{display:flex;gap:24px;flex-wrap:wrap;border-bottom:1px solid #bdc8cb;padding-bottom:18px}a{color:#007b70}h1{font-size:clamp(32px,5vw,52px);line-height:1.12;max-width:950px}h2{font-size:28px;line-height:1.3;margin-top:42px}h3{font-size:20px}p,li{max-width:900px}figure{margin:30px 0}img{width:100%;height:auto;background:white}figcaption,footer{font-size:13px;color:#536775}.lead{font-size:23px}.takeaway{border-left:4px solid #008c7e;padding:14px 24px;background:#e7eeea}.eyebrow{font-size:13px;text-transform:uppercase;letter-spacing:2px}.columns{display:grid;grid-template-columns:1fr 1fr;gap:32px}table{border-collapse:collapse;width:100%;background:white;font-size:16px}td,th{padding:12px;text-align:right;border-bottom:1px solid #dce2e4}td:first-child,th:first-child{text-align:left}@media(max-width:650px){.columns{grid-template-columns:1fr}table{font-size:12px}td,th{padding:6px}}@media print{body{background:white}nav,.print{display:none}main{padding:0}figure,table,.takeaway{break-inside:avoid}h2{break-after:avoid}}'''
nav = '<nav><a href="presentation.html">Start</a><a href="heuristics-onboarding.html">01 Heuristics</a><a href="gnn-onboarding.html">02 GNN</a><a href="synthesis.html">03 Synthesis</a></nav>'
def page(file, title, body):
    (ROOT / file).write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title><style>{style}</style></head><body><main>{nav}<p class="eyebrow">Higgs diffusion · initial presentation draft</p><h1>{title}</h1>{body}<footer>Built from saved repository results. No retraining. Exploratory evidence from one previously inspected event. Figures are available in presentation-assets/.</footer></main></body></html>')

page('presentation.html', 'How far can network diffusion models take us?', '''
<p class="lead">Simple diffusion rules establish a baseline. Learned activity dynamics improve some short forecasts. The added value of graph structure remains unproven.</p>
<h2>A six-slide story</h2><ol>
<li><b>Question & data:</b> predict first-time retweet adoption during the Higgs event, July 1–7, 2012.</li>
<li><b>Heuristics:</b> independent cascade (IC) and linear threshold (LT) turn neighbor exposure into adoption.</li>
<li><b>Baseline result:</b> IC follows the cumulative curve better than LT, but both miss substantial adoption.</li>
<li><b>GNN:</b> combine recent activity with directed neighbor information to estimate adoption probability.</li>
<li><b>Matched short forecasts:</b> learned models beat IC/LT at later origins; activity alone explains much of the gain.</li>
<li><b>Conclusion:</b> endpoint, timing, and forecast origin change the ranking; no universal winner yet.</li></ol>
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
<li><b>Graph information:</b> user in/out degree, incoming-neighbor adoption and recency, and mean neighbor degree. A directed mean aggregation gathers the messages.</li>
<li><b>Prediction:</b> a small neural network learns a bounded adjustment to a recent-rate base hazard, producing an adoption probability.</li>
<li><b>Simulation:</b> sample new adoptions; advance all features using simulated states only. Run 50 trajectories.</li></ol>
<h2>The controls matter</h2><p><b>Activity only</b> receives the same global activity features but no graph features. <b>Recent rate</b> extrapolates recent adoption. IC and LT are retuned and reinitialized at each origin, making them controls for this specific forecasting setup.</p>
<p>Forecast origins: 72, 84, 96, and 108 hours; horizons: 6, 12, and 24 hours. Neural checkpoints are selected on the last six pre-origin hours, then refitted on all pre-origin examples. The week was already inspected, so this remains exploratory.</p>
''' + figure('02_forecast_hourly') + '''
<div class="takeaway"><b>Say this:</b> “At hour 96, the GNN’s 12-hour cumulative RMSE was 25.7 users, versus 39.1 for recent rate—but activity-only learning was better at 23.6. Learning helps here; graph structure has not earned the credit.”</div>
<p>At hour 84, both neural models select epoch zero and coincide with the moving recent-rate hazard. At hour 72, all models miss the unseen surge.</p>
<details><summary>Two GNN experiments: keep them distinct</summary><p>The earlier continuation GNN uses active state, degree, elapsed time, and mean neighbor features. It starts at hour 24, trains at hours 24–47, selects at 48–59, calibrates at 60–71, and scores boundaries 73–168. It is not the current momentum GNN.</p><p>The all-week reconstruction figure is an in-sample demonstration with observed-state refresh, not a held-out forecast. Keep it out of a forecast-performance claim.</p></details>
<p><a href="experiments/gnn/gnn.html">Full GNN report and replay</a> · <a href="experiments/gnn/preburst.html">Earlier continuation report</a></p>''')

wave = pd.read_csv(BytesIO(kit.read('metrics.csv')))
table = wave.query('horizon == 12').pivot(index='model',columns='origin',values='cumulative_rmse').reindex(['Recent rate','Activity only','Momentum GNN','IC','LT'])
table.columns = [f'{n}h origin' for n in table.columns]
page('synthesis.html', '03 / Synthesis: timing matters more than a single score', '''
<p class="lead">The current results support a conditional conclusion: fixed rules can be competitive over a long continuation, while recent activity helps later short forecasts. A consistent graph advantage is not established.</p>
<h2>1. Long continuation: curve fit and endpoint disagree</h2><p>The preserved benchmarks share inputs, graph sample, seed hour 24, and scoring boundaries 73–168. Their fitting procedures and model assumptions differ: the learned models allow adoption without active neighbors; IC/LT require exposure. This is a comparison of complete pipelines, not an isolated test of architecture.</p>
''' + figure('09_error_tradeoff') + '''<p>IC has lower curve RMSE than the earlier GNN (792.9 vs 940.3), while the GNN’s final-size error is much smaller (+177.1 vs −870.4 users). Matching the endpoint does not mean matching the wave’s timing.</p>
''' + figure('08_continuation_synthesis') + '''
<h2>2. Matched short forecasts: the ranking changes with origin</h2><p>Cumulative RMSE in users over the next 12 hours; lower is better. These are separate fits, initialized from the same observed history within each origin.</p>
''' + table.to_html(float_format=lambda n: f'{n:,.1f}', border=0) + '''
<p><small>Source: <a href="presentation-assets/wave_metrics.csv">metrics embedded in the saved GNN report</a>. Do not rank these short-horizon errors against the long-continuation errors above.</small></p>
''' + figure('04_all_models_and_horizons') + '''
<ul><li><b>Before the surge (72h):</b> LT is best among these models, but every model substantially misses the burst.</li><li><b>Later origins (84/96/108h):</b> momentum GNN beats the refitted IC/LT controls at the 12-hour horizon.</li><li><b>Graph contribution:</b> activity only ties the GNN at 84h and beats it at the other three origins for 12-hour cumulative RMSE.</li></ul>
<div class="takeaway"><b>Closing slide:</b> “Simple diffusion rules are useful baselines. Recent activity improves some short forecasts, but the results do not yet show that graph structure adds consistent predictive value. Predicting the onset of a new surge remains the hardest task.”</div>
<h2>Scope of this draft</h2><p>One previously inspected event; a nonrepresentative graph sample; four correlated forecast origins. Simulation bands describe stochastic trajectories, not uncertainty across events or fitted models. The earlier GNN sensitivity runs vary graph samples, but do not establish a repeated-sample IC-versus-GNN ranking. Prompted agents have no results yet and are excluded.</p>
<p>Next evidence to collect: predeclare a matched protocol on fresh events or time periods, repeat graph samples for every family, and test whether graph features improve on activity-only controls.</p>''')

(OUT / 'CAPTIONS.txt').write_text('\n\n'.join(f'{slug}.png\n{caption}' for slug,caption in captions.items()) + '\n')
print(f'Built four HTML pages and {len(captions)} PNGs in {OUT}')
