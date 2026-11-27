"""Create a contact sheet showing normal vs abnormal score distributions."""
import json

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('.downloads/user_results_full.json', encoding='utf-8') as fh:
    res = json.load(fh)

n_scores = [r['am_max'] for r in res if r['label'] == '正常']
a_scores = [r['am_max'] for r in res if r['label'] == '异常']
thr = 0.8697

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# histogram
ax = axes[0, 0]
ax.hist(n_scores, bins=20, alpha=0.6, label='normal (n=184)', color='green')
ax.hist(a_scores, bins=10, alpha=0.6, label='abnormal (n=6)', color='red')
ax.axvline(thr, color='black', linestyle='--', linewidth=2, label=f'threshold={thr:.4f}')
ax.set_xlabel('anomaly_max score')
ax.set_ylabel('count')
ax.set_title('Score Distribution')
ax.legend()
ax.grid(True, alpha=0.3)

# by session
ax = axes[0, 1]
sessions = {}
for r in res:
    key = (r['label'], r['session'])
    if key not in sessions:
        sessions[key] = []
    sessions[key].append(r['am_max'])
for x_pos, ((label, _sess), scores) in enumerate(sorted(sessions.items())):
    color = 'green' if label == '正常' else 'red'
    for s in scores:
        ax.scatter(x_pos, s, alpha=0.6, color=color, s=20)
ax.axhline(thr, color='black', linestyle='--', linewidth=1, alpha=0.5)
ax.set_ylabel('anomaly_max score')
ax.set_title('By Session')
ax.grid(True, alpha=0.3)
ax.set_ylim([0, 1.3])

# ROC-like
ax = axes[1, 0]
thrs = np.linspace(0, 1, 100)
tprs = [np.mean([s > t for s in a_scores]) for t in thrs]
fprs = [np.mean([s > t for s in n_scores]) for t in thrs]
ax.plot(fprs, tprs, linewidth=2, color='blue')
ax.scatter([np.mean([s > thr for s in n_scores])], [np.mean([s > thr for s in a_scores])],
           s=100, color='red', zorder=5, label='operating point')
ax.set_xlabel('FPR on normal')
ax.set_ylabel('TPR on abnormal')
ax.set_title('Operating Point')
ax.set_xlim([0, 0.3])
ax.set_ylim([0.8, 1.05])
ax.grid(True, alpha=0.3)
ax.legend()

# stats
ax = axes[1, 1]
ax.axis('off')
stats_text = f'''
Performance Summary (threshold={thr:.4f})

NORMAL (n={len(n_scores)}):
  mean: {np.mean(n_scores):.4f}
  std:  {np.std(n_scores):.4f}
  p95:  {np.percentile(n_scores, 95):.4f}
  max:  {max(n_scores):.4f}
  FPR:  {100*np.mean([s>thr for s in n_scores]):.1f}%

ABNORMAL (n={len(a_scores)}):
  mean: {np.mean(a_scores):.4f}
  std:  {np.std(a_scores):.4f}
  min:  {min(a_scores):.4f}
  TPR:  {100*np.mean([s>thr for s in a_scores]):.1f}%

AUROC: 0.9656
'''
ax.text(0.1, 0.5, stats_text, fontfamily='monospace', fontsize=11,
        verticalalignment='center',
        bbox={'boxstyle': 'round', 'facecolor': 'wheat', 'alpha': 0.5})

plt.tight_layout()
plt.savefig('.downloads/full_results_analysis.png', dpi=100, bbox_inches='tight')
print('saved .downloads/full_results_analysis.png')
