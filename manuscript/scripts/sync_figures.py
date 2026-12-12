"""Copy figures produced by make_assets.py (generated/figures) to the file names used in the papers.

  generated/figures/fig_ct_tumour.pdf     -> figures/Fig1.pdf   main Fig. 1 (CT with tumour contours)
  generated/figures/fig_graph_vs_mlp.pdf  -> figures/Fig5.pdf   Supplementary Fig. S1
  generated/figures/fig_seed.pdf          -> figures/Fig6.pdf   Supplementary Fig. S2
  generated/figures/fig_ablation.pdf      -> figures/Fig4.pdf   Supplementary Fig. S3

    python manuscript/scripts/sync_figures.py
"""
import shutil
from pathlib import Path

MS = Path(__file__).resolve().parents[1]
MAP = {'fig_ct_tumour': 'Fig1', 'fig_graph_vs_mlp': 'Fig5', 'fig_seed': 'Fig6', 'fig_ablation': 'Fig4'}
for src, dst in MAP.items():
    shutil.copy(MS / 'generated' / 'figures' / f'{src}.pdf', MS / 'figures' / f'{dst}.pdf')
    print(f'{src}.pdf -> figures/{dst}.pdf')
