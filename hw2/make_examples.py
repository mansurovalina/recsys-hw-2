"""Понятный пример перестановки одного и того же i2i-списка."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
cache = root / 'cache'
q = np.load(cache / 'pairs.npz')
a, b = q['a'], q['b']
s = np.load(cache / 'pair_scores.npz')
rel, attr, keep = s['relevance'], s['attractiveness'], s['keep']
meta = pd.read_csv(cache / 'metadata.csv', dtype=str).fillna('')
# Первый объект о пирогах с достаточным списком — наглядная бытовая тема.
# Выбор не зависит от test и от качества перестановки.
for anchor in range(len(meta)):
    ids = np.flatnonzero((a == anchor) & keep)
    if len(ids) >= 10 and 'пирог' in meta.iloc[anchor]['title'].lower():
        break
by_rel = ids[np.lexsort((b[ids], -rel[ids]))]
by_attr = ids[np.lexsort((b[ids], -attr[ids]))]
rank_rel = {int(j):k+1 for k,j in enumerate(by_rel)}
rank_attr = {int(j):k+1 for k,j in enumerate(by_attr)}
rows=[]
for j in by_rel[:10]:
    rows.append({'candidate':meta.iloc[b[j]]['title'], 'relevance':float(rel[j]),
                 'attractiveness':float(attr[j]), 'rank_by_relevance':rank_rel[int(j)],
                 'rank_by_attractiveness':rank_attr[int(j)]})
(root / 'results/reordering_example.json').write_text(json.dumps({
    'anchor':meta.iloc[anchor]['title'], 'list_length':len(ids), 'rows':rows,
    'top10_by_relevance':[meta.iloc[b[j]]['title'] for j in by_rel[:10]],
    'top10_by_attractiveness':[meta.iloc[b[j]]['title'] for j in by_attr[:10]],
}, ensure_ascii=False, indent=2))
