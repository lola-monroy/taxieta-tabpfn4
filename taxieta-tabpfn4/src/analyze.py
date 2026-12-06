"""Paired bootstrap of fixed April holdout; no model/API calls."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / 'output'
KEYS = ['pu_zone','do_zone','hour','ten_min_bin','weekday','weekend','duration_min','route_support']

def analyze(out=OUT):
    out = Path(out)
    runs = {p.stem.removeprefix('predictions_'): pd.read_csv(p) for p in sorted(out.glob('predictions_*.csv'))}
    ref = runs['tabpfn4_100000']
    for name, p in runs.items():
        if not p[KEYS].equals(ref[KEYS]):
            raise ValueError(f'Holdout mismatch: {name}')
    groups = {'all trips': np.ones(len(ref), dtype=bool), 'overnight': ref.hour < 6}
    groups.update({str(g): ref.route_support == g for g in ref.route_support.unique()})
    pairs = [('tabpfn4_100000','tabpfn4_1000000'),('tabpfn4_100000','tabpfn4_10000000'),('tabpfn4_1000000','tabpfn4_10000000'),('tabpfn4_5000000','tabpfn4_10000000'),('lightgbm_10000000','tabpfn4_100000')]
    rng = np.random.default_rng(42)
    rows = []
    for a,b in pairs:
        for group, mask in groups.items():
            d = (runs[a].abs_error_min-runs[b].abs_error_min)[mask].to_numpy()
            lo,hi = np.quantile(d[rng.integers(len(d),size=(10000,len(d)))].mean(axis=1),[.025,.975]) if len(d)>1 else (np.nan,np.nan)
            rows.append(dict(baseline=a,comparison=b,segment=group,n=len(d),improvement_min=d.mean(),ci_low=lo,ci_high=hi))
    result = pd.DataFrame(rows)
    result.to_csv(out/'paired_analysis.csv',index=False)
    return result

if __name__ == '__main__':
    print(analyze().to_string(index=False))
