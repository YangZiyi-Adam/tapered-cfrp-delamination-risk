"""Append one terminal 'dropped-ply separation' observation to every edge trajectory.

At the final recorded stress of each trajectory the dropped plies separate completely,
so this observation exceeds every delamination threshold (L is set to a large sentinel).
Input : ../data/observations_measured.csv   (output of parse.py)
Output: ../data/observations_with_separation.csv (input of all analysis scripts)
"""
import pandas as pd
d = pd.read_csv('../data/observations_measured.csv')
t = d.sort_values('s').groupby(['mat', 'spec', 'side']).tail(1).copy()
t['L'] = 1e6     # separation = exceedance of every threshold
t['idx'] = 999   # sorts after the last measured point at the same stress
pd.concat([d, t], ignore_index=True).to_csv('../data/observations_with_separation.csv', index=False)
print(f'{len(d)} measured + {len(t)} separation observations')
