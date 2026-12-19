"""Accounting on saved screens only. No model updates or new trials."""
from pathlib import Path
import json
from statistics import mean

root = Path(__file__).parent / 'results'
for run in ('local1','local2'):
    for family,metric in [('features','life'),('stats','all_ticks')]:
        rows = [json.loads(p.read_text())['methods'] for p in
                sorted((root/run/'screen').glob(family+'_*json'))]
        assert len(rows)==6
        print(run,family)
        for key in ('ref','net'):
            print(key,mean(row[key][metric] for row in rows),
                  sum(row[key]['seconds'] for row in rows))
        print('within 10%',sum(row['net'][metric]<=1.1*row['ref'][metric] for row in rows))

# Persistent numeric arrays. Include initial template used by local reset.
n,k,h=32,12,7
for r in (8,11,32):
    pairs=r if r==n else r*(r+1)//2
    ref=n*n+n*r+2*n+r*r+h*(r+r*r+2)
    local=4*n*k+n+2*k+h*(r+pairs+2)
    # Dot products, trace products, field updates including squared norms,
    # and covariance products/updates. Full heads occupied. Excludes scalar
    # work, periodic inhibition/eigensolve, likelihoods and shared mean updates.
    baseline=2*n*n+n*r+r*r+2*r*r*(r<n)+2*h*r*r
    proposal=4*n*k+4*n*r*(r<n)+h*((r*r if r<n else r)+pairs)
    print('rank',r,'persistent bytes',ref*8,local*8,'dominant MAC',baseline,proposal)
