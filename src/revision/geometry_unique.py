"""Choose one near-time geometry record per platform and native footprint.

Selection happens before reading AOD or QA. This suppresses overlap of coarse
geometry footprints, not an assertion of exact pixel acquisition/orbit identity.
"""
from __future__ import annotations
import numpy as np


def geometry_unique(geometry,view_cosine,stamps,maximum_minutes=30):
    geometry=np.asarray(geometry,bool);view_cosine=np.asarray(view_cosine,float)
    if geometry.ndim!=3 or geometry.shape!=view_cosine.shape or len(stamps)!=len(geometry):
        raise ValueError('Matching orbit x geometry grids and timestamps required')
    if maximum_minutes<0 or not np.isfinite(view_cosine[geometry]).all():
        raise ValueError('Finite geometry scores and nonnegative time threshold required')
    result=np.zeros_like(geometry);groups=[]
    for platform in sorted({s[1] for s in stamps}):
        indices=sorted((i for i,s in enumerate(stamps) if s[1]==platform),key=lambda i:(stamps[i][0],stamps[i][2],i))
        components=[]
        for i in indices:
            if not components or (stamps[i][0]-stamps[components[-1][-1]][0]).total_seconds()>maximum_minutes*60:
                components.append([i])
            else:components[-1].append(i)
        for group in components:
            span=(stamps[group[-1]][0]-stamps[group[0]][0]).total_seconds()/60
            # Refuse chains spanning the limit; do not hide overlaps across an
            # arbitrary grouping boundary or silently combine longer intervals.
            if span>maximum_minutes:
                raise ValueError(f'Near-time chain spans {span} min beyond {maximum_minutes} min')
            scores=np.where(geometry[group],view_cosine[group],-np.inf)
            winner=np.argmax(scores,axis=0);present=np.any(geometry[group],axis=0)
            for offset,i in enumerate(group):result[i]=present&(winner==offset)
            groups.append({'platform':platform,'indices':group,'span_minutes':span})
    if np.any(result&~geometry):raise AssertionError('Selected absent geometry')
    return result,groups
