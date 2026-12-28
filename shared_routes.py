"""Optional multi-phrasing proposal pass. No commits or grading in this module."""
from time import perf_counter
import run
import numpy as np
import torch
from arms import dot_resolver as base, split
from floors.sparse import limits
from route_intervals import endpoints


def bottleneck(groups, routes, m, aim):
    """Choose one necessary screen. Keep every spelling of the hardest prompt."""
    def best(group):
        return max(min((m[t] for t in routes[i]), default=.4) for i in group)
    hard=min(groups,key=best)
    # If one path already meets every active constraint in every prompt,
    # there is no forced motion. The caller handles an already-correct state.
    return [routes[i] for i in hard] if best(hard)<aim else []


def propose(L, items, doc, aim=.045, cap=.08, trace_cache=None):
    """Up to ten paths per forward. Preserve independent rival and stop checks.

    Only the continuous single-cell finish uses the bottleneck screen. On a
    multi-step branch astra.partial still receives ALL constraints and paths.
    """
    if not items or not 0<aim<=.3 or not 0<cap<=.08:
        raise ValueError('invalid shared search')
    doc['resolver']=dict(mode='packed',projection='one necessary prompt, then all margins')
    t=perf_counter()
    groups,routes,facts=base._trace(L,items,doc,path_batch=10)
    doc['resolver']['trace_seconds']=perf_counter()-t
    if trace_cache is not None:
        trace_cache.append((groups,routes,facts))
    m=np.array([f[3] for f in facts])
    screen=bottleneck(groups,routes,m,aim)
    doc.update(aim=aim,cap=cap,blocks=[],total_sites=0)
    proposals=[]
    for b in range(L.nb):
        flat=L.dp(b).weight.detach().flatten()
        doc['total_sites']+=flat.numel()
        # Reaching the critical token on ONE of this prompt's routes is
        # necessary for any shared linear solution. A pass is insufficient.
        ids=base._reachable(facts,screen,b,aim,cap)
        sites=set()
        for ix in ids.split(2048):
            if not len(ix):
                continue
            r,c=ix//L.d_in,ix%L.d_in
            A=torch.stack([(g[b].index_select(1,r).double() *
                            x[b].index_select(1,c).double()).sum(0) for *_,g,x in facts]).numpy()
            w=flat[ix].double().numpy()
            lo,hi=limits(w,cap)
            js,ds=endpoints(A,m,groups,routes,w,lo,hi,aim)
            for j,d in zip(js,ds,strict=True):
                vals=m+A[:,j]*d
                margins=[min((float(vals[k]) for k in path),default=.4) for path in routes]
                leads=[max(margins[i] for i in group) for group in groups]
                if min(leads)<aim-1.e-7:
                    continue
                p=split.make_entry(L,b,int(ix[j]),w[j],d)
                sites.add(p['index'])
                proposals.append(dict(patch=p,worst=min(leads),predicted=leads,by_path=margins))
        doc['blocks'].append(dict(block=b,through_reach=len(ids),joint_sites=len(sites)))
    doc['joint_sites']=sum(e['joint_sites'] for e in doc['blocks'])
    doc['candidates']=sorted(proposals,key=lambda e:(-e['worst'],abs(e['patch']['delta']),
                                                   e['patch']['b'],e['patch']['index']))
    return doc['candidates']
