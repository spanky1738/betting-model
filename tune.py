import sys, itertools, json, numpy as np, load, model
sport=sys.argv[1]; d=load.load(sport)
seasons=sorted(d.dropna(subset=['hs']).season.unique())
train_last=seasons[-4]  # tune on the 3 seasons before the held-out test seasons
grid={'NFL':([120,200,320],[2,4,8]),'NCAAF':([90,150,250],[1,2,5]),'NBA':([45,90,150],[4,8,16]),
      'NCAAB':([45,70,110],[2,4,8]),'NHL':([90,180,300],[15,30,60]),'MLB':([90,180,300],[30,60,120])}[sport]
best=None
for hl,a in itertools.product(*grid):
    prm=dict(model.PARAMS[sport],half_life=hl,alpha=a)
    p=model.walk_forward(d[d.season<=train_last], train_last-2, **prm).dropna(subset=['hs'])
    mae=(p.p_margin-(p.hs-p.as_)).abs().mean(); maet=(p.p_total-(p.hs+p.as_)).abs().mean()
    score=mae+0.5*maet
    if best is None or score<best[0]: best=(score,hl,a,mae,maet)
print(json.dumps(dict(sport=sport,half_life=best[1],alpha=best[2],mae_margin=round(best[3],3),mae_total=round(best[4],3))))
