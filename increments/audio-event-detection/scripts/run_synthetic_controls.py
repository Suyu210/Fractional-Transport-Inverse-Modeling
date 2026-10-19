"""Positive/negative controls for the history-availability measurement pipeline."""
from pathlib import Path
import json, sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_context_pilot as pilot
import numpy as np
folds=json.loads((ROOT/'data/metadata/splits.json').read_text(encoding='utf-8'))['folds']
classes=json.loads((ROOT/'data/metadata/classes.json').read_text(encoding='utf-8'))['evaluation_labels']
ids=sorted(set(folds['1']['train']+folds['1']['val']+folds['1']['test']))
results={}
for kind in ['memoryless','past_30s']:
    records={}; rng=np.random.default_rng(20261012)
    for name in ids:
        x=rng.normal(0,0.25,(150,48))
        feats={h:pilot.context_features(x,h) for h in pilot.CONTEXTS}
        signal=x[30:,:len(classes)] if kind=='memoryless' else feats[30][:,48:48+len(classes)]*np.sqrt(30)
        y=np.clip(0.5+0.3*signal+rng.normal(0,.01,signal.shape),0,1)
        records[name]={'features':feats,'y':y,'mask':np.ones(y.shape,dtype=bool),'scene':pilot.scene_of(name),'end_times':np.arange(31,151)}
    metrics,_,_,_=pilot.run_pilot(records,folds,classes)
    results[kind]={'aggregate':metrics['aggregate'],'gate':metrics['gate']}
    print(kind,metrics['gate']['passed'],metrics['gate']['relative_brier_improvement'],flush=True)
assert results['past_30s']['gate']['passed'], 'Positive history control failed'
assert not results['memoryless']['gate']['passed'], 'Negative history control falsely passed'
results['interpretation']='Synthetic validation of the context probe only; not acoustic data or evidence of fractional superiority. Both controls use exactly the same model-selection and scoring code as the real pilot.'
(ROOT/'reports/synthetic_controls.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
