import csv, hashlib, itertools, json
from pathlib import Path
import numpy as np
root = Path.cwd()
manifest = Path('work/manifest.json').read_bytes()
splits = json.loads(manifest)
patients = {k:{str(r['patient']) for r in v} for k,v in splits.items()}
assert all(patients[a].isdisjoint(patients[b]) for a,b in itertools.combinations(('train','val','test'),2))
def rows(path):
    with open(path) as f: return list(csv.DictReader(f))
summary = {(r['method'],r['budget'],r['seed']):r for r in rows('results/summary.csv')}
checks = []
shared = None
for method,budget,seed in itertools.product(('uniform','edge','entropy'),(64,256),(17,29)):
    d = Path('runs') / f'{method}_{budget}_s{seed}'
    cfg = json.loads((d/'config.json').read_text())
    assert (cfg['method'],cfg['budget'],cfg['seed']) == (method,budget,seed)
    fixed = {k:v for k,v in cfg.items() if k not in ('method','budget','seed')}
    if shared is None: shared = fixed
    assert fixed == shared and cfg['manifest_sha256'] == hashlib.sha256(manifest).hexdigest()
    hist = rows(d/'history.csv')
    assert [int(r['epoch']) for r in hist] == list(range(1,51))
    assert all(np.isfinite(float(r[k])) for r in hist for k in ('train_loss','val_mean_iou','lr','seconds'))
    done = json.loads((d/'complete.json').read_text())
    scores = [float(r['val_mean_iou']) for r in hist]
    assert done['best_epoch'] == int(np.argmax(scores))+1
    assert all((d/n).stat().st_size > 0 for n in ('best.pt','last.pt'))
    for split in ('val','test'):
        refs = {str(r['id']):r for r in splits[split]}
        with np.load(d/f'{split}_predictions.npz',allow_pickle=False) as arr:
            ids, boxes = arr['ids'].astype(str).tolist(),arr['boxes'].astype(float)
        assert len(ids) == len(refs) == len(set(ids)) and set(ids)==set(refs)
        assert boxes.shape == (len(refs),15,4) and np.isfinite(boxes).all()
        gt = np.array([refs[i]['boxes'] for i in ids]); mask = np.array([refs[i]['mask'] for i in ids],bool)
        pc,ps,tc,ts = boxes[:,:,:2],boxes[:,:,2:],gt[:,:,:2],gt[:,:,2:]
        area = np.maximum(0,np.minimum(pc+ps/2,tc+ts/2)-np.maximum(pc-ps/2,tc-ts/2)).prod(-1)
        iou = area / np.maximum(1.e-12,ps.prod(-1)+ts.prod(-1)-area)
        out = [np.nanmean(np.where(mask,v,np.nan),axis=1).mean() for v in (iou,np.linalg.norm(pc-tc,axis=-1)/np.sqrt(2),iou>=0.5)]
        if split=='val': assert np.isclose(out[0],max(scores),atol=1.e-5)
        else:
            r = summary[method,str(budget),str(seed)]
            assert np.allclose(out,[float(r[k]) for k in ('mean_iou','center_error_diagonal','iou_ge_0_5')],atol=1.e-6)
    checks.append(done['best_epoch'])
print('Verified runs:',len(checks),'epochs:',len(checks)*50,'sets of predictions:',2*len(checks))
print('Split sizes:',{k:len(v) for k,v in splits.items()},'test patients:',len(patients['test']),'test joints:',int(mask.sum()))
print('Best epochs:',checks,'batch size:',shared['batch_size'],'learning rate:',shared['lr'])
from PIL import Image
jointrows = rows('results/joint_details.csv')
alloc = rows('results/allocation.csv')
times = rows('results/latency_trials.csv')
medians = rows('results/latency.csv')
conditions = list(itertools.product(('uniform','edge','entropy'),('64','256')))
timed_ids = None
expected = {(str(r['id']),j) for r in splits['test'] for j,v in zip(shared['joints'],r['mask']) if v}
for method,b in conditions:
    detail = [r for r in jointrows if r['method']==method and r['budget']==b]
    assert len(detail)==len(expected) and {(r['hand'],r['joint']) for r in detail}==expected
    for region in ('finger','wrist'):
        s = [float(r['leaf_side_px']) for r in detail if r['region']==region]
        row = next(r for r in alloc if (r['method'],r['budget'],r['region'])==(method,b,region))
        assert len(s)==int(row['joints']) and np.isclose(np.mean(s),float(row['mean_leaf_side_px'])) and np.median(s)==float(row['median_leaf_side_px'])
    trials = [r for r in times if (r['method'],r['budget'])==(method,b)]
    ids = {(r['hand'],r['repeat']) for r in trials}
    assert len(trials)==len(ids)==60 and len({i for i,j in ids})==20
    if timed_ids is None: timed_ids=ids
    assert timed_ids==ids
    row = next(r for r in medians if (r['method'],r['budget'])==(method,b))
    for k in ('tokenize_ms','forward_ms','bmp_to_canvas_ms','bmp_to_cpu_boxes_ms'):
        vals = [float(r[k]) for r in trials]
        assert min(vals)>0 and np.isclose(float(row['median_'+k]),np.median(vals))
with Image.open('results/examples.png') as im:
    shape = im.size; im.verify()
print('Verified joint-condition records:',len(jointrows),'latency trials:',len(times),'example panel dimensions:',shape)
