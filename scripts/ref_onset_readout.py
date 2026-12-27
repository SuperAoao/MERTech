"""Frame-wise readout and vote with predicted vs reference onsets, MERT, last epoch, test, from note_cache (RESULTS 4.21, point 6).
    python scripts/ref_onset_readout.py <tag> <run dir>     prints one JSON line: per-class [tp, ref, est] per setting
"""
import sys,json,numpy as np
sys.path[:0]=['scripts','function']
import bootstrap_note_vs_vote as B, note_decode_exp as nd, metrics_ipt
from bootstrap_readout import f1s
from analyze_note_voting import vote,onset_starts
tag,run=sys.argv[1:]; ch=nd.load_cache(run,'last_model','test'); n=list(metrics_ipt.IPT_NAMES)
sub=[n.index(c) for c in (nd.HUQIN_MA7 if 'Normal' in n else [x for x in n if x!='tremolo'])]
r={k:0 for k in ('frame_pred','frame_ref','vote_pred','vote_ref')}
for b in ch:
    p=b['ipt'].astype(np.float32)
    for o,on in (('pred',b['onset'].astype(np.float32)),('ref',b['y_on'].astype(np.float32))):
        r['frame_'+o]=r['frame_'+o]+B.chunk_counts(p,b['y'],on,b['y_on'])
        r['vote_'+o]=r['vote_'+o]+B.chunk_counts(vote(p,onset_starts(on,.5),'onset_only',.5),b['y'],on,b['y_on'])
print(json.dumps({'tag':tag,'c':{k:v.tolist() for k,v in r.items()},'sub':sub}))
