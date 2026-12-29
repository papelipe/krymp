"""Leave-one-out and cumulative ablations on the 8 tuning images, 6 quality points each. BD-rate vs libjpeg-turbo."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tune import *
FLATQM = dict(QM_A=0, QM_AQ=0, QM_CA=0, QM_S=0)
LOO = {'full codec': {}, 'no rectangular blocks': dict(NO_RECT=1), 'max block 16x16': dict(MAXBS=16), 'fixed 8x8 blocks': dict(MAXBS=8, MINBS=8, NO_RECT=1), 'no directional prediction (DC/planar only)': dict(NO_ANG=1),
 'DC-only prediction': dict(NO_PRED=1), 'no DST transforms': dict(NO_ADST=1), 'no chroma-from-luma': dict(NO_CFL=1), 'no RDO quantisation': dict(NO_RDOQ=1), 'no context mixing (single context)': dict(NO_MIX=1),
 'no trained priors': dict(NO_PRIOR=1), 'no adaptive quantisation': dict(AQ=0), 'near-flat quant matrix': FLATQM, 'no deblocking': dict(NO_DB=1), 'with directional post filter (tried, not used)': dict(NO_CDEF=0)}
base = dict(MAXBS=8, MINBS=8, NO_RECT=1, NO_PRED=1, NO_ANG=1, NO_ADST=1, NO_CFL=1, NO_RDOQ=1, NO_DB=1, NO_PRIOR=1, NO_MIX=1, AQ=0, **FLATQM)
STEPS = [('8x8 DCT, DC prediction, adaptive arithmetic coding', []), ('+ variable blocks 4 to 64, rectangular', ['MAXBS', 'MINBS', 'NO_RECT']), ('+ directional and planar prediction', ['NO_PRED', 'NO_ANG']), ('+ DST transforms and chroma-from-luma', ['NO_ADST', 'NO_CFL']),
 ('+ RDO quantisation', ['NO_RDOQ']), ('+ context mixing and trained priors', ['NO_PRIOR', 'NO_MIX']), ('+ deblocking', ['NO_DB']), ('+ quant matrix and adaptive quantisation (full)', ['AQ'] + list(FLATQM))]
out = dict(images=TUNE, qs=QS, leave_one_out=[], cumulative=[])
for k, v in LOO.items(): s = summary(evaluate(v)); s = {a: round(float(b), 2) for a, b in s.items()}; out['leave_one_out'].append(dict(name=k, **s)); print(k, s, flush=True)
for k, rm in STEPS:
    for r in rm: base.pop(r)
    s = summary(evaluate(base)); s = {a: round(float(b), 2) for a, b in s.items()}; out['cumulative'].append(dict(name=k, **s)); print(k, s, flush=True)
json.dump(out, open(B + '/results/ablation.json', 'w'), indent=1)
