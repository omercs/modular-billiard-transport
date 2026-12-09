"""Check numerical acceptance criteria and construction/validation separation."""
import argparse
import hashlib
import json
from pathlib import Path
import math


def finite(obj):
    if isinstance(obj,dict): return all(finite(v) for v in obj.values())
    if isinstance(obj,list): return all(finite(v) for v in obj)
    if isinstance(obj,float): return math.isfinite(obj)
    return True


def main(output):
    out=Path(output)
    blob=(out/'constructed_states.json').read_bytes(); digest=hashlib.sha256(blob).hexdigest()
    construction=json.loads(blob)
    validation=json.loads((out/'validation.json').read_text())
    signatures=json.loads((out/'operator_prime_signatures.json').read_text())
    diagnostics=json.loads((out/'diagnostics.json').read_text())
    assert all(finite(x) for x in [construction,validation,signatures,diagnostics])
    assert validation['construction_sha256']==signatures['construction_sha256']==digest
    assert construction['source_sha256']==hashlib.sha256(Path('maass_experiment.py').read_bytes()).hexdigest()
    checks=[]
    assert len(construction['states'])==len(validation['states'])==len(signatures['states'])
    for s,v,h in zip(construction['states'],validation['states'],signatures['states']):
        tests={
            'normalization':s['coefficients'][0]==1,
            'training':s['score']<1e-6,
            'holdout_S':v['holdout_S']<1e-6,
            'holdout_pullback':v['holdout_pullback']<1e-6,
            'confirmation':v['final_confirmation']<1e-6,
            'independent_evaluator':v['mpmath_S']<1e-6 and v['mpmath_vs_quadrature']<1e-6,
            'parameter_stability':v['delta_r']<1e-7,
            'unimposed_hecke_relations':v['hecke_max_20']<1e-5,
            'pointwise_low_primes':max(p['residual_over_f_norm'] for p in v['pointwise_hecke'])<1e-6,
            'operator_signatures':max(p['holdout_residual'] for p in h['primes'])<1e-6,
            'independent_operator':h['mpmath_p37_holdout']<1e-6,
            'shift_control_rejected':v['r_shift_control']>.01,
            'shuffle_control_rejected':v['shuffled_prime_control']>.1,
            'random_controls_rejected':min(v['random_hecke_consistent_controls'])>.1,
        }
        assert all(tests.values()), (v['index'],tests)
        checks.append(dict(index=v['index'],checks=tests))
    result=dict(status='all numerical acceptance checks passed',
        qualification='Heuristic numerical criteria, not a rigorous spectral certificate.',
        construction_sha256=digest,states=checks)
    (out/'acceptance.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'All checks passed for {len(checks)} candidates and {sum(len(x["primes"]) for x in signatures["states"])} prime signatures.')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='results')
    main(ap.parse_args().output)
