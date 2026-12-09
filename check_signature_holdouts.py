"""Compare frozen certificates to independent Fourier reconstructions, post hoc."""
import json
from fractions import Fraction as F
from pathlib import Path
from certify_odd_prime import digest, save

out=Path('results_odd_prime')
first=json.loads((out/'first_state_signature.json').read_text())
reference=json.loads(Path('results/operator_prime_signatures.json').read_text())['states']
for n in (14,18):
    if not (out/f'fourier_{n}.json').is_file():
        raise FileNotFoundError(f'Run odd_prime_fourier_holdout.py for {n} modes first')
rows=[]
for row in first:
    p=row['prime']
    lo,hi=map(F,row['interval'])
    estimates=[F(json.loads((out/f'fourier_{n}.json').read_text())['coefficients'][str(p)]) for n in (14,18)]
    assert all(lo<=a<=hi for a in estimates)
    second_file=Path(f'results_second_state/local_prime_{p}.json')
    a,b=map(F,json.loads(second_file.read_text())['interval'])
    previous=next(v['coefficient'] for v in reference[1]['primes'] if v['prime']==p)
    assert a<=F(previous)<=b
    rows.append(dict(prime=p,first_new_fourier_runs_inside=True,first_run_difference=float(abs(estimates[0]-estimates[1])),
                    first_old_inside=row['old_estimate_inside'],second_old_estimate=previous,
                    second_old_inside=True,second_local_hash=digest(second_file)))
save(out/'posthoc_checks.json',dict(rows=rows,first_arithmetic_hash=digest(out/'first_state_signature.json'),
                                   fourier_hashes=[digest(out/f'fourier_{n}.json') for n in (14,18)]))
print(json.dumps(rows,indent=2))
