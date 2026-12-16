"""Reproduce and compare, preserving the archived flight."""
import platform,sys,hashlib,json,shutil,tempfile,subprocess,csv,math,os
from pathlib import Path
here=Path(__file__).resolve().parent
work=Path(tempfile.mkdtemp(prefix='astronaut-replay-'))
print('Replay directory',work,flush=True)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1')
manifest=json.loads((here/'astronaut_sha256.json').read_text())
for file,expected in manifest.items():
    src=here/file
    if hashlib.sha256(src.read_bytes()).hexdigest()!=expected: raise ValueError(file)
    if file.startswith('results_astronaut/'): continue
    (work/file).parent.mkdir(exist_ok=True,parents=True)
    shutil.copy2(src,work/file)
for file in ('astronaut.py','astronaut_interior.py','astronaut_figures.py'):
    subprocess.run([sys.executable,file],cwd=work,env=env,check=True)
if shutil.which('node'):
    subprocess.run(['node','astronaut_ui_test.js'],cwd=work,env=env,check=True)
count=0
def check(a,b,where,tol):
    global count
    try: x,y=float(a),float(b)
    except ValueError:
        if a!=b: raise ValueError((a,b,where))
        return
    if not (math.isfinite(y) and math.isclose(x,y,rel_tol=tol,abs_tol=tol)): raise ValueError((a,b,where))
    count+=1
for file in sorted(manifest):
    if not (file.startswith('results_astronaut/') and file.endswith('.csv')):continue
    base=list(csv.DictReader((here/file).read_text().splitlines()))
    actual=list(csv.DictReader((work/file).read_text().splitlines()))
    if len(base)!=len(actual):raise ValueError(file)
    for i,(a,b) in enumerate(zip(base,actual)):
        if a.keys()!=b.keys():raise ValueError(file)
        for k in a:
            tol=2e-6 if 'T_' in k else 1e-9
            if file.endswith('interior.csv'):tol=1e-7
            if file.endswith('crossings.csv') and k!='particle':
                # A sample exactly on the horizon may round to either side.
                if abs(float(a[k])-float(b[k]))>.0011:raise ValueError((file,k,a[k],b[k]))
                continue
            check(a[k],b[k],(file,i,k),tol)
d=json.loads((work/'results_astronaut/checks.json').read_text())
for c in d['group']:
    if max(c['norm_error'],c['max_invariant_drift'],c['center_vr_error'])>1e-8:raise ValueError(c)
print('Matched',count,'numeric CSV fields within tolerances.')
print(platform.platform(),sys.version,'NumPy',d['numpy'],'SciPy',d['scipy'])
print('New results',work/'results_astronaut')

