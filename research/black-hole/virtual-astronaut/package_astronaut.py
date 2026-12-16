"""Create the replay archive and a checksum alongside it."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
import json
root=Path(__file__).resolve().parent
names="""astronaut.py astronaut_metric.py astronaut_interior.py astronaut_figures.py
astronaut_template.html astronaut_ui_test.js black_hole_interior.py
astronaut_protocol.txt astronaut_log.txt astronaut_plan.txt astronaut_start.md
package_astronaut.py replay_astronaut.py results_gravity_transfer/positive.json
results_gravity_transfer/P/predictions.json results_gravity_transfer/measurements.csv""".split()
names+=sorted(str(f.relative_to(root)) for f in (root/'results_astronaut').iterdir()
              if f.is_file() and f.suffix in ('.csv','.json','.html','.png'))
hashes={name:sha256((root/name).read_bytes()).hexdigest() for name in names}
(root/'astronaut_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
dest=root/'output/virtual-astronaut.zip'
dest.parent.mkdir(exist_ok=True)
with ZipFile(dest,'w',compression=ZIP_DEFLATED,compresslevel=8) as f:
    for name in names+['astronaut_sha256.json']:
        f.write(root/name,'virtual-astronaut/'+name)
dest.with_suffix('.zip.sha256').write_text(sha256(dest.read_bytes()).hexdigest()+'  '+dest.name+'\n')
print(dest,len(names),'hashed files')

