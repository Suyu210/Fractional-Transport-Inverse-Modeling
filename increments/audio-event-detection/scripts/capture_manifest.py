"""Capture source hashes and runtime for a new local reproduction."""
from pathlib import Path
import datetime, hashlib, json, platform, sys
ROOT=Path(__file__).resolve().parents[1]
paths=sorted([*ROOT.glob('src/*.py'),*ROOT.glob('scripts/*.py'),*ROOT.glob('tests/*.py'),*ROOT.glob('docs/*.md'),ROOT/'requirements.txt'])
files={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
import numpy, scipy, sklearn, matplotlib
record={'captured_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'python':sys.version,'platform':platform.platform(),'versions':{x.__name__:x.__version__ for x in [numpy,scipy,sklearn,matplotlib]},'sha256':files,'source_record':'https://zenodo.org/records/7244360','scope':'New local reproduction; the published experiment record is reports/experiment_provenance.json.'}
path=ROOT/'runs/run_manifest.json'
path.parent.mkdir(parents=True,exist_ok=True)
if path.exists():
    previous=json.loads(path.read_text(encoding='utf-8'))
    record['previous_manifest_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
path.write_text(json.dumps(record,indent=2),encoding='utf-8')
print('Recorded',len(files),'source files')
