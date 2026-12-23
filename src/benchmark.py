import json
from pathlib import Path
from .common import config,save

def main():
    c=config(); p=Path(c['output'])
    report={'training':json.loads((p/'training.json').read_text()),'evaluation':json.loads((p/'evaluation.json').read_text()),'adapter_bytes':sum(f.stat().st_size for f in (p/'adapter').rglob('*') if f.is_file())}
    save(c,'benchmark.json',report); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
