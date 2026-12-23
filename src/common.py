import argparse
import json
from pathlib import Path
import yaml

def config():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/qlora.yaml')
    p.add_argument('--hub-id', default=None)
    a = p.parse_args()
    c = yaml.safe_load(Path(a.config).read_text())
    c['hub_id'] = a.hub_id
    return c

def save(c, name, value):
    p = Path(c['output']) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2))
