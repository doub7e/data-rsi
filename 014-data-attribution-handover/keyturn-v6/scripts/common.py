from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import uuid

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / 'configs/protocol.json').read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def put(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    draft.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    os.replace(draft, path)


def get(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run_path(name):
    return ROOT / 'runs' / name


def state(name, phase, stage, **kwargs):
    put(run_path(name) / 'state.json', {'state': phase, 'stage': stage, 'updated_at': now(), **kwargs})


def progress(name, done, total, stage, **kwargs):
    put(run_path(name) / 'progress.json', {'done': done, 'total': total, 'stage': stage, 'updated_at': now(), **kwargs})
