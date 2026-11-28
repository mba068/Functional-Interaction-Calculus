"""Restore original archive paths without modifying source files."""
import argparse, hashlib, json
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', default='reproduction')
args = parser.parse_args()
out = Path(args.output).resolve()
if out.exists():
    raise SystemExit(f'Output already exists: {out}')
records = json.loads((root / 'archive_notes/archive-map.json').read_text())
for record in records:
    data = (root / record['repository_path']).read_bytes()
    if len(data) != record['bytes'] or hashlib.sha256(data).hexdigest() != record['sha256']:
        raise SystemExit(f"Integrity check failed: {record['repository_path']}")
for record in records:
    target = out / record['original_path']
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((root / record['repository_path']).read_bytes())
print(f'Restored and verified {len(records)} original files in {out}')
