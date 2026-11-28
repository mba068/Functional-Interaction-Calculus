import vision,json
from pathlib import Path
p=Path(__file__).parent/'vision.json';rows=json.loads(p.read_text())
for s in (False,True):
 for seed in range(5100,5110):
  if any(x['seed']==seed and x['skew']==s for x in rows):continue
  rows.append(vision.run(seed,s));p.write_text(json.dumps(rows,indent=2));print(s,seed,flush=True)
