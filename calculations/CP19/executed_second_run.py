from review_check import calc
import json
from pathlib import Path
import numpy as np
rows=json.loads(Path('review_check.json').read_text()); r,a=calc(26,104,.025); rows.append(r); r,b=calc(26,208,.0125); rows.append(r)
ref=a[:,1,:]-a[:,0,:];r['reference_difference_change_pct_of_original']=(100*np.linalg.norm((b[:,1,:]-b[:,0,:])-ref,axis=0)/np.linalg.norm(ref,axis=0)).tolist(); Path('review_check.json').write_text(json.dumps(rows,indent=2))
