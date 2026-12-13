from pathlib import Path
import json, sys, subprocess
base=Path(__file__).resolve().parent
names=['model_cp21','sweep','targeted','tolerance_fit','diagnostic','summarize']
code='''# ASTRO-PIX CP22: standalone reproduction (Python 3.8+; NumPy, SciPy, Matplotlib).
# The six executed scripts are embedded verbatim. No network, files, or proprietary tools required.
# All results are synthetic. This is a bounded numerical validation, not an optical experiment.
from pathlib import Path
import sys, types, shutil, zipfile, json, contextlib, io
import numpy as np
'''
code+='SOURCES = '+repr({n:(base/(n+'.py')).read_text() for n in names})+'\n'
code+='''modules={}
for name,source in SOURCES.items():
    module=types.ModuleType(name)
    module.__file__=name+'.py'
    sys.modules[name]=module
    exec(compile(source,name+'.py','exec'),module.__dict__)
    modules[name]=module
# Small exact null check, before the complete run.
M=modules['sweep'].Model(6,64,.04,params=modules['sweep'].original[:1])
B,C,T,_,_=M.eval((0.,.97,.24,.065),[.5])
assert np.max(np.abs(T[0]-B))<1e-12 and np.max(np.abs(C-B))<1e-12
# Full calculation (the cell can be rerun). Existing output is preserved outside this folder.
out=Path.cwd()/'ASTRO_PIX_CP22_reproduction'/'CP22_results'
out.mkdir(parents=True,exist_ok=True)
modules['sweep'].sweep(out)
orig=out/'sweep.csv'; tmp=out/'sweep_original.csv'; shutil.copyfile(orig,tmp)
try:
    modules['targeted'].targeted(out); shutil.copyfile(orig,out/'targeted.csv')
finally:
    shutil.copyfile(tmp,orig); tmp.unlink()
modules['tolerance_fit'].tolerance(out)
modules['tolerance_fit'].noisy(out)
modules['diagnostic'].diagnostic(out)
modules['summarize'].summarize(out)
archive=out.parent/'ASTRO_PIX_CP22_results.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for p in sorted(out.rglob('*')):
        if p.is_file(): z.write(p,p.relative_to(out.parent))
print('Created:',archive.resolve())
'''
nb={'cells':[{'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':code.splitlines(keepends=True)}],'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.8+'}},'nbformat':4,'nbformat_minor':4}
(base/'ASTRO_PIX_CP22_reproduction.ipynb').write_text(json.dumps(nb,indent=1))
compile(code,'CP22_notebook','exec')
# Execute the actual notebook initialization and null check, without duplicating the completed full runs.
namespace={};exec(compile(code.split('# Full calculation')[0],'CP22_notebook_smoke','exec'),namespace)
print('Notebook compiled; module imports and exact null check passed. Full notebook not independently run.')
