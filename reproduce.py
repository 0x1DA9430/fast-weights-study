"""Read the recorded outcomes, recompute statistics in a disposable copy."""
from pathlib import Path
import sys, tempfile, shutil,subprocess,hashlib,os,csv,math
root=Path(__file__).resolve().parent
jobs={
'.':['extra.py --final'],
'transfer':['diagnose.py --final','audit.py --final'],
'transfer/factorial':['analysis.py --final'],
'transfer/context_exp':['analysis.py --final'],
'transfer/window_exp':['explore.py --final','verify.py'],
'transfer/six_info':['analysis.py --final','probes.py --final','verify.py'],
'transfer/matrix_exp':['analysis.py --final','extra.py --final','verify.py'],
'transfer/rule_switch':['score_rules.py --final','audit_rules.py'],
'transfer/shape_holdout':['shape_score.py --final','diagnostics.py','shape_audit.py'],
'transfer/four_final':['four_score.py --final','diagnostics.py','four_audit.py'],
'transfer/matrix_exp/source_final':['score.py'],
'../../review':['fw-review.py']}
if not __debug__:raise SystemExit('Run without -O')
with tempfile.TemporaryDirectory() as tmp:
 out=Path(tmp)/'archive'
 # Start without the archived result tables so a skipped analysis cannot pass.
 expected=set()
 for name in ['projects','outputs','review']:
  expected.update(p.relative_to(root) for p in (root/name).rglob('*.csv'))
  shutil.copytree(root/name,out/name,ignore=shutil.ignore_patterns('*.csv'))
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
 for folder,commands in jobs.items():
  for cmd in commands:
   print(folder,cmd,flush=True)
   subprocess.run([sys.executable,*cmd.split()],cwd=out/'projects/cls7b'/folder,env=env,check=True,stdout=subprocess.DEVNULL)
 def read(p):
  with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.reader(f))
 def equal(a,b):
  if a==b:return True
  try:return math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-9)
  except ValueError:return False
 tables=sorted(out.rglob('*.csv'))
 actual={p.relative_to(out) for p in tables}
 assert expected and actual==expected, (sorted(expected-actual),sorted(actual-expected))
 for f in tables:
  rel=f.relative_to(out)
  if f.read_bytes()==(root/rel).read_bytes():continue
  for i,(a,b) in enumerate(zip(read(f),read(root/rel),strict=True)):
   assert len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b)),(rel,i)
 print('Regenerated and checked',len(tables),'CSV tables')
