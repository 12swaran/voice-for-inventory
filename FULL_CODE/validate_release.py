"""Run reproducible release checks without starting the website or modifying algorithms."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent.parent

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--skip-slow',action='store_true',help='Skip offline/leakage/disguise checks already recorded in a full run')
    args=parser.parse_args();out=ROOT/'FULL_CODE/artifacts';out.mkdir(parents=True,exist_ok=True)
    checks=[('tests',[sys.executable,'-m','pytest',str(ROOT/'FULL_CODE/tests'),'-q'])]
    if not args.skip_slow:
        checks += [('offline',[sys.executable,'FULL_CODE/tests/test_engine_offline.py']),('leakage',[sys.executable,'FULL_CODE/tests/test_detector_leakage.py','--quick']),('reproducibility',[sys.executable,'FULL_CODE/verify.py'])]
    checks += [('official_evaluator',[sys.executable,'FULL_CODE/evaluate.py','--submission','submission/R5_predictions.csv','--truth','data/feedback_labels_train.csv','--feedback','data/feedback.csv','--stores','data/store_master.csv','--flags','submission/R5_emerging_flags.csv','--incidents','data/emerging_incidents_train.csv','--out','FULL_CODE/artifacts/score.json'])]
    summary={'mode':'quick' if args.skip_slow else 'full','checks':{},'submission_sha256':{}}
    for name,cmd in checks:
        start=time.perf_counter();r=subprocess.run(cmd,cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (out/f'release_{name}.log').write_text(r.stdout)
        summary['checks'][name]={'passed':r.returncode==0,'seconds':round(time.perf_counter()-start,3)}
        print(name,summary['checks'][name],flush=True)
        if r.returncode:
            print(r.stdout[-6000:]);(out/'release_validation.json').write_text(json.dumps(summary,indent=2));return r.returncode
    for p in sorted((ROOT/'submission').glob('*')):
        if p.is_file():summary['submission_sha256'][p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    reports=out/'reports';summary['reports']={'html':len(list(reports.glob('*.html'))),'pdf':len(list(reports.glob('*.pdf')))}
    if summary['reports']!={'html':156,'pdf':156}:raise RuntimeError('Expected 156 HTML and PDF briefs (26 weeks x 5 regions + chain-wide)')
    (out/'release_validation.json').write_text(json.dumps(summary,indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
