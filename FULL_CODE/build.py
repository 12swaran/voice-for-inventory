from pathlib import Path
import argparse
from voice.backend import build
p = argparse.ArgumentParser()
p.add_argument('--data', default='data')
p.add_argument('--out', default='FULL_CODE/artifacts')
p.add_argument('--no-submission', action='store_true', help='Do not overwrite submission/ files')
a = p.parse_args()
print(build(a.data, a.out, write_submission=not a.no_submission))
