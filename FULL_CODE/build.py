from pathlib import Path
import argparse
from voice.backend import build
p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--out',default='FULL_CODE/artifacts')
a=p.parse_args();print(build(a.data,a.out))
