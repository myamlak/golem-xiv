"""Create a pickled dense screening context for butadiene/6-31G/full pi."""
import argparse
import os
import pickle
import time

import requant as RQ
from validate_screen import BUTADIENE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xc', default='lc_blyp')
    ap.add_argument('--cache', required=True)
    ap.add_argument('--level', type=int, default=1)
    args = ap.parse_args()
    if os.path.exists(args.cache):
        print('exists', args.cache, flush=True)
        return
    t = time.time()
    ctx = RQ.prepare(BUTADIENE, '6-31g', args.xc, 4, 4, level=args.level,
                     screen=True, mode='current', screen_store=True)
    tmp = args.cache + '.tmp'
    pickle.dump(ctx, open(tmp, 'wb'))
    os.replace(tmp, args.cache)
    print('saved', args.cache, 'in', time.time() - t, 's', flush=True)


if __name__ == '__main__':
    main()
