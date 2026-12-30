"""Stage 6: hypothesis 3 (cumulant/fragment form) on the fragment test."""
import argparse
import json
import os
import time

import cumulant as CU


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ns', type=int, default=1024)
    ap.add_argument('--xcs', default='lc_blyp,pbe')
    ap.add_argument('--seeds', default='1,2')
    ap.add_argument('--modes', default='local')
    ap.add_argument('--out', default='results/task2')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    recs = []
    for xc in args.xcs.split(','):
        for mode in args.modes.split(','):
            for seed in [int(s) for s in args.seeds.split(',')]:
                t = time.time()
                r = CU.run_fragment_test(xc, seed, args.ns, mode)
                r['seconds'] = time.time() - t
                recs.append(r)
                print(f"{xc} {mode} seed {seed} N={args.ns}: frags {r['frags']} | "
                      f"E(AB)-2E(A) {r['dE_ground']:+.4f} (same-seed {r['dE_ground_same']:+.2e}) eV | "
                      f"exc alone {r['exc_one']:.3f} pair {r['exc_two']:.3f} diff {r['dexc']:+.4f} eV | "
                      f"frag rms {r['fragment_rms']} assembled rms {r['assembled_rms']:.3f} | "
                      f"{time.time()-t:.0f}s", flush=True)
    with open(os.path.join(args.out, f'task2_h3_{args.ns}{args.tag}.json'), 'w') as f:
        json.dump(recs, f, indent=1)


if __name__ == '__main__':
    main()
