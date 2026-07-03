from __future__ import annotations

import argparse, subprocess, sys

from pathlib import Path



def main() -> None:

    ap = argparse.ArgumentParser()

    ap.add_argument("--device", default="cpu")

    ap.add_argument("--alignment-only", action="store_true")

    ap.add_argument("--covdrift-only", action="store_true")

    args = ap.parse_args()



    repo = Path(__file__).resolve().parent

    do_alignment = not args.covdrift_only

    do_covdrift = not args.alignment_only



    if do_alignment:

        subprocess.run([sys.executable, "run_alignment.py", "--device", args.device], cwd=str(repo), check=True)

    if do_covdrift:

        subprocess.run([sys.executable, "run_covdrift.py", "--device", args.device], cwd=str(repo), check=True)



if __name__ == "__main__":

    main()
