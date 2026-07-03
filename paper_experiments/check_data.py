from __future__ import annotations

from pathlib import Path



REQUIRED = [

    ("camelyon17", Path("data/camelyon17_train_to_test/downstream")),

    ("visda2017",  Path("data/visda2017_train_to_validation/downstream")),

    ("terra",      Path("data/terra_cct20_loc38_43_to_46_100_r50avgpool2048_fullcov/downstream")),

]



def main() -> None:

    ok = True

    for name, p in REQUIRED:

        if not p.exists():

            print(f"[MISSING] {name}: {p}")

            ok = False

            continue

        packs = sorted(p.glob("pack_seed*.npz")) + sorted(p.glob("pack_seed*_closedset_eval.npz"))

        if not packs:

            print(f"[MISSING] {name}: no pack_seed*.npz under {p}")

            ok = False

        else:

            print(f"[OK] {name}: {p} ({len(packs)} pack files)")

    raise SystemExit(0 if ok else 1)



if __name__ == "__main__":

    main()
