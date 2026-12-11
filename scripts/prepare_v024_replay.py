"""Adapt a local team handoff checkout for isolated replay with ID-checked probability archives."""
import argparse
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]


def prepare(handoff, dest):
    src = dest / "src"
    src.mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "data/raw").iterdir():
        if f.is_file() and not (dest / f.name).exists():
            (dest / f.name).symlink_to(f.resolve())
    shutil.copy2(ROOT / "scripts/v024_archive.py", src / "v024_archive.py")
    for f in (handoff / "src").glob("*.py"):
        code = f.read_text().replace('Path("/Users/devaansh28/Downloads/dark-fleet-round2")', "Path(__file__).resolve().parents[1]")
        if f.name.startswith("train_"):
            code = "import v024_archive\n" + code
            code = re.sub(r'np.savez_compressed\(\s*(PROBS_DIR / [^,]+),',
                          r'v024_archive.save(\1, v024_archive.manifest(tr, tr_thin, te, un, cv_folds, (tr_north, va_north), (tr_late, va_late), CLASSES),', code)
        if f.name == "build_v024.py":
            old = 'M = {n: dict(np.load(PROBS_DIR / f"{n}.npz")) for n in names}'
            if old not in code:
                raise ValueError("Unrecognized ensemble loader")
            code = code.replace(old, '''import v024_archive
    meta = v024_archive.manifest(tr, tr_thin, te, un, cv_folds, (tr_north, va_north), (tr_late, va_late), CLASSES)
    import json
    required = json.loads((DATA / "v024_manifest.json").read_text())["included_models_13"]
    if set(names) != set(required):
        raise ValueError(f"Incomplete or unexpected v024 members: {set(required) ^ set(names)}")
    M = {}
    for n in names:
        with np.load(PROBS_DIR / f"{n}.npz", allow_pickle=False) as archive:
            M[n] = v024_archive.aligned(archive, meta)''')
            # The historical northern/late blend used only the six v3 members.
            original = 'v3_idx = [i for i, n in enumerate(names) if len(pn[i]) == len(va_north) and len(pl_[i]) == len(va_late)]'
            if original not in code:
                raise ValueError("Unrecognized panel-member selection")
            code = code.replace(original, 'v3_idx = [i for i, n in enumerate(names) if n in json.loads((DATA / "v024_manifest.json").read_text())["v3_aligned_north_late_weights"]]')
        (src / f.name).write_text(code)
    shutil.copy2(handoff / "configs/v024_manifest.json", dest / "v024_manifest.json")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("handoff",type=Path)
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    prepare(args.handoff,args.destination.resolve())
