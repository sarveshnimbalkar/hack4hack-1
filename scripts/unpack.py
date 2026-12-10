"""Safely unpack the user-provided competition archive."""
from pathlib import Path
import sys,zipfile
target=Path(__file__).resolve().parents[1]/'data/raw'
target.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(sys.argv[1]) as z:
    for item in z.infolist():
        dest=(target/item.filename).resolve()
        if not dest.is_relative_to(target.resolve()):raise ValueError('Unsafe archive path')
    z.extractall(target)
print('Extracted competition files')
