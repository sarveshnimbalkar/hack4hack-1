"""Bundle the project code and historical summaries for the team."""
from pathlib import Path
import zipfile
root=Path(__file__).resolve().parents[1]
out=root/'releases/dark_fleet_round2_team_code.zip';out.parent.mkdir(exist_ok=True)
files=[]
for name in ['README.md','AGENTS.md','requirements.txt','requirements.lock.txt','.gitignore','.gitattributes']:
    files.append(root/name)
for folder in ['src','scripts','tests','docs']:
    files += [p for p in (root/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in {'.py','.md'}]
files += sorted((root/'reports').glob('*.json'))
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(set(files)):z.write(p,p.relative_to(root).as_posix())
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    assert not any(n.startswith(('data/','models/')) for n in z.namelist())
print('Portable bundle:',out,'files:',len(files),'bytes:',out.stat().st_size)
