"""One sequential local pipeline, intentionally contains no upload or Git push."""
from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parents[1]
steps=[['src/features.py'],['src/track_context.py'],['src/encounters.py','--output','data/processed'],['src/temporal.py'],['scripts/audit_data.py'],['src/train.py','--name','team_full_v1','--context','--encounters','--temporal','--trees','400','--threads','2'],['scripts/validate_submission.py','submissions/team_full_v1.csv']]
for step in steps:
    print('Running:', ' '.join(step),flush=True)
    subprocess.run([sys.executable,*step],cwd=root,check=True)
