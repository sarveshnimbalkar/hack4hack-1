"""Record a submission the USER already uploaded. This script makes no network calls."""
from pathlib import Path
import argparse,csv,hashlib,subprocess,sys
from datetime import datetime
from zoneinfo import ZoneInfo
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('file',type=Path);p.add_argument('--score',type=float,required=True)
p.add_argument('--date',default=datetime.now(ZoneInfo('Asia/Kolkata')).date().isoformat())
p.add_argument('--notes',default='');args=p.parse_args()
if not 0<=args.score<=1:p.error('--score must be between 0 and 1')
subprocess.run([sys.executable,str(root/'scripts/validate_submission.py'),str(args.file.resolve())],check=True)
ledger=root/'SUBMISSION_LOG.csv'
with ledger.open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
slot=1+sum(r['date_ist']==args.date for r in rows)
row=dict(date_ist=args.date,slot=slot,filename=args.file.name,sha256=hashlib.sha256(args.file.read_bytes()).hexdigest(),public_macro_f1=args.score,notes=args.notes)
with ledger.open('a',newline='',encoding='utf-8') as f:csv.DictWriter(f,fieldnames=row).writerow(row)
print('Recorded an already-completed manual upload:',row)
