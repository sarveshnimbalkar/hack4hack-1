from pathlib import Path
import sys,hashlib,pandas as pd
root=Path(__file__).resolve().parents[1]
path=Path(sys.argv[1]);s=pd.read_csv(path)
sample=pd.read_csv(root/'data/raw/sample_submission.csv')
labels=set(pd.read_csv(root/'data/raw/train_labels.csv').label)
assert list(s.columns)==['id','label'],'Columns must be id,label'
assert len(s)==15000 and s.id.is_unique,'Must contain 15000 unique IDs'
assert set(s.id)==set(sample.id),'Test IDs mismatch'
assert s.label.notna().all() and set(s.label)<=labels,'Invalid label'
print('VALID:',len(s),'rows; all test IDs; legal labels')
print('SHA256:',hashlib.sha256(path.read_bytes()).hexdigest())
print(s.label.value_counts().to_string())
