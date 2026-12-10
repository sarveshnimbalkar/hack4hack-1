"""Finish local comparisons and checked CSVs; contains no upload or Git push.

Waits for the separately running control reconstruction and target cache job.
Runs at most three model CPU threads in total. Progress is saved in .runtime.
"""
from pathlib import Path
import subprocess,sys,time,json
import pyarrow as pa
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[1]
CONTROL='v018_recovered_v010'
state={'status':'waiting_for_control','jobs':{},'candidates':[]}
runtime=ROOT/'.runtime';runtime.mkdir(exist_ok=True)

def save():
    tmp=runtime/'local_finish_queue.tmp'
    tmp.write_text(json.dumps(state,indent=2));tmp.replace(runtime/'local_finish_queue.json')

def launch(key,args):
    log=(ROOT/'reports'/f'{key}.log').open('w')
    command=[sys.executable,*args]
    p=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    state['jobs'][key]={'pid':p.pid,'command':command,'log':f'reports/{key}.log'};save()
    return p

def wait(p,key):
    while p.poll() is None:time.sleep(5)
    state['jobs'][key]['exit_code']=p.returncode;save()
    if p.returncode:raise RuntimeError(f'{key} failed; inspect its saved log')

def validate_csv(name):
    subprocess.run([sys.executable,'scripts/validate_submission.py',f'submissions/{name}.csv'],cwd=ROOT,check=True)
    state['candidates'].append(f'submissions/{name}.csv');save()

def main():
    save()
    summary=ROOT/'reports/grouped'/CONTROL/'summary.json'
    while not summary.exists():time.sleep(10)
    check=launch('physical_gps_audit',['scripts/audit_physical_decoder.py','--name','v019_physical_gps'])
    wait(check,'physical_gps_audit')
    comparison=launch('conditional_burst_validation',['scripts/validate_reporting_candidate.py','--threads','2'])
    required=['test_silence_physics','unlabelled_silence_physics','test_side_context_v2',
              'unlabelled_side_context_v2','encounters_sync_target','swaps_target']
    state['status']='waiting_for_target_caches';save()
    while True:
        try:
            for name in required:pq.ParquetFile(ROOT/'data/processed'/f'{name}.parquet').metadata
            break
        except (FileNotFoundError,OSError,pa.ArrowInvalid):time.sleep(10)
    full_name=CONTROL+'_full'
    full=launch('reconstructed_control_full',['scripts/recover_v010.py','--name',CONTROL,'--stage','full','--threads','1',
              '--candidate-name',full_name])
    state['status']='fitting_candidates';save()
    wait(full,'reconstructed_control_full');validate_csv(full_name)
    physical=json.loads((ROOT/'reports/grouped/v019_physical_gps/summary.json').read_text())
    if physical['promoted']:
        p=launch('physical_gps_export',['scripts/audit_physical_decoder.py','--name','v019_physical_gps',
            '--stage','export','--candidate-name','v019_physical_gps','--control-candidate',full_name])
        wait(p,'physical_gps_export');validate_csv('v019_physical_gps')
    wait(comparison,'conditional_burst_validation')
    report=json.loads((ROOT/'reports/grouped/v019_conditional_burst/summary.json').read_text())
    if report['promotion_passed']:
        p=launch('conditional_burst_export',['scripts/validate_reporting_candidate.py','--full','--threads','2'])
        wait(p,'conditional_burst_export');validate_csv('v019_conditional_burst')
    state['status']='complete';save()
    print(json.dumps(state,indent=2),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        state.update(status='failed',error=str(exc));save();raise
