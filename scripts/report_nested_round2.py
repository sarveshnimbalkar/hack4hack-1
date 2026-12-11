"""Write the completed, fixed-gate comparison; never export a submission."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'reports/grouped/v049_strict_nested_rebuild'


def main(work=WORK):
    tag = work.name.split('_', 1)[0]
    result = json.loads((work / 'summary.json').read_text())
    historical = json.loads((work / 'historical_comparison.json').read_text())
    lines = [f'# {tag} corrected validation results', '',
             'Public best remains v033: **0.3841**. These are source-domain diagnostics; hidden competition scores cannot be calculated locally.', '',
             '| Panel | Nested v033-family control | Candidate | Gain |',
             '|---|---:|---:|---:|']
    for name, scores in result['scores'].items():
        lines.append(f"| {name} | {scores['nested_v033_family_control']:.6f} | {scores['candidate']:.6f} | {scores['gain']:+.6f} |")
    lines += ['', '| Outer panel | Archived v033 | Candidate | Gain |',
              '|---|---:|---:|---:|']
    for name, scores in historical['historical_outer_comparison'].items():
        lines.append(f"| {name} | {scores['historical_v033']:.6f} | {scores['new_candidate']:.6f} | {scores['gain']:+.6f} |")
    for name, scores in historical['historical_outer_comparison'].items():
        details = scores.get('per_class', {})
        weakest = sorted(details.items(), key=lambda item: item[1]['candidate_f1'])[:3]
        text = '; '.join(f"{label}: F1 {value['candidate_f1']:.4f}, support {value['support']}" for label, value in weakest)
        lines += ['', f"{name}: {scores['changed_predictions']} predictions differ from archived v033. Lowest candidate class scores: {text}."]
    for name, scores in result['scores'].items():
        if 'paired_group_bootstrap_95' in scores:
            low, high = scores['paired_group_bootstrap_95']
            lines += ['', f'{name}: paired encounter-group bootstrap 95% interval for gain versus nested control [{low:+.6f}, {high:+.6f}].']
    eligible = historical['eligible_for_full_refit']
    lines += ['', f"Nested gate passed: **{result['passed']}**. Eligible for full refit: **{eligible}**.", '',
              'Fixed gate: gain ≥0.002 on each outer panel, mean outer gain ≥0.005, nonnegative development thinning-stress gain, and no outer-panel loss against archived v033.', '',
              'The union of outer holdouts (7,482 ships, closed over encounter groups) was excluded from development training and calibration. Thin feature families were recomputed for all 25,000 source ships. Selection was frozen before outer fits. Historical outer metrics have previously been inspected; this is not a new blind holdout. Archived v033 was selected under the old protocol. Label-free peer features remain transductive.', '',
              f"Frozen selection SHA-256: `{result['frozen_selection_sha256']}`.", '',
              ('Full refit and separate submission validation are required before any CSV can be offered.' if eligible else 'Candidate rejected; no new CSV exported. Thresholds were not relaxed.'), '',
              'All competition uploads remain manual.']
    report = '\n'.join(lines) + '\n'
    output = ROOT / f'reports/{tag}_corrected_comparison.md'
    if output.exists() and output.read_text() != report:
        raise FileExistsError('Refusing to overwrite a different completed report')
    output.write_text(report)
    marker = f'### {tag} completed corrected validation comparison'
    notes = ROOT / 'notes.md'
    if marker not in notes.read_text():
        with notes.open('a') as stream:
            stream.write('\n' + marker + '\n\n' + '\n'.join(lines[2:]) + '\n')
    print(report)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=WORK)
    main(parser.parse_args().work.resolve())
