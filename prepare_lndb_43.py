from pathlib import Path
import re, zipfile
import pandas as pd

root = Path.home() / 'master_thesis2' / 'data' / 'LNDb'
if not root.exists():
    raise SystemExit(f'LNDb directory not found: {root}')

paths = sorted(root.rglob('LNDb-*.mhd'))
if not paths:
    raise SystemExit('No LNDb-*.mhd CT files found. Extract data0.rar first.')

zip_candidates = [root / 'trainset_csv.zip', root / 'trainset_csv(1).zip',
                  Path.home() / 'Downloads' / 'trainset_csv.zip',
                  Path.home() / 'Downloads' / 'trainset_csv(1).zip']
archive = next((p for p in zip_candidates if p.is_file()), None)
if archive is None:
    matches = list((Path.home() / 'Downloads').glob('trainset_csv*.zip')) + list(root.glob('trainset_csv*.zip'))
    archive = next(iter(matches), None)
if archive is None:
    raise SystemExit('Missing trainset_csv.zip. Put your downloaded trainset_csv.zip in ~/Downloads or the LNDb folder.')

with zipfile.ZipFile(archive) as z:
    labels = pd.read_csv(z.open('trainNodules_gt.csv'))
    train = pd.read_csv(z.open('trainCTs.csv'))

ids = set(train.LNDbID.astype(int))
rows = []
for path in paths:
    match = re.fullmatch(r'LNDb-(\d+)\.mhd', path.name)
    if not match:
        continue
    ident = int(match.group(1))
    raw = path.with_suffix('.raw')
    # Some MetaImage headers use a differently named data file.
    header = path.read_text(errors='replace')
    data_file = re.search(r'^ElementDataFile\s*=\s*(.+?)\s*$', header, re.MULTILINE)
    if data_file:
        raw = path.parent / data_file.group(1).strip()
    this = labels.loc[labels.LNDbID == ident]
    rows.append(dict(LNDbID=ident, mhd_path=str(path), raw_path=str(raw),
                     raw_exists=raw.exists(), in_annotated_train=(ident in ids),
                     gt_findings=len(this), gt_nodule=int((this.Nodule == 1).sum()),
                     gt_non_nodule=int((this.Nodule == 0).sum()),
                     gt_nodule_agr2=int(((this.Nodule == 1) & (this.AgrLevel >= 2)).sum())))

scans = pd.DataFrame(rows).drop_duplicates('LNDbID').sort_values('LNDbID')
scans.to_csv(root / 'lndb_available_scans.csv', index=False)
selected = scans[scans.raw_exists & scans.in_annotated_train]
selected.to_csv(root / 'lndb_eligible_scans.csv', index=False)
labels[labels.LNDbID.isin(selected.LNDbID)].to_csv(root / 'lndb_eligible_ground_truth.csv', index=False)

print(f'CT scans found: {len(scans)}')
print(f'Missing image data: {(~scans.raw_exists).sum()}')
print(f'Annotated train CTs available: {len(selected)}')
print(f'CTs excluded because not in annotated train: {(~scans.in_annotated_train).sum()}')
print(f'Ground-truth findings: {int(selected.gt_findings.sum())}')
print(f'GT nodules: {int(selected.gt_nodule.sum())} (agreement >=2: {int(selected.gt_nodule_agr2.sum())})')
print(f'GT non-nodule findings: {int(selected.gt_non_nodule.sum())}')
print('Outputs:')
for name in ['lndb_available_scans.csv', 'lndb_eligible_scans.csv', 'lndb_eligible_ground_truth.csv']:
    print(' ', root / name)
print('No candidates have been generated. Labels must NOT be used to propose test candidates.')
