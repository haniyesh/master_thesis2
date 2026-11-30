"""Classify LUNA16 subset ZIPs as Zenodo v1/v3 from their published MD5s.

Run from the project root:
    python -m phase_02_source_model.check_subset_versions --data-dir data

If an archive is missing, this script cannot identify the version from the
extracted .mhd/.raw directory alone. v1 and v3 hashes are identical for
subsets 0-4, 6 and 8, so those archives are inherently indistinguishable by MD5.
"""
import argparse
import hashlib
from pathlib import Path

# Published MD5 hashes from Zenodo LUNA16 Part 1/2 and Part 2/2 records.
V1 = {
    0: '1065b0f42b8c25cf29260fd924a3c3a2',
    1: '2eda28bb123543074f5cd849499b87ff',
    2: '685b484b085bcdb81c525f3b1bf97c51',
    3: '54707e9e8954af29326eed60f38ea321',
    4: '98225ccb1a41fc434631f63f4284796a',
    5: '7eac8ee510ad15197a6231472562d1ae',
    6: 'd162df1444a6f2674ab8273c7f9e1520',
    7: '88b75a724b22a62305f19d23dd154477',
    8: '38260ca9a8741888997bcebedfabc3f1',
    9: 'fe764087eca0efb142f208e0f93f101b',
}
V3 = {
    0: '1065b0f42b8c25cf29260fd924a3c3a2',
    1: '2eda28bb123543074f5cd849499b87ff',
    2: '685b484b085bcdb81c525f3b1bf97c51',
    3: '54707e9e8954af29326eed60f38ea321',
    4: '98225ccb1a41fc434631f63f4284796a',
    5: '395ec714c4123cf213fb7b08f05ee9cc',
    6: 'd162df1444a6f2674ab8273c7f9e1520',
    7: 'e99b8921990d1414bb5e92130371e8a3',
    8: '38260ca9a8741888997bcebedfabc3f1',
    9: 'e55c473bbeebd712eb2224a58998be8e',
}


def md5_file(path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.md5()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(chunk_size), b''):
            digest.update(chunk)
    return digest.hexdigest()


def classify(data_dir):
    data_dir = Path(data_dir).expanduser()
    print('Subset | Result | MD5')
    print('-------|--------|----')
    for i in range(10):
        path = data_dir / f'subset{i}.zip'
        if not path.is_file():
            print(f'{i:>6} | ZIP MISSING (cannot classify extracted folder alone) | -')
            continue
        actual = md5_file(path)
        match_v1, match_v3 = actual == V1[i], actual == V3[i]
        if match_v1 and match_v3:
            result = 'v1/v3 same published file; indistinguishable'
        elif match_v1:
            result = 'v1'
        elif match_v3:
            result = 'v3'
        else:
            result = 'UNKNOWN / differs from published hashes'
        print(f'{i:>6} | {result} | {actual}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='data', help='Folder containing subset0.zip ... subset9.zip')
    args = parser.parse_args()
    classify(args.data_dir)


if __name__ == '__main__':
    main()
