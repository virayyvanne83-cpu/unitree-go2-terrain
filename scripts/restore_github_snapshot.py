"""Download, verify and optionally extract this project's GitHub Release snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request

REPO = 'virayyvanne83-cpu/unitree-go2-terrain'
TAG = 'snapshot-20261223'


def download(url, path, size=None):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(
                    url, headers={'User-Agent': 'go2-snapshot-restore'}), timeout=120) as src:
                with path.with_suffix(path.suffix + '.tmp').open('wb') as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
            tmp = path.with_suffix(path.suffix + '.tmp')
            if size is not None and tmp.stat().st_size != size:
                raise IOError('Downloaded size mismatch: ' + path.name)
            tmp.replace(path)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, required=True, help='Release download directory')
    p.add_argument('--download', action='store_true', help='Fetch public Release assets')
    p.add_argument('--tag', default=TAG)
    p.add_argument('--extract', type=Path, help='Extract into this empty destination directory')
    p.add_argument('--runtime', action='store_true', help='Also restore .venv and support tools/cache')
    args = p.parse_args()
    args.assets.mkdir(parents=True, exist_ok=True)
    groups = ['source', 'training'] + (['runtime', 'support'] if args.runtime else [])
    if args.download:
        req = urllib.request.Request(
            'https://api.github.com/repos/' + REPO + '/releases/tags/' + args.tag,
            headers={'User-Agent': 'go2-snapshot-restore'})
        with urllib.request.urlopen(req, timeout=60) as response:
            release = json.load(response)
        for item in release['assets']:
            name = item['name']
            if Path(name).name != name:
                raise ValueError('Unsafe asset name')
            if name == 'SHA256SUMS' or any(name.startswith(g + '.tar.zst.part-') for g in groups):
                path = args.assets / name
                if not path.is_file() or path.stat().st_size != item['size'] or name == 'SHA256SUMS':
                    print('Downloading', name, flush=True)
                    download(item['browser_download_url'], path, item['size'])
    checks = {}
    for line in (args.assets / 'SHA256SUMS').read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        name = name.lstrip('*')
        if Path(name).name != name:
            raise ValueError('Unsafe checksum path')
        checks[name] = sha
    grouped = {}
    for group in groups:
        names = sorted(n for n in checks if n.startswith(group + '.tar.zst.part-'))
        if not names:
            raise ValueError('Missing archive group: ' + group)
        for n in names:
            if digest(args.assets / n) != checks[n]:
                raise ValueError('SHA-256 mismatch: ' + n)
            print('Verified', n, flush=True)
        grouped[group] = names
    if args.extract is None:
        print('All requested assets verified. Use --extract EMPTY_DIRECTORY to restore.')
        return
    target = args.extract.resolve()
    if target.exists() and any(target.iterdir()):
        raise ValueError('Extraction destination must be empty: ' + str(target))
    for executable in ['cat', 'zstd', 'tar']:
        if shutil.which(executable) is None:
            raise ValueError('Missing executable: ' + executable)
    target.mkdir(parents=True, exist_ok=True)
    for group in groups:
        print('Extracting', group, flush=True)
        cat = subprocess.Popen(['cat', *[str(args.assets / n) for n in grouped[group]]], stdout=subprocess.PIPE)
        zstd = subprocess.Popen(['zstd', '-d', '-q', '-c'], stdin=cat.stdout, stdout=subprocess.PIPE)
        cat.stdout.close()
        tar = subprocess.Popen(['tar', '-xf', '-', '--no-same-owner', '-C', str(target)], stdin=zstd.stdout)
        zstd.stdout.close()
        statuses = [tar.wait(), zstd.wait(), cat.wait()]
        if any(statuses):
            raise RuntimeError('Archive extraction failed: ' + str(statuses))
    print('Restored', target)
    print('Isaac Gym SDK is not included. See doc/AI_HANDOFF_INTERNAL.md.')


if __name__ == '__main__':
    main()
