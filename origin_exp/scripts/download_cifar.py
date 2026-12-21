"""Download mirrored CIFAR archives; require official torchvision MD5 sums."""
import concurrent.futures
import hashlib
from pathlib import Path
import subprocess

ROOT = Path('./data/cifar_download')
FILES = [('cifar10', 'cifar-10-python.tar.gz', 'c58f30108f718f92721af3b95e74349a'),
         ('cifar100', 'cifar-100-python.tar.gz', 'eb9058c3a382ffc7106e4002c42a8d85')]


def download(item):
    name, filename, expected = item
    destination = ROOT / name / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() or hashlib.md5(destination.read_bytes()).hexdigest() != expected:
        url = f'https://zenodo.org/records/10089977/files/{filename}?download=1'
        subprocess.run(['curl', '-L', '--fail', '--retry', '2', '--max-time', '300',
                        '-o', str(destination), url], check=True)
    assert hashlib.md5(destination.read_bytes()).hexdigest() == expected
    print(f'{name}: {destination.stat().st_size} bytes, official MD5 verified', flush=True)


if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(download, FILES))
