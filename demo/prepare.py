"""Prepare the public test audio. Read only the needed part of dev-clean."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

from check_pairs import PAIRS
from compare import ROOT, INTRO, SOURCES, TARGET

ARCHIVE = 'https://www.openslr.org/resources/12/dev-clean.tar.gz'
CROWD = 'https://upload.wikimedia.org/wikipedia/commons/e/ec/WWS_FootballAustriavs.Sweden.ogg'
PREFIX = 50331648
ARCHIVE_SHA = 'f1ac575567f15babcc302a591b4e78cf2f88c53db277becc355fa2c5ec3dcaf2'
CROWD_SHA = 'f9c69fbfef8134e325f763d07e16e3ea5d8d825f2143eb77441f2ff4acc3a422'


def fetch(path, url, sha, *options):
    if not path.exists():
        with TemporaryDirectory(dir=path.parent) as temp:
            part = Path(temp) / 'download'
            subprocess.run(['curl', '-fsSL', '--proto', '=https', '--proto-redir', '=https',
                            '--retry', '2', *options, url, '-o', str(part)], check=True)
            verify(part, sha)
            part.replace(path)
    verify(path, sha)


def verify(path, sha):
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f'Unexpected source file: {path}')


def convert(data, dest):
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', 'pipe:0', '-ar', '16000',
                    '-ac', '1', str(dest)], input=data, check=True)


def main():
    out = ROOT / 'demo/output'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=out / 'downloads')
    cache = parser.parse_args().cache
    cache.mkdir(parents=True, exist_ok=True)
    sources = out / 'sources'
    sources.mkdir(parents=True, exist_ok=True)
    sample = cache / 'sample.tar.gz'
    arena = cache / 'arena.ogg'
    fetch(sample, ARCHIVE, ARCHIVE_SHA, '--range', f'0-{PREFIX - 1}', '--max-filesize', str(PREFIX))
    fetch(arena, CROWD, CROWD_SHA)
    convert(arena.read_bytes(), sources / 'arena.wav')
    needed = {TARGET, *(name for name, *_ in SOURCES), *(name for pair in PAIRS for name in pair)}
    needed.update(INTRO.values())
    # The response ends in the middle of the archive. Stop after the last
    # required recording. Never write an archive-supplied path.
    with tarfile.open(sample, 'r|gz') as archive:
        for entry in archive:
            filename = Path(entry.name)
            if entry.isfile() and filename.suffix == '.flac' and filename.stem in needed:
                convert(archive.extractfile(entry).read(), sources / (filename.stem + '.wav'))
                needed.remove(filename.stem)
                if not needed:
                    break
    if needed:
        raise ValueError(f'Missing speech clips: {needed}')
    print('Audio ready in', sources)


if __name__ == '__main__':
    main()
