"""Register the unpacked extension with this interpreter on macOS."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import sys

HERE = Path(__file__).resolve().parent
NAME = 'com.commute.filter'
SUPPORT = Path.home() / 'Library/Application Support'
# Brave on macOS overrides Chromium's default path in brave_main_delegate.cc.
DEFAULT_DIR = SUPPORT / 'Google/Chrome/NativeMessagingHosts'
APP = SUPPORT / 'Com-Mute'


def extension_id(directory):
    # An unpacked extension without a manifest key gets its ID from its full path.
    digits = hashlib.sha256(str(directory.resolve()).encode()).hexdigest()[:32]
    return digits.translate(str.maketrans('0123456789abcdef', 'abcdefghijklmnop'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=DEFAULT_DIR)
    parser.add_argument('--remove', action='store_true')
    args = parser.parse_args()
    launcher = APP / 'launch'
    manifest = args.directory / (NAME + '.json')
    if manifest.exists() and json.loads(manifest.read_text()).get('path') != str(launcher):
        raise SystemExit('Another installation owns this file. Left unchanged: ' + str(manifest))
    if args.remove:
        manifest.unlink(missing_ok=True)
        return

    import numpy
    import onnxruntime
    for name in ('enroll.onnx', 'chunk_int8.onnx'):
        if not (HERE / 'models' / name).is_file():
            raise SystemExit('First run scripts/setup-filter.sh')
    origin = 'chrome-extension://' + extension_id(HERE.parent / 'extension') + '/'
    (APP / 'models').mkdir(parents=True, exist_ok=True)
    for name in ('enroll.onnx', 'chunk_int8.onnx'):
        shutil.copyfile(HERE / 'models' / name, APP / 'models' / name)
    verifier = 'redimnet_b2_vox2.onnx'
    shutil.copyfile(HERE.parent / 'extension/models' / verifier, APP / 'models' / verifier)
    shutil.copyfile(HERE / 'host.py', APP / 'host.py')
    shutil.copyfile(HERE / 'voice_cc.py', APP / 'voice_cc.py')
    model = HERE / 'models' / 'ggml-base.en.bin'
    cli = shutil.which('whisper-cli')
    setup = ''
    if cli and model.is_file():
        shutil.copyfile(model, APP / 'models' / model.name)
        setup = 'export COM_MUTE_WHISPER=' + shlex.quote(str(Path(cli).absolute())) + '\n'
    command = shlex.join([sys.executable, '-I', '-u', str(APP / 'host.py')])
    launcher.write_text('#!/bin/sh\n' + setup + 'exec ' + command + ' "$@"\n')
    launcher.chmod(0o700)
    manifest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    manifest.write_text(json.dumps({
        'name': NAME, 'description': 'Com-Mute local voice filter',
        'type': 'stdio', 'path': str(launcher), 'allowed_origins': [origin]
    }, indent=2) + '\n')
    print('Registered', origin, 'in', manifest)


if __name__ == '__main__':
    main()
