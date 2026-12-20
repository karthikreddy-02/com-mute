"""Download only the fixed public audio ranges used in the pilot."""
from ovc_audio import OUT, ROOT
from prepare import fetch

WHAM = 'https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/wham_noise.zip'
SLR = 'https://www.openslr.org/resources/12/'
RANGES = [
    (OUT / 'train.part', SLR + 'train-clean-360.tar.gz', 0, 128,
     'd3141d02cc5785f855fd7ce89e95fa475330aef7dd7ca1b4417192e19e9c712e'),
    (ROOT / 'cancel/readers.part', SLR + 'test-clean.tar.gz', 0, 64,
     '28415842ce36cdcc67ab7b5c0c78cba6ab41d8d2b17f3637f1264c0214223672'),
    (OUT / 'tr.part', WHAM, 3283803071, 32,
     '44e99bbcc000f8df2e12879b522451fb1e6ad342232210d420f7c4f3f02d0de6'),
    (OUT / 'tt.part', WHAM, 16178316631, 16,
     '99d3aeb6c7187544cf87603d1264b0207e9f8889837b6be21dd9774dae834614'),
]


def main():
    for path, url, start, mib, checksum in RANGES:
        path.parent.mkdir(exist_ok=True, parents=True)
        size = mib * 1024 * 1024
        fetch(path, url, checksum, '--range', f'{start}-{start+size-1}', '--max-filesize', str(size))
        print('Verified', path.name)


if __name__ == '__main__':
    main()
