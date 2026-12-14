"""Make reproducible flat LSUI train/validation views without copying images."""
import hashlib
from pathlib import Path

source = Path('data/LSUI/train').resolve()
root = Path('output/lsui_single_v1/split')
inputs = {p.name for p in (source / 'input').glob('*.jpg')}
targets = {p.name for p in (source / 'GT').glob('*.jpg')}
if inputs != targets or len(inputs) != 3879:
    raise ValueError('Expected the audited LSUI split with 3879 paired JPEGs')
ordered = sorted(inputs, key=lambda name: hashlib.sha256(('247:' + name).encode()).digest())
for phase, names in [('val', ordered[:64]), ('train', ordered[64:])]:
    for side in ['input', 'GT']:
        directory = root / phase / side
        directory.mkdir(parents=True, exist_ok=True)
        for name in names:
            link = directory / name
            target = source / side / name
            if not link.exists():
                link.symlink_to(target)
            if link.resolve() != target:
                raise ValueError(link)
        if {p.name for p in directory.iterdir()} != set(names):
            raise ValueError('Unexpected contents: ' + str(directory))
    print(phase, len(names))
