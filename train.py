"""Launch the report-linked, pinned Hydra YOLOv8 implementation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / 'third_party/yolov8'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', default='train', choices=['train', 'val', 'predict', 'app'])
    parser.add_argument('--dataset', choices=['event', 'rgb'], default='event')
    parser.add_argument('--model', type=Path, default=ROOT/'weights/yolov8l.pt')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--split', choices=['val', 'test'], default='val', help='Evaluation split for val mode')
    parser.add_argument('--source', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    argv = sys.argv[1:]
    # Supply the default positional mode before parsing so Hydra key=value
    # overrides are not mistaken for the optional mode argument.
    if not argv or argv[0] not in ('train', 'val', 'predict', 'app'):
        argv = ['train', *argv]
    args, overrides = parser.parse_known_args(argv)
    if args.data is None and args.mode in ('train', 'val'):
        config = 'test.yaml' if args.mode == 'val' and args.split == 'test' else 'data.yaml'
        args.data = ROOT/'data/yolo'/args.dataset/config
    script = UPSTREAM / f'ultralytics/yolo/v8/detect/{args.mode}.py'
    if not script.is_file():
        parser.error('Run git submodule update --init --recursive first.')
    if args.mode == 'app' and not (script.parent / 'templates/index.html').is_file():
        parser.error('The report-linked snapshot is missing templates/index.html; see docs/reproduction.md.')
    if args.mode == 'predict' and args.source is None:
        parser.error('--source is required.')
    for key in ('model', 'data', 'source'):
        value = getattr(args, key)
        if value is not None:
            path = value.resolve()
            if not path.exists() and not args.dry_run:
                parser.error(f'{key} does not exist: {path}. Prepare weights and run tools/preprocess.py first.')
            overrides.append(f'{key}={path.as_posix()}')
    if args.mode != 'app':
        overrides += [f'mode={args.mode}', f'project={(ROOT / "runs").as_posix()}', 'hydra.job.chdir=False']
    env = dict(os.environ)
    env['PYTHONPATH'] = str(UPSTREAM) + os.pathsep + env.get('PYTHONPATH', '')
    command = [sys.executable, str(script), *overrides]
    if args.dry_run:
        print('cwd:', UPSTREAM)
        print(subprocess.list2cmdline(command))
        return
    # Upstream DeepSORT resolves its config and ReID checkpoint from this cwd.
    raise SystemExit(subprocess.call(command, cwd=UPSTREAM, env=env))


if __name__ == '__main__':
    main()
