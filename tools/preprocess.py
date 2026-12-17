"""VOC conversion + source merging + train/val/test splitting for event and RGB."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ('train', 'val', 'test')
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_source(directory, source, single_class):
    images_dir, xml_dir = directory/'JPEGImages', directory/'Annotations'
    if not images_dir.is_dir() or not xml_dir.is_dir():
        raise ValueError(f'{directory}: JPEGImages/ and Annotations/ are required')
    images, xmls = {}, {}
    for folder, extensions, index in [(images_dir, EXTENSIONS, images), (xml_dir, {'.xml'}, xmls)]:
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in extensions:
                key = path.stem.casefold()
                if key in index:
                    raise ValueError(f'Duplicate filename stem: {path}')
                index[key] = path
    if not images or images.keys() != xmls.keys():
        raise ValueError(f'{directory}: missing XML={sorted(images.keys()-xmls.keys())[:5]}, missing images={sorted(xmls.keys()-images.keys())[:5]}')
    samples, classes = [], Counter()
    for key, image in images.items():
        xml = xmls[key]
        root = ET.parse(xml).getroot()
        width, height = (float(root.findtext('size/'+k, 'nan')) for k in ('width', 'height'))
        if not all(math.isfinite(v) and v > 0 for v in (width, height)):
            raise ValueError(f'{xml}: invalid image dimensions')
        labels = []
        for obj in root.findall('object'):
            name = (obj.findtext('name') or '').strip()
            if not name or (name != 'object' and not single_class):
                raise ValueError(f'{xml}: class {name!r}; inspect it or explicitly use --single-class to map all names to object')
            box = obj.find('bndbox')
            if box is None:
                raise ValueError(f'{xml}: missing bndbox')
            x1, y1, x2, y2 = (float(box.findtext(k, 'nan')) for k in ('xmin','ymin','xmax','ymax'))
            if not all(math.isfinite(v) for v in (x1,y1,x2,y2)) or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f'{xml}: invalid bounding box {(x1,y1,x2,y2)}')
            values = ((x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height)
            labels.append('0 ' + ' '.join(f'{v:.8f}' for v in values))
            classes[name] += 1
        samples.append(dict(image=image, name=f'{source}_{image.stem}', source=source,
                            labels='\n'.join(labels)+('\n' if labels else ''), digest=sha256(image)))
    return samples, classes


def split_samples(samples, ratios, seed, group_pattern=None):
    parents = list(range(len(samples)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    hashes, scenes = {}, {}
    pattern = re.compile(group_pattern) if group_pattern else None
    for i, sample in enumerate(samples):
        digest = sample['digest']
        if digest in hashes:
            parents[find(i)] = find(hashes[digest])
        hashes[digest] = i
        if pattern:
            match = pattern.search(sample['image'].stem)
            if not match:
                raise ValueError(f'--group-pattern does not match {sample["image"].name}')
            group = (sample['source'], match.group(1) if match.lastindex else match.group(0))
            if group in scenes:
                parents[find(i)] = find(scenes[group])
            scenes[group] = i
    grouped = defaultdict(list)
    for i, sample in enumerate(samples):
        grouped[find(i)].append(sample)
    groups = list(grouped.values())
    if len(groups) < 3:
        raise ValueError('At least three independent image/video groups are needed')
    random.Random(seed).shuffle(groups)
    if pattern:
        groups.sort(key=len, reverse=True)
    targets = [int(len(samples)*ratios[0]), int(len(samples)*ratios[1])]
    targets.append(len(samples)-sum(targets))
    if min(targets) < 1:
        raise ValueError('Too few samples for the requested train/val/test ratios')
    result = {split: [] for split in SPLITS}
    for i, group in enumerate(groups):
        empty = [split for split in SPLITS if not result[split]]
        candidates = empty if len(groups)-i <= len(empty) else list(SPLITS)
        split = max(candidates, key=lambda key: targets[SPLITS.index(key)]-len(result[key]))
        result[split].extend(group)
    return result


def write_yaml(file, dataset, test_only=False):
    text = 'path: '+json.dumps(dataset.as_posix(), ensure_ascii=False)+'\ntrain: train/images\n'
    text += 'val: test/images\n' if test_only else 'val: val/images\n'
    file.write_text(text+'test: test/images\nnc: 1\nnames:\n  0: object\n', encoding='utf-8')


def preprocess(input_dir, output_dir, ratios=(.8,.1,.1), seed=0, single_class=False, group_pattern=None):
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError(f'Output exists; choose a new --output: {output_dir}')
    if output_dir.is_relative_to(input_dir) or input_dir.is_relative_to(output_dir):
        raise ValueError('Input and output must be separate, non-nested directories')
    if len(ratios) != 3 or not all(math.isfinite(r) and r > 0 for r in ratios) or not math.isclose(sum(ratios), 1, abs_tol=1e-8):
        raise ValueError('Ratios must be three positive numbers summing to 1')
    plans = {}
    summary = dict(seed=seed, ratios=dict(zip(SPLITS,ratios)), single_class=single_class,
                   group_pattern=group_pattern, datasets={})
    # Finish validating BOTH modalities before writing any dataset files.
    for modality in ('event', 'rgb'):
        samples, classes = [], Counter()
        for kind in ('real', 'simulated'):
            source = f'{modality}_{kind}'
            records, names = read_source(input_dir/source, source, single_class)
            samples.extend(records)
            classes.update(names)
        plans[modality] = split_samples(samples, ratios, seed, group_pattern)
        summary['datasets'][modality] = dict(images=len(samples), original_classes=dict(classes),
            splits={split:len(records) for split,records in plans[modality].items()})
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.yolo-building-', dir=output_dir.parent)).resolve()
    try:
        for modality, splits in plans.items():
            target = staging/modality
            for split, samples in splits.items():
                images, labels = target/split/'images', target/split/'labels'
                images.mkdir(parents=True)
                labels.mkdir()
                for sample in samples:
                    name = sample['name']
                    image = images/(name+sample['image'].suffix.lower())
                    label = labels/(name+'.txt')
                    if image.exists() or label.exists():
                        raise ValueError(f'Output filename collision: {name}')
                    shutil.copy2(sample['image'], image)
                    label.write_text(sample['labels'], encoding='utf-8')
            write_yaml(target/'data.yaml', output_dir/modality)
            # The pinned legacy evaluator reads val rather than a split=test argument.
            write_yaml(target/'test.yaml', output_dir/modality, test_only=True)
        (staging/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        staging.rename(output_dir)
    except BaseException:
        if staging.exists():
            assert staging.is_relative_to(output_dir.parent) and staging.name.startswith('.yolo-building-')
            shutil.rmtree(staging)
        raise
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'data/annotations')
    parser.add_argument('--output', type=Path, default=ROOT/'data/yolo')
    parser.add_argument('--ratios', nargs=3, type=float, default=(.8,.1,.1), metavar=('TRAIN','VAL','TEST'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--single-class', action='store_true', help='Explicitly map every object name to class 0 (object)')
    parser.add_argument('--group-pattern', help='Regex on filenames; capture group 1 identifies the video/scene')
    args = parser.parse_args()
    try:
        summary = preprocess(args.input, args.output, args.ratios, args.seed, args.single_class, args.group_pattern)
    except (OSError, ValueError, ET.ParseError, re.error) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not args.group_pattern:
        print('Note: fixed-seed image grouping only; identical images cannot cross splits, but neighboring video frames may.', file=sys.stderr)


if __name__ == '__main__':
    main()
