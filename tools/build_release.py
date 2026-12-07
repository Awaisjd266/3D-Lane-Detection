"""Build a clean source ZIP and manifest, excluding data and checkpoints."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import zipfile


def build(output):
    root = Path(__file__).resolve().parents[1]
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    excluded = {'__pycache__', '.pytest_cache', '.git', '.venv', 'data'}
    text_entries, binaries, manifest = [], [], []
    archive = output/'RiskCalibrated-3DLane.zip'
    if archive.exists(): raise FileExistsError(archive)
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(root.rglob('*')):
            if not path.is_file(): continue
            rel = path.relative_to(root)
            if excluded & set(rel.parts): continue
            if rel.parts[0] in ('outputs', 'logs', 'checkpoints') and path.name != '.gitkeep': continue
            data = path.read_bytes()
            if path.suffix in ('.pth', '.pt', '.pyc'): continue
            git_sha = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
            manifest.append({'path': rel.as_posix(), 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'git_blob_sha': git_sha})
            bundle.writestr(f'{root.name}/{rel.as_posix()}', data)
            try:
                content = data.decode('utf8')
                text_entries.append({'path': rel.as_posix(), 'mode': '100644', 'type': 'blob', 'content': content})
            except UnicodeDecodeError:
                binaries.append({'path': rel.as_posix(), 'content': base64.b64encode(data).decode(), 'git_blob_sha': git_sha})
    (output/'source_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    groups, current, size = [], [], 0
    for entry in text_entries:
        if current and size + len(entry['content']) > 25000:
            groups.append(current); current, size = [], 0
        current.append(entry); size += len(entry['content'])
    if current: groups.append(current)
    for i, group in enumerate(groups):
        (output/f'text_group_{i}.json').write_text(json.dumps(group), encoding='utf8')
    for i, binary in enumerate(binaries):
        (output/f'binary_{i}.json').write_text(json.dumps(binary), encoding='utf8')
    info = {'files': len(manifest), 'text_groups': len(groups), 'binary_files': len(binaries), 'archive_bytes': archive.stat().st_size,
            'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(), 'archive': str(archive)}
    (output/'release_info.json').write_text(json.dumps(info, indent=2), encoding='utf8')
    return info


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', default='outputs/release')
    a = p.parse_args(); print(json.dumps(build(a.output), indent=2))
