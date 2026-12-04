#!/bin/sh
# Stop ingest, MCP and training before running. No originals are deleted.
set -eu
exec python3 - "${1:-library}" "${2:-}" <<'PY'
import os
from pathlib import Path
import re
import sqlite3
import sys
import uuid
import shutil
import filecmp
from contextlib import closing

root = Path(sys.argv[1]).resolve()
os.umask(0o077)
root.mkdir(parents=True, exist_ok=True, mode=0o700)

def move(src, dst):
    # Check actual spelling rather than exists() alone on case-insensitive APFS.
    if not src.parent.is_dir() or src.name not in os.listdir(src.parent):
        return
    if src.is_symlink():
        raise SystemExit(f"Refusing symlink: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if not src.samefile(dst) or src.parent != dst.parent or src.name.lower() != dst.name.lower():
            raise SystemExit(f"Both paths exist; resolve manually: {src} -> {dst}")
        if src.name == dst.name:
            return
        temp = src.with_name(".migrate-" + uuid.uuid4().hex)
        src.rename(temp)
        try:
            temp.rename(dst)
        except BaseException:
            temp.rename(src)
            raise
    else:
        src.rename(dst)
    print(f"{src.relative_to(root)} -> {dst.relative_to(root)}")

# Verify the existing ingest database is associated with this library.
old_identity = f"folders-v1\n{root/'Raw'}\n{root/'Processed'}"
new_identity = f"folders-v1\n{root/'notability'}\n{root/'processed'}"
for candidate in [root/'State/state.sqlite3', root/'state/state.sqlite3']:
    if candidate.is_file():
        with closing(sqlite3.connect(candidate)) as db:
            row = db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
            if row and row[0] not in (old_identity, new_identity):
                raise SystemExit("Ingestion database belongs to a different library. Review its identity before migration.")
        break

for old,new in [
    ("Raw","notability"),("Processed","processed"),
    ("State","state"),("Assets","assets"),
    ("Authoring","authoring"),("Models","ml/models"),
    ("Training","ml/diffmath"),
]:
    move(root/old,root/new)
move(root/'authoring/Exports',root/'authoring/exports')
move(root/'authoring/LegacyExports',root/'authoring/legacy-exports')
move(root/'Generated',root/'authoring/legacy-exports')
move(root/'ml/models/styles',root/'ml/styles')
# Move the old ML layout by family, without overwriting any existing files.
ml = root/'ml'
def merge(src, dst):
    if not src.exists() and not src.is_symlink():
        return
    if src.is_symlink():
        raise SystemExit(f"Refusing symlink: {src}")
    if not dst.exists():
        move(src,dst)
        return
    if dst.is_symlink():
        raise SystemExit(f"Refusing destination symlink: {dst}")
    if src.is_dir() and dst.is_dir():
        for item in list(src.iterdir()):
            merge(item,dst/item.name)
        src.rmdir()
    elif src.is_file() and dst.is_file() and filecmp.cmp(src,dst,shallow=False):
        src.unlink()  # identical bytes already preserved at destination
    else:
        raise SystemExit(f"Conflicting model files: {src} and {dst}")

if sys.argv[2] not in ('','--remove-diffink'):
    raise SystemExit("Expected optional --remove-diffink")
# DiffInk is unused. Delete only these explicitly identified obsolete folders
# when the operator requests removal.
for obsolete in [ml/'downloads/scrawler/diffink',ml/'models/diffink',ml/'diffink',ml/'scrawler/diffink',ml/'models/.cache/diffink',ml/'models/.cache/scrawler/diffink']:
    if obsolete.exists() or obsolete.is_symlink():
        if sys.argv[2] != '--remove-diffink':
            raise SystemExit(f"Unused DiffInk at {obsolete}; rerun with --remove-diffink to delete it")
        if obsolete.is_symlink():
            obsolete.unlink()
        else:
            shutil.rmtree(obsolete)
        print(f"Removed unused {obsolete.relative_to(root)}")

merge(ml/'models/scrawler',ml/'scrawler')
merge(ml/'models/diffmath',ml/'diffmath')
merge(ml/'models/parakeet',ml/'parakeet')
merge(ml/'styles',ml/'scrawler/styles')
for source in [ml/'downloads/scrawler/scrawler-downloads',ml/'models/.cache/scrawler-downloads',ml/'downloads/scrawler']:
    if source.is_dir():
        for name in ('writer','planner','style','recognizer','tracer','restorer'):
            merge(source/f'{name}.pt',ml/'scrawler'/f'{name}.pt')
        if source.name == 'scrawler-downloads' and not any(source.iterdir()):
            source.rmdir()
# Retain any other downloaded material, including the HF cache, within
# Scrawler's family rather than losing unknown local assets.
merge(ml/'models/.cache',ml/'scrawler/download-cache')
merge(ml/'downloads/scrawler',ml/'scrawler/download-cache')
# Refuse unknown model families rather than leaving a silently ignored folder.
for old in [ml/'models',ml/'downloads']:
    if old.is_dir():
        if any(old.iterdir()):
            raise SystemExit(f"Unrecognized files remain in {old}; move them manually")
        old.rmdir()

training = root/'ml/diffmath'
data = training/'data'
prepared = training/'prepared'
# Preserve the exact fingerprint-keyed union used by existing training runs.
move(data/'.cache',prepared/'unions')
if data.is_dir():
    for folder in data.iterdir():
        if folder.is_dir() and not folder.is_symlink():
            for db in folder.glob('prepared-*.sqlite'):
                move(db,prepared/folder.name/db.name)
# Legacy single-dataset database stays in place because custom configs may use it.

def update(path, transform):
    if not path.is_file():
        return
    old = path.read_text()
    new = transform(old)
    if old != new:
        temp = path.with_name('.migrate-'+uuid.uuid4().hex)
        temp.write_text(new)
        temp.chmod(path.stat().st_mode & 0o777)
        os.replace(temp,path)

def training_config(text):
    # Configure the derived-data root only for the standard dataset layout.
    section = re.search(r'(?ms)^\[data\][ \t]*\n(.*?)(?=^\[|\Z)',text)
    if section:
        body = section.group(1)
        standard_data = not re.search(r'(?m)^\s*dataset_dir\s*=',body) or re.search(r'(?m)^\s*dataset_dir\s*=\s*["\']data["\']',body)
        if not re.search(r'(?m)^\s*prepared_dir\s*=',body) and standard_data:
            text = text[:section.start(1)]+'prepared_dir = "prepared"\n'+text[section.start(1):]
    text = text.replace('../models/diffmath/math.safetensors','math.safetensors')
    return text

if training.is_dir():
    for path in training.glob('*.toml'):
        if path.name != 'cubecl.toml':
            update(path,training_config)

def service_config(text):
    for old,new in [
        ('"State/','"state/'),("'State/","'state/"),
        ('"Models/','"ml/'),("'Models/","'ml/"),
        ('"ml/models/','"ml/'),("'ml/models/","'ml/"),
    ]:
        text=text.replace(old,new)
    return text

update(root/'notability-mcp.toml',service_config)
db_path=root/'state/state.sqlite3'
if db_path.is_file():
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("UPDATE metadata SET value=? WHERE key='identity' AND value=?",(new_identity,old_identity))
        db.commit()

for folder in ('notability','processed','authoring/exports','assets','state','ml/scrawler','ml/scrawler/styles','ml/parakeet','ml/diffmath/data','ml/diffmath/prepared','ml/diffmath/runs'):
    (root/folder).mkdir(parents=True,exist_ok=True)
print("Migration complete. Existing checkpoints, backup notes and processing state preserved.")
print("Review custom absolute paths in TOMLs and regenerate service manifests before restarting.")
PY
