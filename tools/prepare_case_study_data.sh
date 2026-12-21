#!/usr/bin/env bash
# Package ImageNet validation and distilled image folders for the case studies.
# Set DD_BENCH_ROOT and DD_COLLECTION. IMAGENET_VAL and SCDD_ZIP override the inputs.
# Requires pyarrow. Each output tar is checked for class and image counts.
set -euo pipefail
ROOT=${DD_BENCH_ROOT:?set DD_BENCH_ROOT}; COLL=${DD_COLLECTION:?set DD_COLLECTION (a local copy of the public DatasetDistillationCollection)}
VAL=${IMAGENET_VAL:-${DD_DATA_ROOT:-$ROOT/data/raw}/imagenet/val}; OUT=$ROOT/data/case_studies; CODE=$(cd "$(dirname "$0")/.." && pwd); mkdir -p "$OUT"
PY=${DD_PYTHON:-python}
for m in CVDD GVBSM SRe2L WMDD SCDD; do
  if [ "$m" = SCDD ] && [ -n "${SCDD_ZIP:-}" ]; then continue; fi
  [ -f "$OUT/${m}_imagenet_ipc50.tar" ] && { echo "have $OUT/${m}_imagenet_ipc50.tar"; continue; }
  "$PY" "$CODE/tools/collection_to_folder.py" --collection "$COLL" --method $m --dataset ImageNet-1K --ipc 50 --out "$OUT/${m}_imagenet_ipc50" --tar-only
done
ZIP=${SCDD_ZIP:-}
if [ ! -f "$OUT/SCDD_imagenet_ipc50.tar" ]; then
  [ -f "$ZIP" ] || { echo "SC-DD release not found at $ZIP (Google Drive link in the SCDD folder of github.com/VILA-Lab/SRe2L)"; exit 1; }
  "$PY" - "$ZIP" "$OUT/SCDD_imagenet_ipc50.tar" <<'PY'
import io, sys, tarfile, zipfile
zf = zipfile.ZipFile(sys.argv[1]); n = 0
with tarfile.open(sys.argv[2], "w") as tf:   # the zip's one top folder becomes SCDD_imagenet_ipc50/
    for m in zf.infolist():
        if m.is_dir() or m.filename.startswith("__MACOSX"): continue
        parts = m.filename.split("/")[1:]; data = zf.read(m)
        info = tarfile.TarInfo("SCDD_imagenet_ipc50/" + "/".join(parts)); info.size = len(data); info.mode = 0o644
        tf.addfile(info, io.BytesIO(data)); n += 1
print("SCDD ImageNet-1K IPC 50:", n, "images ->", sys.argv[2])
PY
fi
if [ ! -f "$OUT/imagenet_val.tar" ]; then
  [ -d "$VAL" ] || { echo "ImageNet-1K validation folder not found at $VAL"; exit 1; }
  tar --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -cf "$OUT/imagenet_val.tar.tmp" \
      -C "$VAL" --transform 's,^\.,imagenet_val,' .
  mv "$OUT/imagenet_val.tar.tmp" "$OUT/imagenet_val.tar"
  echo "packed $OUT/imagenet_val.tar"
fi
"$PY" - "$OUT" <<'PY'
import os, sys, tarfile, collections
out = sys.argv[1]
for name, classes, per in [("CVDD_imagenet_ipc50", 1000, 50), ("GVBSM_imagenet_ipc50", 1000, 50), ("SRe2L_imagenet_ipc50", 1000, 50),
                           ("WMDD_imagenet_ipc50", 1000, 50), ("SCDD_imagenet_ipc50", 1000, 50), ("imagenet_val", 1000, 50)]:
    c = collections.Counter()
    with tarfile.open(os.path.join(out, name + ".tar")) as tf:
        for m in tf:
            if m.isfile():
                parts = m.name.split("/")
                if len(parts) < 3 or parts[0] != name:
                    raise ValueError(f"unexpected archive member in {name}.tar: {m.name}")
                c[parts[1]] += 1
    ok = len(c) == classes and set(c.values()) == {per}
    print(f"{name}: {len(c)} class folders, {sum(c.values())} images, {min(c.values())} to {max(c.values())} per class" + ("" if ok else "  <- UNEXPECTED"))
    assert ok, name
PY
echo "case-study inputs ready under $OUT"
