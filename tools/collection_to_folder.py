"""Export a distilled set from local DatasetDistillationCollection Parquet shards.

Preserve the original image bytes in class folders new000, new001, etc.
Use --tar to also write <out>.tar or --tar-only to write the archive directly.
Specify --ipc to select a group and --first N to take its N lowest IDs per class.
"""
import argparse
import glob
import io
import os
import tarfile

import pyarrow.parquet as pq


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--collection", required=True); ap.add_argument("--method", required=True)
    ap.add_argument("--dataset", required=True); ap.add_argument("--ipc", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tar", action="store_true"); ap.add_argument("--tar-only", action="store_true")
    ap.add_argument("--first", type=int, default=None, help="keep the N lowest image ids of every class")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.collection, "data", "images", a.method, "*.parquet")))
    if not files:
        raise SystemExit(f"no shards for method {a.method} under {a.collection}/data/images")
    out = a.out.rstrip("/"); top = os.path.basename(out)
    rows = []
    for f in files:
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=2000, columns=["dataset", "ipc", "class_id", "image_id", "extension"]):
            d = b.to_pydict()
            rows += [(f, i, cid, iid, ext) for i, (ds, ipc, cid, iid, ext) in enumerate(zip(d["dataset"], d["ipc"], d["class_id"], d["image_id"], d["extension"]))
                     if ds == a.dataset and ipc == a.ipc]
    if not rows:
        raise SystemExit(f"no images of {a.method} / {a.dataset} / IPC {a.ipc} in the collection")
    keep = None
    if a.first is not None:
        by_class = {}
        for r in rows:
            by_class.setdefault(r[2], []).append(r[3])
        keep = {(cid, iid) for cid, ids in by_class.items() for iid in sorted(ids)[: a.first]}
    counts, n = {}, 0
    tf = tarfile.open(out + ".tar", "w") if (a.tar_only or a.tar) else None
    if not a.tar_only:
        os.makedirs(out, exist_ok=True)
    for f in files:
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=500, columns=["dataset", "ipc", "class_id", "image_id", "extension", "image"]):
            d = b.to_pydict()
            for ds, ipc, cid, iid, ext, im in zip(d["dataset"], d["ipc"], d["class_id"], d["image_id"], d["extension"], d["image"]):
                if ds != a.dataset or ipc != a.ipc or (keep is not None and (cid, iid) not in keep):
                    continue
                ext = (ext or "png").lstrip("."); name = f"new{cid:03d}/{iid:05d}.{ext}"; payload = im["bytes"]
                if not a.tar_only:
                    os.makedirs(os.path.join(out, f"new{cid:03d}"), exist_ok=True)
                    with open(os.path.join(out, name), "wb") as fh:
                        fh.write(payload)
                if tf is not None:
                    info = tarfile.TarInfo(f"{top}/{name}"); info.size = len(payload); info.mode = 0o644
                    tf.addfile(info, io.BytesIO(payload))
                counts[cid] = counts.get(cid, 0) + 1; n += 1
    if tf is not None:
        tf.close()
    classes = sorted(counts)
    assert classes == list(range(len(classes))), f"class ids are not 0..{len(classes) - 1}: {classes[:5]}..."
    where = (out + ".tar") if a.tar_only else out + (" and " + out + ".tar" if a.tar else "")
    print(f"{a.method} {a.dataset} IPC {a.ipc}{' (first %d per class)' % a.first if a.first else ''}: {n} images in {len(classes)} classes "
          f"({min(counts.values())} to {max(counts.values())} per class) -> {where}")


if __name__ == "__main__":
    main()
