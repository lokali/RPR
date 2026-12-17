#!/usr/bin/env python
"""Split the "needs an MSA" protein list into N equal FASTA chunks for array jobs.

WHAT THIS REPRODUCES
--------------------
  <root>/finetune/peptide_ft6/v7_msa_chunks/chunk_0.fasta .. chunk_19.fasta
  -- 396 target proteins that had no alignment yet at v7, split into 20 chunks of
  20/20/.../19 sequences (16 chunks of 20, then 4 of 19).  Each chunk is handed to
  one task of the colabfold/mmseqs array job (``submit_msa_v7.sh``), which writes
  its alignments to the sibling ``v7_msa_chunks/out_<k>/`` directories.

INPUTS
------
  <root>/finetune/peptide_ft6/v7_need_msa.json  JSON list of 396 protein sequences
  (``--input`` also accepts a FASTA, e.g. the older
  <root>/finetune/peptide_ft6/need_msa.fasta, which is the 1,758-sequence v6 list;
  sequences are then taken from the file in the order they appear.)

HEADER CONVENTION
-----------------
  >{prefix}_{sha1(sequence)[:10]}    prefix "v7" for v7_msa_chunks,
                                     prefix "p6" for the v6 need_msa.fasta
  The hash is over the raw sequence string, so the same protein always lands on
  the same alignment file name and chunks can be regenerated independently of
  their order.

CHUNKING
--------
  Contiguous blocks, sizes ceil/floor balanced exactly like numpy.array_split:
  the first ``N % k`` chunks get one extra sequence.  The published chunk sizes
  (16x20 + 4x19 = 396) match that rule.

KNOWN DEVIATION (verified, see --verify output)
-----------------------------------------------
  The published chunks hold the same 396 sequences as v7_need_msa.json and the
  same per-chunk sizes, but a *different* assignment of sequences to chunks: the
  original one-off command enumerated the sequences out of an unordered Python
  set, whose iteration order depends on per-process string hash randomisation and
  cannot be reproduced.  Because every chunk is aligned independently and the
  outputs are keyed by the sha1 header, the assignment is immaterial -- the union,
  the headers and the chunk sizes are what downstream steps depend on, and those
  match exactly.  This script uses input order, which is deterministic.

VERIFY
------
  PY=<root>/../conda/envs/boltz/bin/python
  $PY 20_chunk_msa_fasta.py --verify
  $PY 20_chunk_msa_fasta.py --out-dir /tmp/v7_msa_chunks        # write a copy
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

DEFAULT_ROOT = "./rpr_work"


def read_sequences(path: str):
    """Sequences in file order, from a JSON list of strings or from a FASTA."""
    if path.endswith(".json"):
        obj = json.load(open(path))
        if isinstance(obj, dict):          # {name: seq} or {name: {...}}
            obj = [v if isinstance(v, str) else v["protein_seq"] for v in obj.values()]
        return list(obj)
    seqs, cur = [], []
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur)); cur = []
        elif line:
            cur.append(line)
    if cur:
        seqs.append("".join(cur))
    return seqs


def header(seq: str, prefix: str) -> str:
    return f"{prefix}_{hashlib.sha1(seq.encode()).hexdigest()[:10]}"


def split_sizes(n: int, k: int):
    """numpy.array_split sizes: the first n % k chunks carry one extra element."""
    base, extra = divmod(n, k)
    return [base + 1] * extra + [base] * (k - extra)


def build(seqs, k: int, prefix: str):
    """-> {chunk index: fasta bytes}, in input order."""
    out, at = {}, 0
    for i, size in enumerate(split_sizes(len(seqs), k)):
        block = seqs[at:at + size]
        at += size
        out[i] = "".join(f">{header(s, prefix)}\n{s}\n" for s in block).encode()
    assert at == len(seqs), "sequences lost while chunking"
    return out


def _parse(blob: bytes):
    lines = blob.decode().split("\n")
    return [(lines[i][1:], lines[i + 1])
            for i, l in enumerate(lines) if l.startswith(">")]


def verify(root: str, chunks, k: int, chunk_dir: str, prefix: str) -> bool:
    ok = True
    mine, disk = {}, {}
    for i in range(k):
        path = os.path.join(chunk_dir, f"chunk_{i}.fasta")
        if not os.path.exists(path):
            print(f"chunk_{i}.fasta MISSING on disk"); ok = False; continue
        mine[i] = _parse(chunks[i])
        disk[i] = _parse(open(path, "rb").read())

    if not ok:
        print("VERIFY: FAIL"); return False

    size_ok = all(len(mine[i]) == len(disk[i]) for i in range(k))
    union_ok = ({h for v in mine.values() for h, _ in v}
                == {h for v in disk.values() for h, _ in v})
    seq_ok = ({s for v in mine.values() for _, s in v}
              == {s for v in disk.values() for _, s in v})
    hash_ok = all(h == header(s, prefix) for v in disk.values() for h, s in v)
    same_assignment = all(mine[i] == disk[i] for i in range(k))

    print(f"chunks on disk            : {k}")
    print(f"sequences (mine / disk)   : {sum(len(v) for v in mine.values())} / "
          f"{sum(len(v) for v in disk.values())}")
    print(f"per-chunk sizes identical : {'yes' if size_ok else 'NO'} "
          f"({[len(disk[i]) for i in range(k)]})")
    print(f"union of ids identical    : {'yes' if union_ok else 'NO'}")
    print(f"union of sequences same   : {'yes' if seq_ok else 'NO'}")
    print(f"published headers are     : {'sha1(seq)[:10]' if hash_ok else 'NOT sha1(seq)[:10]'}")
    print(f"same sequence->chunk map  : {'yes' if same_assignment else 'no'}")
    if not same_assignment:
        print("    ^ expected: the published chunks were enumerated out of an "
              "unordered set,\n      so their per-chunk membership is not "
              "reproducible.  Set-for-set match only.")
    ok = size_ok and union_ok and seq_ok and hash_ok
    print("VERIFY: PASS (set for set)" if ok else "VERIFY: FAIL")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--input", default=None,
                    help="default <root>/finetune/peptide_ft6/v7_need_msa.json")
    ap.add_argument("--chunk-dir", default=None,
                    help="published chunks to verify against; default "
                         "<root>/finetune/peptide_ft6/v7_msa_chunks")
    ap.add_argument("--chunks", type=int, default=20, help="number of chunks")
    ap.add_argument("--prefix", default="v7", help="FASTA id prefix")
    ap.add_argument("--out-dir", default=None, help="write chunk_<k>.fasta here")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)

    p6 = os.path.join(args.root, "finetune", "peptide_ft6")
    src = args.input or os.path.join(p6, "v7_need_msa.json")
    chunk_dir = args.chunk_dir or os.path.join(p6, "v7_msa_chunks")

    seqs = read_sequences(src)
    print(f"read {len(seqs)} sequences from {src}")
    chunks = build(seqs, args.chunks, args.prefix)

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        for i, blob in chunks.items():
            dst = os.path.join(args.out_dir, f"chunk_{i}.fasta")
            with open(dst, "wb") as fh:
                fh.write(blob)
        print(f"wrote {len(chunks)} chunks to {args.out_dir}")

    if args.verify:
        return 0 if verify(args.root, chunks, args.chunks, chunk_dir, args.prefix) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
