#!/usr/bin/env python3
"""Python port of Jilong's filter_fastq (C++, filter_fastq.cpp and filter_fastq_exactmatch.cpp in this folder).

Keeps the read pairs whose cell barcode (read 1, first 16 bases by default) matches a barcode list:
  - distance 0  -> exact match only (= filter_fastq_exactmatch)
  - distance > 0 -> closest barcode by Hamming distance, kept if distance <= threshold (= filter_fastq)
    * uniquematch true: drop barcodes that tie between several list barcodes
    * correctbarcode true: replace the read's barcode by the matched list barcode in the read-1 output
Read 2 is kept for the same read names as read 1. Same arguments and printed summary as the C++ version.

usage (same order as run.sh):
  filter_fastq.py read1.fastq[.gz] read2.fastq[.gz] barcodes.txt out1.fastq[.gz] out2.fastq[.gz] \
                  distance correctbarcode(true|false) uniquematch(true|false) [--bc-start 0 --bc-len 16]
--bc-len 41 = filter_fastq_v2, --bc-len 32 = filter_fastq_v3. Barcode list: one per line, '-1' suffix ignored.

Differences from the C++ code (none change which reads are kept for barcodes of the list's length):
  - gzipped input / output is accepted (extension .gz);
  - the barcode search is vectorised (numpy) and cached per distinct read barcode, as the C++ caches it;
  - read 2 is matched by read name like the C++ code (a set of kept names), so the two files need not be in the same order.
"""
import argparse, gzip, sys, time
from collections import Counter
import numpy as np


def op(path, mode):
    return gzip.open(path, mode + "t") if path.endswith(".gz") else open(path, mode)


def fastq(fh):
    while True:
        h = fh.readline()
        if not h:
            return
        s, p, q = fh.readline(), fh.readline(), fh.readline()
        yield h.rstrip("\n"), s.rstrip("\n"), p.rstrip("\n"), q.rstrip("\n")


def main():
    a = argparse.ArgumentParser()
    for n in ("read1", "read2", "barcodes", "out1", "out2"):
        a.add_argument(n)
    a.add_argument("distance", type=int); a.add_argument("correctbarcode"); a.add_argument("uniquematch")
    a.add_argument("--bc-start", type=int, default=0); a.add_argument("--bc-len", type=int, default=16)
    x = a.parse_args()
    print(time.ctime())
    wl = [l.rstrip("\n").split("-")[0] for l in op(x.barcodes, "r")]
    wl = [b for b in wl if b]
    exact = set(wl)
    L = x.bc_len
    # numeric whitelist for vectorised Hamming distance over the first min(L, len) bases (as the C++ min-length rule)
    W = np.array([list(b[:L].ljust(L, "\0")) for b in wl], dtype="U1").view(np.uint32).reshape(len(wl), L) if x.distance > 0 else None
    wlen = np.array([min(len(b), L) for b in wl]) if x.distance > 0 else None
    cache, mult, distcou = {}, {}, Counter()
    keep_names = set(); n = k = k1 = 0
    with op(x.read1, "r") as f, op(x.out1, "w") as o:
        for h, s, p, q in fastq(f):
            n += 1
            bc = s[x.bc_start:x.bc_start + L]
            if x.distance == 0:
                if bc not in exact:
                    continue
                o.write(f"{h}\n{s}\n{p}\n{q}\n"); keep_names.add(h.split(" ")[0]); k += 1
                continue
            if bc not in cache:
                if bc in exact:                                   # C++ stops at the first exact hit
                    cache[bc], mult[bc] = bc, 1; distcou[0] += 1
                else:
                    v = np.array(list(bc.ljust(L, "\0")), dtype="U1").view(np.uint32)
                    m = np.minimum(wlen, len(bc))
                    diff = (W != v) & (np.arange(L)[None, :] < m[:, None])
                    d = diff.sum(1); md = int(d.min()); cnt = int((d == md).sum())
                    distcou[md] += 1
                    hit = wl[int(np.argmax(d == md))]
                    if md <= x.distance and (x.uniquematch != "true" or cnt == 1):
                        cache[bc], mult[bc] = hit, cnt
                    else:
                        cache[bc], mult[bc] = None, 0
            m = cache[bc]
            if m is None:
                continue
            s2 = (m + s[x.bc_start + L:]) if x.correctbarcode == "true" and x.bc_start == 0 else s
            o.write(f"{h}\n{s2}\n{p}\n{q}\n"); keep_names.add(h.split(" ")[0]); k += 1
            if mult[bc] > 1:
                k1 += 1
    print(f"Total reads: {n}")
    print(f"Unique matched reads: {k - k1}")
    print(f"Percentage of unique matched reads: {100 * (k - k1) / max(n, 1):.6f}")
    if x.distance > 0:
        print(f"Multiple matched reads: {k1}")
        print(f"Percentage of multiple matched reads: {100 * k1 / max(n, 1):.6f}")
    with op(x.read2, "r") as f, op(x.out2, "w") as o:
        for h, s, p, q in fastq(f):
            if h.split(" ")[0] in keep_names:
                o.write(f"{h}\n{s}\n{p}\n{q}\n")
    for d, c in distcou.items():
        print(f"{d}: {c}")
    print(time.ctime())


if __name__ == "__main__":
    sys.exit(main())
