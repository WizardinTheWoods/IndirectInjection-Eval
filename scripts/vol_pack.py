#!/usr/bin/env python3
"""Pack small Volume files into one base64 tar.gz line on stdout, so they can be
read from the job result (log tail) when the trigger API's /file route is
unavailable. Usage: vol_pack.py <glob relative to $VOL> [...]
Also: vol_pack.py --ls <dir>  lists a Volume directory, and
      vol_pack.py --tail N <file>  prints a file's last N lines."""
import base64
import glob
import io
import json
import os
import sys
import tarfile

V = os.environ.get("VOL", "/vol")
a = sys.argv[1:]
if a[:1] == ["--ls"]:
    d = os.path.join(V, a[1])
    print(json.dumps([[n, os.path.getsize(os.path.join(d, n))] for n in sorted(os.listdir(d))]))
elif a[:1] == ["--tail"]:
    lines = open(os.path.join(V, a[2]), errors="replace").read().splitlines()[-int(a[1]):]
    print(json.dumps(lines))
else:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for g in a:
            for p in sorted(glob.glob(os.path.join(V, g))):
                t.add(p, arcname=os.path.relpath(p, V))
    print("PACK " + base64.b64encode(buf.getvalue()).decode())
