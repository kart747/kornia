"""python bench3_table.py OUT: branch / base per case (median of the per-round ratios, range) next to base / base."""
import sys, json, collections, statistics as st
D = collections.defaultdict(lambda: collections.defaultdict(list))
for l in open(sys.argv[1]):
    j = json.loads(l)
    for k, v in j["r"].items(): D[j["dev"], j["how"], j["group"], k][j["label"]].append(v)
for k, d in D.items():
    n = min(len(d[s]) for s in ("base", "branch", "again")); q = lambda s: [d[s][i][0] / d["base"][i][0] for i in range(n)]; b, a = q("branch"), q("again")
    print(f"{' '.join(k[:2]):13s} {k[3]:34s} base {st.median(v[0] for v in d['base']):8.2f} ms  branch {st.median(b):.2f} [{min(b):.2f}-{max(b):.2f}]  base again {st.median(a):.2f} [{min(a):.2f}-{max(a):.2f}]  mem {d['branch'][0][1]:.0f}/{d['base'][0][1]:.0f} MiB  n={n}")
