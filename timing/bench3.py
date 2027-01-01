"""One side of the comparison in a fresh process, run from a tree root: python - LABEL cpu|cuda|mps eager|compiled GROUP < bench3.py
GROUP: large | small | other (the other callers of the shared matrix helper). Prints one JSON line of medians in ms."""
import sys, time, json, statistics as st, torch, kornia, os
import kornia.geometry.transform as T, kornia.geometry.conversions as C
label, dev, how, group = sys.argv[1:5]; assert os.path.dirname(os.path.dirname(kornia.__file__)) == os.getcwd()
if dev == "cpu": torch.set_num_threads(8)
sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(dev, lambda: None); g = torch.Generator().manual_seed(0); gpu = dev != "cpu"
def mats(B, d=3):
    m = torch.eye(d).repeat(B, 1, 1) + torch.randn(B, d, d, generator=g) * .02; m[:, d - 1] = torch.randn(B, d, generator=g) * 1e-4; m[:, d - 1, d - 1] = 1; return m.to(dev)
cases = []
if group != "other":
    S = ([(1, 3, 256), (8, 3, 256), (32, 3, 256), (8, 3, 512)] + ([(32, 3, 512), (8, 3, 1024)] if gpu else [(2, 3, 1024)])) if group == "large" else [(1, 3, 64), (2, 3, 256), (256, 1, 32), (1024, 1, 32), (2048, 1, 32), (1024, 3, 64)]
    for B, c, H in S:
        x, M = torch.rand(B, c, H, H, generator=g).to(dev), mats(B)
        for tr in (0, 1): cases.append((f"{'fwd+bwd' if tr else 'fwd'} | {B}x{c}x{H}", lambda a, m, H=H: T.warp_perspective(a, m, (H, H)), x, M, tr))
else:
    for B in (1, 8, 256):
        x, v, M, M4 = torch.rand(B, 3, 64, 64, generator=g).to(dev), torch.rand(B, 1, 8, 16, 16, generator=g).to(dev), mats(B), mats(B, 4)
        for n, f, a, m in (("normalize_homography", lambda a, m: C.normalize_homography(m, (64, 64), (64, 64)), x, M), ("denormalize_homography", lambda a, m: C.denormalize_homography(m, (64, 64), (64, 64)), x, M),
                           ("warp_affine 64", lambda a, m: T.warp_affine(a, m[:, :2], (64, 64)), x, M), ("warp_affine3d 8x16x16", lambda a, m: T.warp_affine3d(a, m[:, :3], (8, 16, 16)), v, M4)):
            cases.append((f"{n} | B={B}", f, a, m, 1))
r = {}
for name, f, x, M, tr in cases:
    if how == "compiled": torch.compiler.reset(); f = torch.compile(f, fullgraph=True)
    def once():
        a, m = (x, M.clone().requires_grad_()) if tr and "homography" in name else (x.clone().requires_grad_(), M.clone().requires_grad_()) if tr else (x, M)
        sync(); t = time.perf_counter(); o = f(a, m)
        if tr: o.sum().backward()
        sync(); return time.perf_counter() - t
    for _ in range(5): once()
    v, t0 = [], time.time()
    while (time.time() - t0 < .6 and len(v) < 2000) or len(v) < 7: v.append(once())
    mem = 0
    if dev == "cuda": torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); b0 = torch.cuda.memory_allocated(); once(); mem = (torch.cuda.max_memory_allocated() - b0) / 2**20
    r[name] = [st.median(v) * 1e3, mem]
print(json.dumps(dict(label=label, dev=dev, how=how, group=group, r=r)))
