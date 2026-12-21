"""Find the 9 IF sheet in a photo: one transform (shift, rotation, scale) to a reference
sheet, by ECC alignment against an average template of training photos.
Two passes: quarter size (coarse, several starts) then half size (fine)."""
import numpy as np, cv2

SIZE = (1800, 1350)          # reference photo size (w, h)


def prep(img, ds):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
    g = cv2.resize(g, None, fx=ds, fy=ds, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    hp = g - cv2.GaussianBlur(g, (0, 0), 32 * ds)     # remove lighting / vignette, keep print and bands
    return (hp / (hp.std() + 1e-6)).astype(np.float32)


def sheet_mask(canon_quads, shape, ds):
    """Template area used for matching: the printed sheet around the 9 samples (not the photo frame)."""
    x0, y0 = canon_quads.min(0) - (60, 150)
    x1, y1 = canon_quads.max(0) + (60, 60)
    m = np.zeros(shape, np.uint8)
    m[int(y0 * ds):int(y1 * ds), int(x0 * ds):int(x1 * ds)] = 1
    return m


def _ecc(t, g, W0, mask, iters):
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-6)
    return cv2.findTransformECC(t, g, W0, cv2.MOTION_AFFINE, crit, mask, 5)


def find(img, templates, masks):
    """templates/masks: {0.25: ..., 0.5: ...}. Returns 2x3 M (reference -> photo, full size) and the match score."""
    img = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA) if img.shape[1::-1] != SIZE else img
    g = prep(img, 0.25)
    best = None
    for dx in (0, -6, 6):
        for dy in (0, -6, 6):
            W0 = np.eye(2, 3, dtype=np.float32); W0[0, 2], W0[1, 2] = dx, dy
            try:
                cc, Wf = _ecc(templates[0.25], g, W0, masks[0.25], 200)
            except cv2.error:
                continue
            if best is None or cc > best[0]:
                best = (cc, Wf)
            if cc > 0.6:
                break
        if best and best[0] > 0.6:
            break
    if best is None:
        raise ValueError("sheet not found")
    W = best[1].copy(); W[:, 2] *= 2                          # quarter -> half size
    try:
        cc, W = _ecc(templates[0.5], prep(img, 0.5), W, masks[0.5], 100)
    except cv2.error:
        cc = best[0]
    M = W.copy(); M[:, 2] *= 2
    return M, float(cc)
