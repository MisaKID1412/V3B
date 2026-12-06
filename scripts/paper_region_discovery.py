"""Build source-traceable regions on the reliable observed atlas for the paper route."""
import json
from pathlib import Path
import cv2
import numpy as np

from paper_regions import cluster_materials, select_regions


def candidate_windows(label, labels, score_map, minimum, min_purity):
    """Search geometrically spaced squares; include boxes aligned to narrow components."""
    h, w = labels.shape
    material = (labels == label).astype(np.uint8)
    observed = (labels >= 0).astype(np.uint8)
    target = cv2.integral(material, sdepth=cv2.CV_64F)
    total = cv2.integral(observed, sdepth=cv2.CV_64F)
    quality = cv2.integral(score_map * material, sdepth=cv2.CV_64F)
    n, _, stats, _ = cv2.connectedComponentsWithStats(material, connectivity=8)
    components = [s for s in stats[1:n] if s[cv2.CC_STAT_AREA] >= minimum]
    if not components:
        return []
    windows = {}
    min_side = int(np.ceil(np.sqrt(minimum)))
    def score_squares(y, x, side):
        def sums(v):
            return v[y+side, x+side] - v[y, x+side] - v[y+side, x] + v[y, x]
        support = sums(target)
        obs = sums(total)
        purity = support / np.maximum(obs, 1)
        score = sums(quality) * purity
        return score, (support >= minimum) & (obs > 0), purity

    # Rank square proposals by cumulative evidence quality. Retain spatially
    # separated candidates at each scale before the exact component and NMS tests.
    sizes = []
    side = min(512, h, w)
    while side >= min_side:
        sizes.append(side)
        if side == min_side:
            break
        side = max(min_side, int(side * 0.75))
    for side in sizes:
        stride = max(4, side // 6)
        xs = np.unique(np.r_[np.arange(0, w-side+1, stride), w-side])
        ys = np.unique(np.r_[np.arange(0, h-side+1, stride), h-side])
        y, x = ys[:, None], xs[None, :]
        score, eligible, purity = score_squares(y, x, side)
        # Score the qualifying windows only. An empty or weakly mixed window
        # cannot displace a qualifying one during local top-window selection.
        score = np.where(eligible & (purity >= min_purity), score, -np.inf)
        for _ in range(12):
            iy, ix = np.unravel_index(np.argmax(score), score.shape)
            best = score[iy, ix]
            if not np.isfinite(best):
                break
            yy, xx = int(ys[iy]), int(xs[ix])
            windows[(yy, xx, side)] = float(best)
            score[(np.abs(y-yy) < side/2) & (np.abs(x-xx) < side/2)] = -np.inf
    for left, top, width, height, _ in components:
        side = min(512, h, w, max(min_side, int(width), int(height)))
        y = int(np.clip(top + (height-side)//2, 0, h-side))
        x = int(np.clip(left + (width-side)//2, 0, w-side))
        score, eligible, purity = score_squares(y, x, side)
        if eligible and purity >= min_purity:
            windows[(y, x, side)] = float(score)
    return [(label, y, x, s, s, weight) for (y, x, s), weight in windows.items()]


def discover_paper_regions(face, image, masks):
    config_file = Path(__file__).resolve().parents[1] / "experiments/paper_configuration/paper_config.json"
    cfg = json.loads(config_file.read_bytes())["paper_regions"]
    rgb = np.asarray(np.clip(image * 255, 0, 255), dtype=np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    reliable = np.where(masks["source"] | masks["high"], masks["reliability"], 0.0)
    labels = cluster_materials(lab, reliable, face, cfg)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    edges = np.minimum(np.hypot(gx, gy) / 255.0, 1.0)
    saturation = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1] / 255.0
    score_map = reliable * (0.75 + 0.25 * edges) * masks["mask_boundary_trust"]
    score_map *= np.minimum(1, masks["valid_count"] / 3) * np.minimum(1, masks["footprint_area"])
    score_map = score_map.astype(np.float32)
    candidates, clusters = [], []
    for label in np.unique(labels[labels >= 0]):
        label = int(label)
        windows = candidate_windows(label, labels, score_map, cfg["min_region_pixels"], cfg["min_purity"])
        selected = select_regions(labels, windows, cfg).get(label, [])
        if not selected:
            continue
        material_mask = labels == label
        mean_lab = np.median(lab[material_mask], axis=0)
        edge = float(np.mean(edges[material_mask]))
        sat = float(np.mean(saturation[material_mask]))
        exemplars = []
        for window in selected:
            y, x, side, _ = window["box"]
            exemplars.append(dict(box=(y, x, side), score=window["score"], mean_lab=mean_lab,
                                  edge_mean=edge, sat_mean=sat, material_purity=window["purity"],
                                  connected_material_pixels=window["area"]))
        candidates.extend(exemplars)
        clusters.append(dict(items=exemplars, representative=exemplars[0], score=exemplars[0]["score"],
                             mean_lab=mean_lab, edge_mean=edge, sat_mean=sat, material_mask=material_mask,
                             material_fraction=np.count_nonzero(material_mask)/np.count_nonzero(labels >= 0),
                             discovery_index=label))
    return candidates, clusters
