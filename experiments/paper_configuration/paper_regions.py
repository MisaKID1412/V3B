"""Reference implementation of Secs. 3.2.3, 3.3.2 and 3.4.1 of the paper.

Inputs are surface dimensions in reconstruction units, normals in a shared frame,
and an OpenCV-encoded 8-bit Lab atlas with reliability and upstream candidate
scores.
Run `python paper_regions.py --self-test` or use the individual array functions.
"""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np


def atlas_size(room, face, width, height, config, min_wall_width=None):
    """Return the face raster dimensions after rounding and applying the atlas size cap."""
    if not all(math.isfinite(n) and n > 0 for n in (width, height)):
        raise ValueError('Surface dimensions must be finite and positive')
    density = config['atlas_density_by_room'][room]
    if min_wall_width is None:
        min_wall_width = 512 if room == 'room_O' else 64
    minimum = min_wall_width if face.startswith('wall_') else 512
    w = max(minimum, math.ceil(density * width))
    h = max(512, math.ceil(density * height))
    scale = min(1, config['atlas_max_side_px'] / max(w, h))
    return max(8, round(w * scale)), max(8, round(h * scale))


def gate_observations(depth_normal, surface_normal, view_weights, config):
    """Reject by unsigned local normal agreement; preserve accepted upstream view weights."""
    local = np.asarray(depth_normal, dtype=float)
    surface = np.asarray(surface_normal, dtype=float)
    if local.shape[-1] != 3 or surface.shape[-1] != 3:
        raise ValueError('Normals must have three components in a common frame')
    scale = np.linalg.norm(local, axis=-1) * np.linalg.norm(surface, axis=-1)
    dot = np.abs(np.sum(local * surface, axis=-1))
    ok = (scale > 0) & np.isfinite(scale) & np.isfinite(dot)
    accepted = ok & (dot >= scale * config['normal_abs_cos_min'])
    weights = np.broadcast_to(np.asarray(view_weights, dtype=float), accepted.shape)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('View weights must be finite and nonnegative')
    return accepted, np.where(accepted, weights, 0.0)


def admit_observations(data, config):
    """Apply §3.3.2 Eq. (5) plus the unsigned local normal gate to one room.

    All depths, point_to_plane and post_room_height use the same reconstruction
    units. point_to_plane may be signed: its absolute value is compared to tau_s.
    upstream_valid is the conjunction of image bounds, mask and confidence tests.
    Input normals share a coordinate frame; a single face normal may broadcast.
    view_weight is supplied by the caller and can be exactly zero for an accepted
    observation. Individual diagnostic gates are returned even if another fails.
    """
    upstream = np.asarray(data['upstream_valid'])
    if upstream.dtype != np.bool_:
        raise ValueError('upstream_valid must be a boolean array')
    mesh, observed, plane = [np.asarray(data[key], dtype=float) for key in
                             ('mesh_depth', 'observed_depth', 'point_to_plane')]
    if any(item.shape != upstream.shape for item in (mesh, observed, plane)):
        raise ValueError('mesh_depth, observed_depth and point_to_plane must match upstream_valid')
    height = np.asarray(data['post_room_height'], dtype=float)
    if height.ndim != 0 or not np.isfinite(height) or height <= 0:
        raise ValueError('post_room_height must be one finite positive scalar per room')
    geometry = config['geometry']
    scale = float(height) / geometry['reference_height']
    depth_tol = geometry['base_abs_depth_tolerance'] * scale + geometry['relative_depth_coefficient'] * observed
    valid_depths = np.isfinite(observed) & np.isfinite(mesh) & (observed > 0) & (mesh > 0)
    # Written as an inclusive interval to accept an exactly representable upper/lower endpoint.
    with np.errstate(invalid='ignore'):
        depth_ok = valid_depths & (mesh >= observed - depth_tol) & (mesh <= observed + depth_tol)
    plane_ok = np.isfinite(plane) & (np.abs(plane) <= geometry['base_point_to_plane_tolerance'] * scale)
    local = np.asarray(data['depth_normal'])
    if local.shape != (*upstream.shape, 3):
        raise ValueError('depth_normal must have observation dimensions followed by three coordinates')
    normal_ok, normal_weight = gate_observations(local, data['surface_normal'], data['view_weight'], config['paper_regions'])
    if normal_ok.shape != upstream.shape:
        raise ValueError('The broadcast surface normals must match the observation grid')
    admitted = upstream & depth_ok & plane_ok & normal_ok
    return {'accepted': admitted, 'retained_weight': np.where(admitted, normal_weight, 0.0),
            'upstream_valid': upstream, 'depth_ok': depth_ok, 'plane_ok': plane_ok, 'normal_ok': normal_ok}


def nearest(points, centers):
    labels = np.empty(len(points), dtype=np.int16)
    for start in range(0, len(points), 65536):
        block = points[start:start + 65536]
        sq = ((block[:, None] - centers[None, :]) ** 2).sum(axis=2)
        labels[start:start + len(block)] = sq.argmin(axis=1)
    return labels


def cluster_materials(lab, reliability, face, config, *, seed=0, small_fraction=0.05):
    """Weighted Lloyd clustering of positive-weight texels. Unobserved texels are -1.

    Deterministic seeded weighted k-means++, aggregation of identical Lab triplets,
    and largest-support truncation to Kmax are reconstruction choices. Feature
    scaling, the AB/L merge, 5% small-cluster default, and reassignment cost follow
    generate_chord_view_contributor_region_priors.py. An empty face raises explicitly.
    """
    lab = np.asarray(lab)
    weights = np.asarray(reliability, dtype=float)
    if lab.dtype != np.uint8 or lab.ndim != 3 or lab.shape != (*weights.shape, 3) or weights.ndim != 2:
        raise ValueError('Expected uint8 OpenCV Lab[H,W,3] and reliability[H,W]')
    if not (np.isfinite(weights).all() and (weights >= 0).all() and 0 <= small_fraction <= 1):
        raise ValueError('Invalid reliability or minimum cluster fraction')
    mask = weights > 0
    if not mask.any():
        raise ValueError('No reliable texels on this face')
    ys = np.nonzero(mask)[0]
    # Deduplication preserves exactly the weighted K-means objective on all reliable pixels.
    rgb_codes = lab[mask].astype(np.int32)
    codes = (rgb_codes[:, 0] << 16) + (rgb_codes[:, 1] << 8) + rgb_codes[:, 2]
    unique, inverse = np.unique(codes, return_inverse=True)
    inverse = inverse.ravel()
    colors = np.column_stack((unique >> 16, (unique >> 8) & 255, unique & 255)).astype(float)
    mass = np.bincount(inverse, weights=weights[mask])
    scales = np.array([45, 8, 8] if face.startswith('wall_') else [32, 10, 10])
    features = colors / scales
    rng = np.random.default_rng(seed)
    centers = [features[rng.choice(len(features), p=mass/mass.sum())]]
    best_d2 = np.full(len(features), np.inf)
    for _ in range(1, min(config['initial_clusters'], len(features))):
        best_d2 = np.minimum(best_d2, ((features - centers[-1]) ** 2).sum(axis=1))
        prob = best_d2 * mass
        centers.append(features[rng.choice(len(features), p=prob/prob.sum())])
    centers = np.array(centers)
    for _ in range(80):
        labels = nearest(features, centers)
        counts = np.bincount(labels, weights=mass, minlength=len(centers))
        new = np.stack([np.bincount(labels, weights=mass * col, minlength=len(centers)) for col in features.T], axis=1)
        new = np.divide(new, counts[:, None], out=centers.copy(), where=counts[:, None] > 0)
        change = np.linalg.norm(new - centers, axis=1).max()
        centers = new
        if change <= 0.02:
            break
    labels = nearest(features, centers)
    counts = np.bincount(labels, weights=mass, minlength=len(centers))
    centers = centers[counts > 0] * scales
    counts = counts[counts > 0]
    groups = np.arange(len(centers))
    for i, center in enumerate(centers):
        for j in range(i):
            if (np.linalg.norm(center[1:] - centers[j, 1:]) < config['merge_ab_distance']
                    and abs(center[0] - centers[j, 0]) < config['merge_L_distance']):
                groups[groups == groups[j]] = groups[i]
    merged = np.array([np.average(centers[groups == g], weights=counts[groups == g], axis=0) for g in np.unique(groups)])
    assigned = nearest(features, merged / scales)[inverse]
    support = np.bincount(assigned, minlength=len(merged))
    keep = [g for g in np.argsort(-support, kind='stable') if support[g] and support[g] >= small_fraction * len(assigned)]
    if not keep:
        keep = [int(support.argmax())]
    keep = np.array(keep[:config['max_clusters']])
    if config['min_clusters'] != 1:
        raise ValueError('This reconstruction implements Kmin=1')
    y_medians = np.array([np.median(ys[assigned == g]) if support[g] else 0 for g in range(len(merged))])
    mapping = np.zeros(len(merged), dtype=np.int16)
    for g in range(len(merged)):
        cost = (np.linalg.norm(merged[g, 1:] - merged[keep, 1:], axis=1)/8
                + 0.8 * abs(y_medians[g] - y_medians[keep])/lab.shape[0]
                + 0.2 * abs(merged[g, 0] - merged[keep, 0])/50)
        mapping[g] = int(cost.argmin())
    mapping[keep] = np.arange(len(keep))
    result = np.full(mask.shape, -1, dtype=np.int16)
    result[mask] = mapping[assigned]
    return result


def largest_component(mask):
    """Count the largest 8-connected true component using row spans."""
    parent, counts, previous = [], [], []
    runs = re.compile(rb'[^\x00]+')
    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    for row in mask:
        current, j = [], 0
        for run in runs.finditer(row.tobytes()):
            a, b = run.span()
            k = len(parent)
            parent.append(k)
            counts.append(b - a)
            while j < len(previous) and previous[j][1] < a:
                j += 1
            t = j
            while t < len(previous) and previous[t][0] <= b:
                previous_root = root(previous[t][2])
                if previous_root != k:
                    parent[previous_root] = k
                    counts[k] += counts[previous_root]
                t += 1
            current.append((a, b, k))
        previous = current
    return max((counts[i] for i in range(len(parent)) if parent[i] == i), default=0)


def _iou(a, b):
    y, x, h, w = a
    yy, xx, hh, ww = b
    overlap = max(0, min(y+h, yy+hh) - max(y, yy)) * max(0, min(x+w, xx+ww) - max(x, xx))
    return overlap / (h*w + hh*ww - overlap)


def select_regions(labels, windows, config, *, nms_iou=0.24):
    """Filter upstream scored sliding windows, in descending score order per material.

    A window is (material, y, x, height, width, score). Purity uses observed texels
    (label >= 0) as its denominator and counts texels labeled as the target
    material in its numerator. The largest connected target island gives the
    area. Larger scores win.
    """
    labels = np.asarray(labels)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError('Expected an integer label image with -1 for missing observations')
    kept = {}
    for material, y, x, h, w, score in sorted(windows, key=lambda r: -r[-1]):
        if not math.isfinite(score) or material < 0 or min(y, x) < 0 or min(h,w) <= 0 or y+h > labels.shape[0] or x+w > labels.shape[1]:
            raise ValueError('Invalid candidate window or score')
        out = kept.setdefault(int(material), [])
        box = (y, x, h, w)
        if len(out) >= config['max_candidates_per_material'] or any(_iou(p['box'], box) > nms_iou for p in out):
            continue
        local = labels[y:y+h, x:x+w]
        material_mask = local == material
        if np.count_nonzero(material_mask) < config['min_region_pixels']:
            continue
        area = largest_component(material_mask)
        purity = np.count_nonzero(material_mask) / np.count_nonzero(local >= 0)
        if area >= config['min_region_pixels'] and purity >= config['min_purity']:
            out.append({'box': box, 'area': area, 'purity': purity, 'score': float(score)})
    return {k:v for k,v in kept.items() if v}


def self_test(full_config):
    config = full_config['paper_regions']
    geometry = full_config['geometry']
    scale = 2.0
    height = geometry['reference_height'] * scale
    depth = 2.0
    depth_tol = geometry['base_abs_depth_tolerance'] * scale + geometry['relative_depth_coefficient'] * depth
    plane_tol = geometry['base_point_to_plane_tolerance'] * scale
    mesh_at = depth + depth_tol
    agree_at = config['normal_abs_cos_min']
    boundary_normal = [math.sqrt(1-agree_at**2), 0, agree_at]
    data = dict(upstream_valid=np.array([True,True,True,True,False,True,True]),
                mesh_depth=[mesh_at, np.nextafter(mesh_at,math.inf), depth, depth, depth, depth-depth_tol, depth],
                observed_depth=np.repeat(depth, 7),
                point_to_plane=[-plane_tol,0,np.nextafter(plane_tol,math.inf),0,0,plane_tol,0],
                depth_normal=np.array([boundary_normal]*3 + [[1,0,0]] + [boundary_normal]*3),
                surface_normal=[0,0,1], view_weight=[0.3,1,1,1,1,0,1], post_room_height=height)
    checks = admit_observations(data, full_config)
    assert checks['accepted'].tolist() == [True,False,False,False,False,True,True]
    assert checks['retained_weight'].tolist() == [0.3,0,0,0,0,0,1]
    for name, failed in [('depth_ok',1),('plane_ok',2),('normal_ok',3),('upstream_valid',4)]:
        assert np.flatnonzero(~checks[name]).tolist() == [failed]
    room = next(iter(config['atlas_density_by_room']))
    density = config['atlas_density_by_room'][room]
    assert atlas_size(room, 'wall_00', 2, 1, config) == (round(2*density*min(1,4096/(2*density))), round(density*min(1,4096/(2*density))))
    assert max(atlas_size(room, 'floor', 8, 4, config)) == 4096
    accepted, weights = gate_observations([[0,0,-1],[1,0,0],[0,0,0],[0,0,1]], [0,0,1], [0.2,1,1,0.001], config)
    assert accepted.tolist() == [True,False,False,True] and weights.tolist() == [0.2,0,0,0.001]
    lab = np.zeros((30, 30, 3), dtype=np.uint8)
    for i in range(12):
        lab[:,i::12] = (110+i, 100 + (i % 2)*100, 130)
    rel = np.ones(lab.shape[:2]); rel[0,0] = 0
    labels = cluster_materials(lab, rel, 'wall_00', config)
    assert set(np.unique(labels)) == {-1,0,1} and labels[0,0] == -1
    mask = np.zeros((8,8), dtype=np.int16)
    window = [(0,0,0,8,8,1)]
    assert select_regions(mask, window, config)[0][0]['area'] == 64
    mask[0,0] = 1
    assert not select_regions(mask, window, config)
    islands = np.zeros((8,9), dtype=np.int16); islands[:,4] = -1
    assert not select_regions(islands, [(0,0,0,8,9,1)], config)
    mix = np.ones((10,10),dtype=np.int16); mix[:8] = 0
    assert not select_regions(mix, [(0,0,0,10,10,1)], config)
    mix[8,:6] = 0
    assert select_regions(mix,[(0,0,0,10,10,1)],config)[0][0]['purity'] == 0.86
    mix[:9] = 0
    assert select_regions(mix,[(0,0,0,10,10,1)],config)[0][0]['purity'] == 0.9
    uniform = np.zeros((8,32),dtype=np.int16)
    wins = [(0,0,x,8,8,32-x) for x in (0,1,8,16,24)]
    assert [p['box'][1] for p in select_regions(uniform,wins,config)[0]] == [0,8,16]
    print('PASS Eq. (5) depth/plane/normal/upstream independent rejection and inclusive boundaries, accepted zero weights, atlas density/cap, normal gate separate from view weighting, 12-color merge, unobserved texels, 64-inclusive area, disjoint islands, purity, NMS and candidate cap')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('paper_config.json'))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--observations-npz', type=Path, help='Observation NPZ for paper Eq. (5); see admit_observations')
    parser.add_argument('--observations-out', type=Path, help='NPZ with accepted, retained_weight and per-gate masks')
    mode.add_argument('--atlas-npz', type=Path, help='Input NPZ containing lab[H,W,3] uint8 and reliability[H,W]')
    parser.add_argument('--face', help='Face name such as wall_00 or floor')
    parser.add_argument('--labels-out', type=Path, help='Path for predicted labels, in NumPy .npy format')
    parser.add_argument('--windows', type=Path, help='Optional JSON rows [label, y, x, height, width, score]; filtered windows are printed as JSON')
    args = parser.parse_args()
    full_config = json.loads(args.config.read_text())
    if args.self_test:
        self_test(full_config)
    elif args.observations_npz:
        if not args.observations_out:
            parser.error('--observations-npz requires --observations-out')
        with np.load(args.observations_npz, allow_pickle=False) as data:
            result = admit_observations(data, full_config)
        with args.observations_out.open('wb') as out:
            np.savez_compressed(out, **result)
    else:
        config = full_config['paper_regions']
        if not args.face or not args.labels_out:
            parser.error('--atlas-npz requires --face and --labels-out')
        with np.load(args.atlas_npz, allow_pickle=False) as data:
            labels = cluster_materials(data['lab'], data['reliability'], args.face, config)
        with args.labels_out.open('wb') as out:
            np.save(out, labels, allow_pickle=False)
        if args.windows:
            print(json.dumps(select_regions(labels, json.loads(args.windows.read_text()), config), indent=2))
