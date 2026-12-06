"""Summarize the available admission and composition scores."""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TIERS = ("V1_mask_only", "V2a_mask_depth", "V2_mask_geometry", "V4_full_evidence")


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def groups(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in keys)].append(row)
    return result


def require_units(rows, field, expected):
    if len(rows) != expected or len({r[field] for r in rows}) != expected:
        raise ValueError(f"Expected {expected} distinct {field} values")


def geometry():
    fields = ("floorplan_iou", "corner_error_cm", "wall_plane_offset_cm", "relative_height_error")
    print("Table 3   depth | stage | IoU | corner cm | wall cm | relative height")
    for key, rows in groups(read("geometry_stages.csv"), ("depth", "archived_stage")).items():
        require_units(rows, "room_id", 11)
        print(*key, *(f"{statistics.mean(float(r[f]) for r in rows):.6f}" for f in fields), sep=" | ")


def admission():
    print("\nObservation admission | depth | segmenter | tier | contamination % | SD | scenes improved")
    for key, rows in groups(read("admission_per_room.csv"), ("depth", "segmenter")).items():
        prev = {}
        for tier in TIERS:
            part = [r for r in rows if r["tier"] == tier]
            require_units(part, "room_id", 11)
            rates = {r["room_id"]: 100 * float(r["contamination_rate"]) for r in part}
            if prev and prev.keys() != rates.keys():
                raise ValueError("Rooms differ between admission tiers")
            wins = sum(rates[k] < prev[k] for k in rates) if prev else "-"
            print(*key, tier, f"{statistics.mean(rates.values()):.4f}",
                  f"{statistics.stdev(rates.values()):.4f}", wins, sep=" | ")
            prev = rates

    pixel_counts = read("missed_furniture_pixel_counts.csv")
    require_units(pixel_counts, "room_id", 11)
    rooms = {r["room_id"] for r in pixel_counts}
    missed = caught = 0
    for row in pixel_counts:
        denominator = int(row["sam_missed_px"])
        numerator = int(row["geometry_caught_px"])
        if denominator <= 0 or not 0 <= numerator <= denominator:
            raise ValueError("Invalid missed-furniture pixel counts")
        missed += denominator
        caught += numerator
    print("\nDA3 +Surface SAM 3 miss-rejection")
    print(f"Pooled across pixels | {caught}/{missed} | {100 * caught / missed:.6f}%")

    normalized = read("admission_da3_height_normalized_per_room.csv")
    for tier in TIERS:
        rows = [r for r in normalized if r["tier"] == tier]
        require_units(rows, "room_id", 11)
        if {r["room_id"] for r in rows} != rooms:
            raise ValueError("Height-normalized admission uses a different room cohort")
    nominal = [r for r in read("admission_sweep.csv") if float(r["multiplier"]) == 1.0]
    fields = {"contamination": "contamination_rate",
              "coverage": "valid_atlas_coverage", "miss_rejection": "miss_rejection_rate"}
    full = [r for r in normalized if r["tier"] == TIERS[-1]]
    rates = {metric: [float(r[field]) for r in full] for metric, field in fields.items()}
    print("\nHeight-normalized DA3 Full | contamination % | coverage % | miss-rejection %")
    print("DA3/SAM 3", *(f"{100 * statistics.mean(v):.6f}" for v in rates.values()), sep=" | ")
    for axis in ("tau_s", "depth"):
        points = [r for r in nominal if r["axis"] == axis]
        require_units(points, "metric", len(fields))
        if {r["metric"] for r in points} != fields.keys():
            raise ValueError(f"Incomplete nominal sweep for {axis}")
        for point in points:
            observations = rates[point["metric"]]
            if (int(point["n"]) != len(observations)
                    or abs(float(point["mean"]) - statistics.mean(observations)) > 1e-12
                    or abs(float(point["std"]) - statistics.stdev(observations)) > 1e-12):
                raise ValueError(f"Nominal {axis} sweep differs from normalized DA3 Full")


def composition():
    print("\nTable 6   method | correct K=1 | correct K=2 | overall | mean TV on K=2")
    for row in read("composition_summary.csv"):
        single_correct, single_total = int(row["single_correct"]), int(row["single_total"])
        dual_correct, dual_total = int(row["dual_correct"]), int(row["dual_total"])
        print(row["method"], f"{single_correct}/{single_total}", f"{dual_correct}/{dual_total}",
              f"{single_correct + dual_correct}/{single_total + dual_total}",
              f'{float(row["mean_area_tv_dual"]):.6f}', sep=" | ")
    print("always_two (count-only) | 0/22 | 10/10 | 10/32 | --")
    for r in read("no_duplicate_merge.csv"):
        if r["scope"].startswith("four_room"):
            print("no duplicate merge", r["scope"], f'{r["K_correct_count"]}/{r["face_count"]}',
                  f'{float(r["unordered_area_TV_mean"]):.6f}', sep=" | ")


def inventories_and_sweeps():
    inventory = read("material_instances.csv")
    require_units(inventory, "instance_id", 42)
    print("\nMaterial cases eligible / excluded by room")
    for (room,), rows in groups(inventory, ("room_id",)).items():
        eligible = sum(r["included"] == "1" for r in rows)
        print(room, eligible, len(rows) - eligible, sep=" | ")
    print("\nPurity | correct / 32 | TV on ten two-material surfaces")
    for row in read("purity_summary.csv"):
        print(row["purity"], f'{row["count_correct"]}/{row["surface_count"]}',
              f'{float(row["mean_area_tv_dual"]):.6f}', sep=" | ")


if __name__ == "__main__":
    geometry()
    admission()
    composition()
    inventories_and_sweeps()
