"""V3B Eqs. S1–S3 on recorded evidence. One input object describes one material."""
import argparse
import json
import math
from pathlib import Path


def finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"expected a finite number, got {value!r}")
    return float(value)


def compose_score(atoms, face, cfg):
    score = sum(weight * finite(atoms[term]) for term, weight in cfg["discrepancy_weights"].items())
    branch = "floor" if face == "floor" else "other"
    return score + cfg["retention_weights"][branch] * finite(atoms["retention_collapse"])


def clean_score(base, rank, row, cfg):
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
        raise ValueError("rank must be a zero-based integer")
    vals = {"compose": finite(base), "rank": rank}
    for term in ("contamination", "small", "purity", "retention", "sharpness",
                 "valid_support", "safe_area", "source_contribution"):
        vals[term] = finite(row[term])
    for term in ("valid_support", "safe_area", "source_contribution"):
        if not 0 <= vals[term] <= 1:
            raise ValueError(f"{term} must be a fraction")
    return sum(cfg["clean_weights"][term] * value for term, value in vals.items())


def select(candidates, incumbent, gates):
    """Choose the best clean score, then test all three inequalities against the incumbent."""
    rows = {r["id"]: r for r in candidates}
    if not candidates or len(rows) != len(candidates) or incumbent not in rows:
        raise ValueError("unique candidate IDs and an eligible incumbent are required")
    old = rows[incumbent]
    best = min(candidates, key=lambda r: r["clean_score"])  # stable in input order on a tie
    comparisons = {
        "clean_gain": old["clean_score"] - best["clean_score"],
        "old_contamination": old["contamination"],
        "contamination_drop": old["contamination"] - best["contamination"],
    }
    passes = {k: comparisons[k] >= v for k, v in gates.items()}
    chosen = best if all(passes.values()) else old
    return {"incumbent": incumbent, "lowest_cost": best["id"], "selected": chosen["id"],
            "gate_values": comparisons, "gate_passes": passes, "candidates": candidates}


def run(material, cfg):
    """Rank all qualified sources for this material, across its atlas regions."""
    candidates = material["candidates"]
    if not candidates:
        raise ValueError("material contains no qualified candidates")
    ranked = []
    for row in candidates:
        if row.get("type", "view_contributor_rectified") != "view_contributor_rectified":
            raise ValueError("Eq. (S1) requires candidates traceable to rectified source crops")
        ranked.append((compose_score(row["atoms"], material["face"], cfg), row))
    # The image pipeline traverses region IDs in order before its stable score sort.
    ranked.sort(key=lambda item: (item[0], item[1]["region"]))
    scored = []
    for rank, (base, row) in enumerate(ranked):
        scored.append({"id": row["id"], "compose_score": base, "rank": rank,
                       "contamination": row["contamination"],
                       "clean_score": clean_score(base, rank, row, cfg)})
    incumbent = scored[0]["id"]
    if "incumbent" in material and material["incumbent"] != incumbent:
        raise ValueError("declared incumbent differs from the material's Eq. (S1) winner")
    return select(scored, incumbent, cfg["replacement_gates"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("paper_config.json"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())["prototype"]
    print(json.dumps(run(json.loads(args.material.read_text()), config), indent=2, allow_nan=False))
