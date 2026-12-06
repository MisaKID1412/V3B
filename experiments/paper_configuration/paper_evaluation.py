"""Reference implementation of the evaluation protocol in Sec. 4.2.

freeze-config binds the declared tuning/evaluation split and the configuration before
evaluation. freeze-outputs registers the comparison plan and prediction bytes before
scoring. score consumes per-prediction, per-reference scalar similarities. The
metric extractor is upstream. A pair score for a PBR backend is the equally
weighted mean of its fixed native-map scores. Supply all maps in output.paths
to freeze a multi-file prediction. The calibration roster lists real tuning
captures. An exposure ID identifies one shutter event across every alias, crop
and re-encoding. Calibration and evaluation must have disjoint exposures.
To also require disjoint rooms, declare disjoint_rooms=true in the split.
Views left with no reference are recorded and skipped. An instance enters
the common cohort when every planned strategy/backend has a usable view.
Each instance may override the default view list with
views_by_method[backend][strategy]. These locks identify files and declared
lineage.
Run "python3 paper_evaluation.py self-test" for a complete synthetic validation.
Run "python3 paper_evaluation.py example DIR" to write an executable toy example.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import tempfile


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def name(value):
    require(isinstance(value, str) and value.strip() and value == value.strip(),
            "Every identifier needs a nonempty, explicit string")
    return value


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    h = sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_new(path, record):
    data = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with Path(path).open("x", encoding="utf-8") as file:
        file.write(data)


def distinct_names(values):
    require(isinstance(values, list) and values, "Expected a nonempty identifier list")
    result = [name(i) for i in values]
    require(len(set(result)) == len(result), "Duplicate identifier in a declared list")
    return result


def split_groups(split):
    groups = {}
    for role in ("calibration", "evaluation"):
        rooms = split[role]
        require(isinstance(rooms, dict) and rooms, "Missing room roster: " + role)
        groups[role] = {name(r): set(distinct_names(photos)) for r, photos in rooms.items()}
    train, test = groups["calibration"], groups["evaluation"]
    disjoint_rooms = split.get("disjoint_rooms", False)
    require(isinstance(disjoint_rooms, bool), "disjoint_rooms must be a boolean")
    if disjoint_rooms:
        require(not (train.keys() & test.keys()), "Declared disjoint-room split shares a room")
    require(set.union(*train.values()).isdisjoint(set.union(*test.values())),
            "Calibration and evaluation share an original exposure")
    return test


def configuration_record(split_file, settings_file):
    split_groups(read(split_file))
    settings = read(settings_file)
    require(isinstance(settings, dict) and settings, "Missing threshold configuration")
    return {"lock": "threshold_configuration", "split_sha256": digest(split_file),
            "settings_sha256": digest(settings_file)}


def checked_plan(split_file, settings_file, config_lock, plan_file):
    require(read(config_lock) == configuration_record(split_file, settings_file),
            "Threshold settings or split differ from the frozen files")
    evaluation = split_groups(read(split_file))
    plan = read(plan_file)
    lineage = plan["lineage"]
    require(isinstance(lineage, dict) and lineage, "Original-exposure lineage is required")

    def exposure(asset, room):
        value = name(lineage[name(asset)])
        require(value in evaluation[room], "Exposure outside declared room: " + asset)
        return value

    design = {}
    for method in plan["design"]:
        key = (name(method["backend"]), name(method["strategy"]))
        require(key not in design, "Duplicate method in design")
        design[key] = (distinct_names(method["views"]), distinct_names(method["repeats"]))
    require(design, "No planned methods")
    instances = plan["instances"]
    require(isinstance(instances, dict) and instances, "Missing material instances")
    expected, refs = set(), {}
    for instance, record in instances.items():
        name(instance)
        room = name(record["room"])
        require(room in evaluation, "Unregistered evaluation room")
        require(isinstance(record["references"], list), "Expected reference asset list")
        # The first registered asset represents its exposure. Equal exposure aliases
        # remain one observation, independent of how many crops were made of it.
        refs[instance] = {}
        for asset in record["references"]:
            refs[instance].setdefault(exposure(asset, room), asset)
        overrides = record.get("views_by_method", {})
        for backend, strategies in overrides.items():
            require(isinstance(strategies, dict) and
                    all((backend, strategy) in design for strategy in strategies),
                    "Unknown method in per-instance view roster")
        for method, (views, repeats) in design.items():
            backend, strategy = method
            views = distinct_names(overrides.get(backend, {}).get(strategy, views))
            expected.update((instance, *method, v, r) for v in views for r in repeats)
    seen, ids, eligible, source_info, file_hashes = set(), {}, {}, {}, {}
    root = Path(plan_file).resolve().parent
    for output in plan["outputs"]:
        oid = name(output["id"])
        key = tuple(name(output[k]) for k in ("instance", "backend", "strategy", "view", "repeat"))
        require(oid not in ids and key not in seen and key in expected,
                "Unexpected or duplicate frozen output: " + oid)
        instance = key[0]
        sources = {exposure(asset, instances[instance]["room"])
                   for asset in distinct_names(output["source_assets"])}
        require(key[:-1] not in source_info or source_info[key[:-1]] == sources,
                "Repeats assigned to one source view have inconsistent provenance")
        source_info[key[:-1]] = sources
        ids[oid] = key
        seen.add(key)
        eligible[oid] = {asset for photo, asset in refs[instance].items() if photo not in sources}
        require(("path" in output) != ("paths" in output), "Supply path or paths for each prediction")
        paths = distinct_names(output["paths"] if "paths" in output else [output["path"]])
        file_hashes[oid] = {path: digest(root / path) for path in paths}
    require(seen == expected, "Missing planned prediction cells; declare every frozen view/repeat")
    return ids, eligible, {"lock": "outputs_before_reference_scoring",
                           "configuration_lock_sha256": digest(config_lock),
                           "plan_sha256": digest(plan_file), "predictions_sha256": file_hashes}


def evaluate(split_file, settings_file, config_lock, plan_file, output_lock, scores_file):
    ids, eligible, computed_lock = checked_plan(split_file, settings_file, config_lock, plan_file)
    require(read(output_lock) == computed_lock, "Output files or plan differ from the frozen inputs")
    planned_cells = {key[:3] for key in ids.values()}
    usable_cells = {ids[oid][:3] for oid, refs in eligible.items() if refs}
    excluded = defaultdict(list)
    for instance, backend, strategy in sorted(planned_cells - usable_cells):
        excluded[instance].append({"backend": backend, "strategy": strategy,
                                   "reason": "no eligible reference in any source view"})
    empty_views = defaultdict(list)
    for oid, refs in eligible.items():
        if not refs:
            empty_views[ids[oid][:-1]].append(oid)
    scores = defaultdict(dict)
    plan = read(plan_file)
    for row in read(scores_file):
        oid, asset, score = name(row["output"]), name(row["reference"]), row["score"]
        require(oid in ids, "Score for an unregistered output: " + oid)
        require(asset in plan["instances"][ids[oid][0]]["references"],
                "Score for an unregistered reference: " + asset)
        require(isinstance(score, (float, int)) and not isinstance(score, bool)
                and math.isfinite(score), "Similarity must be finite")
        if asset in eligible[oid]:
            require(asset not in scores[oid], "Duplicate score for the same output and reference")
            scores[oid][asset] = score
    repeat_means = defaultdict(list)
    for oid, key in ids.items():
        if key[0] in excluded or not eligible[oid]:
            continue
        require(scores[oid].keys() == eligible[oid], "Missing eligible reference scores for " + oid)
        repeat_means[key[:-1]].append(mean(scores[oid].values()))
    views = defaultdict(list)
    for key, repeats in repeat_means.items():
        views[key[:-1]].append(mean(repeats))
    cells = [{"instance": k[0], "backend": k[1], "strategy": k[2], "score": mean(values)}
             for k, values in sorted(views.items())]
    return {"protocol": "paper_reconstruction", "output_lock_sha256": digest(output_lock),
            "included_instances": sorted({c["instance"] for c in cells}),
            "excluded_no_eligible_reference": dict(sorted(excluded.items())),
            "skipped_views": [{"instance": k[0], "backend": k[1], "strategy": k[2],
                               "view": k[3], "outputs": sorted(oids),
                               "reason": "no eligible reference after source-photo exclusion"}
                              for k, oids in sorted(empty_views.items())],
            "eligible_reference_assets": {oid: sorted(s) for oid, s in eligible.items()},
            "instance_scores": cells}


def example(folder):
    p = Path(folder)
    p.mkdir(exist_ok=True)
    write_new(p/"settings.json", {"example_only": True, "threshold": 0.86})
    write_new(p/"split.json", {"calibration": {"dev-room": ["dev-raw-1"]},
                               "evaluation": {"eval-room": ["e1","e2","e3","e4"]}})
    plan = {"lineage": {"source1":"e1","source2":"e2","ref1":"e1","ref2":"e2",
                        "ref3":"e3","ref3-crop":"e3","ref4":"e4"},
            "design": [{"backend":"toy","strategy":"raw","views":["A","B"],"repeats":["1","2"]},
                       {"backend":"toy","strategy":"trace","views":["A"],"repeats":["1","2"]}],
            "instances": {"complete":{"room":"eval-room","references":["ref1","ref2","ref3","ref3-crop","ref4"]},
                          "partial":{"room":"eval-room","references":["ref2"]},
                          "empty":{"room":"eval-room","references":["ref1"]}}, "outputs":[]}
    rows = []
    for inst, registration in plan["instances"].items():
        for design in plan["design"]:
            for view in design["views"]:
                for rep in design["repeats"]:
                    oid = "-".join((inst,design["strategy"],view,rep))
                    path = oid + ".txt"
                    (p/path).write_text("Synthetic output " + oid, encoding="utf-8")
                    plan["outputs"].append({"id":oid,"instance":inst,"backend":"toy",
                                            "strategy":design["strategy"],"view":view,"repeat":rep,
                                            "source_assets":["source1" if view=="A" else "source2"],
                                            "path":path})
                    for ref in registration["references"]:
                        base = {"ref1":0.10,"ref2":0.20,"ref3":0.30,"ref3-crop":0.88,"ref4":0.40}[ref]
                        rows.append({"output":oid,"reference":ref,"score":base+0.01*(rep=="2")})
    write_new(p/"plan.json",plan)
    write_new(p/"scores.json",rows)


def self_test():
    with tempfile.TemporaryDirectory() as directory:
        p = Path(directory)
        example(p)
        s, cfg, cl, pl, ol, sc = [p/(x+".json") for x in ("split","settings","config-lock","plan","output-lock","scores")]
        write_new(cl,configuration_record(s,cfg))
        write_new(ol,checked_plan(s,cfg,cl,pl)[2])
        run = lambda: evaluate(s,cfg,cl,pl,ol,sc)
        report = run()
        assert report["included_instances"] == ["complete", "partial"]
        assert report["excluded_no_eligible_reference"] == {
            "empty": [{"backend": "toy", "strategy": "trace",
                       "reason": "no eligible reference in any source view"}]}
        assert [(v["instance"],v["strategy"],v["view"]) for v in report["skipped_views"]] == [
            ("empty","raw","A"), ("empty","trace","A"), ("partial","raw","B")]
        for a in report["instance_scores"]:
            wanted = 0.305 if a["strategy"] == "trace" else ((0.305 + (0.10+0.30+0.40)/3+0.005)/2)
            if a["instance"] == "partial":
                wanted = 0.205
            assert math.isclose(a["score"], wanted)
        def rejects(fn):
            try: fn()
            except (ValueError,KeyError): return
            raise AssertionError("Invalid input passed")
        orig = sc.read_bytes()
        sc.write_text(json.dumps(read(sc)[2:]))
        rejects(run)
        sc.write_bytes(orig)
        artifact = p/read(pl)["outputs"][0]["path"]
        content = artifact.read_bytes()
        artifact.write_bytes(b"changed prediction")
        rejects(run)
        artifact.write_bytes(content)
        bad = read(s)
        bad["calibration"]["dev-room"] = ["e1"]
        rejects(lambda: split_groups(bad))
        shared_room = read(s)
        shared_room["calibration"] = {"eval-room": ["separate-tuning-exposure"]}
        assert "eval-room" in split_groups(shared_room)
        shared_room["disjoint_rooms"] = True
        rejects(lambda: split_groups(shared_room))
        cfg.write_text('{"changed": true}')
        rejects(run)
    print("PASS: exposure-level exclusion, distinct reference weighting, partially usable views, "
          "common cohort by strategy/backend, repeat/view aggregation, missing score, frozen inputs, "
          "mandatory exposure separation and optional room separation")


def main():
    app = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cmd = app.add_subparsers(dest="action", required=True)
    for action, fields in {"freeze-config":"split settings lock",
                           "freeze-outputs":"split settings config_lock plan lock",
                           "score":"split settings config_lock plan output_lock scores report",
                           "example":"directory","self-test":""}.items():
        sub = cmd.add_parser(action)
        for field in fields.split(): sub.add_argument(field, type=Path)
    a = app.parse_args()
    if a.action=="self-test": self_test()
    elif a.action=="example": example(a.directory)
    elif a.action=="freeze-config": write_new(a.lock,configuration_record(a.split,a.settings))
    elif a.action=="freeze-outputs": write_new(a.lock,checked_plan(a.split,a.settings,a.config_lock,a.plan)[2])
    else: write_new(a.report,evaluate(a.split,a.settings,a.config_lock,a.plan,a.output_lock,a.scores))


if __name__ == "__main__":
    try:
        main()
    except (ValueError,KeyError,OSError,TypeError) as err:
        raise SystemExit(str(err))
