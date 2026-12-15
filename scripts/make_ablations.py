"""Generate ablation configurations."""
import argparse
import copy
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rsit.experiment import write_json


def main(args):
    base = json.loads(Path(args.config).read_text(encoding="utf-8"))
    # Temperature learning is unchanged when DCL is disabled.
    variants = {}
    flags = [(0,0,0,0,0,0), (1,0,0,0,0,0), (1,1,0,0,0,0),
             (0,0,1,0,0,0), (1,0,1,0,0,0), (1,1,1,0,0,0),
             (1,1,1,1,0,0), (1,1,1,1,1,0), (1,1,1,1,1,1)]
    for index, (cqse,saf,lfgf,dcl,mvc,en) in enumerate(flags):
        variants[f"A{index}"] = {
            "model": {"use_cqse": bool(cqse), "use_saf": bool(saf), "use_lfgf": bool(lfgf),
                      "text_fusion": "vector", "visual_fusion": "full"},
            "optimization": {"use_dcl": bool(dcl), "lambda_consistency": .1 if mvc else 0.,
                             "use_english_aux": bool(en)}}
    # Submodule ablations are RSITMD-CN only, without DCL/MVC/English.
    sub_opt = {"use_dcl": False, "lambda_consistency": 0., "use_english_aux": False}
    sub_data = {"image_root": "data/rsitmd/images", "annotations": "data/rsitmd/annotations.csv"}
    for name, synonyms, parsing in [("original",0,0),("synonyms",1,0),("parsing",0,1),("full",1,1)]:
        variants[f"cqse_{name}"] = {"model": {"use_cqse": bool(synonyms or parsing),
            "use_saf": False, "use_lfgf": False, "cqse_synonyms": bool(synonyms), "cqse_parsing": bool(parsing)},
            "optimization": sub_opt, "data": sub_data}
    for mode in ("mean", "concat", "mha", "scalar", "vector"):
        variants[f"saf_{mode}"] = {"model": {"use_cqse": True, "use_saf": True,
            "use_lfgf": False, "text_fusion": mode}, "optimization": sub_opt, "data": sub_data}
    for mode in ("global", "regions", "attention", "concat", "full"):
        variants[f"lfgf_{mode}"] = {"model": {"use_cqse": True, "use_saf": True,
            "use_lfgf": mode != "global", "text_fusion": "vector", "visual_fusion": mode},
            "optimization": sub_opt, "data": sub_data}
    if "rsitmd" not in base["data"]["annotations"].lower():
        variants = {name: changes for name, changes in variants.items() if name.startswith("A")}
    for name, changes in variants.items():
        for seed in args.seeds:
            config = copy.deepcopy(base)
            config["seed"] = seed
            for section, values in changes.items():
                config[section].update(values)
            write_json(Path(args.output_dir) / f"{name}_seed{seed}.json", config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/rsicd_cn.json")
    parser.add_argument("--output-dir", default="configs/ablations/rsicd")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    main(parser.parse_args())
