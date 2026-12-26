#!/usr/bin/env python3
"""python cli.py examples/wind.yaml -o runs/wind"""
import argparse
import json
import sys

from airflow import case, config, results, run


def main():
    ap = argparse.ArgumentParser(description="Airflow and heat around a 3D model with OpenFOAM")
    ap.add_argument("settings")
    ap.add_argument("-o", "--out", required=True, help="case folder to create")
    ap.add_argument("--backend", choices=["auto", "local", "docker"], default="auto")
    ap.add_argument("--setup-only", action="store_true", help="write the case but do not run")
    args = ap.parse_args()
    try:
        cfg = config.load(args.settings)
        info = case.build(cfg, args.out)
        for w in info["warnings"]:
            print("warning:", w)
        print(f"Case written to {args.out} (surface cells {info['surface_cell_m'] * 100:.1f} cm)")
        if args.setup_only:
            return
        mode = run.backend(args.backend)
        mesh_info = run.mesh(args.out, mode)
        print(f"  mesh: {mesh_info['cells']:,} cells, heat cells {mesh_info['heat_cells']}")
        run.solve(args.out, mode, cfg.cores)
        summary = results.report(args.out, mesh_info)
        print(json.dumps(summary, indent=2))
        print(f"Picture: {args.out}/slice.png   3D: open {args.out}/case.foam in ParaView")
    except (config.ConfigError, run.RunError, ValueError, FileNotFoundError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
