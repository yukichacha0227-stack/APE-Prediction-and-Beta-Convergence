"""APE prediction entry point: edit the four paths below or use CLI arguments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# 実データを使う場合は、この入力4行と設定1行を編集できます。
# コマンドラインの --ape-file / --config 等を指定した場合は、
# そちらが優先されます。
# ---------------------------------------------------------------------------
ape_file = r"C:\Users\yukic\OneDrive - Aoyama Gakuin (1)\河西優希\石河研\気象情報内包パス\入力\target_ape_tsukuba.pkl"
am_file = r"C:\Users\yukic\OneDrive - Aoyama Gakuin (1)\河西優希\石河研\気象情報内包パス\入力\tsukuba_AM-20260629T044009Z-3-001"
aod_file = r"C:\Users\yukic\OneDrive - Aoyama Gakuin (1)\河西優希\石河研\気象情報内包パス\入力\tsukuba_only_aod_2011~2015_direct.csv"
w_file = r"C:\Users\yukic\OneDrive - Aoyama Gakuin (1)\河西優希\石河研\気象情報内包パス\入力\tsukuba_only_tqv_2011~2015_direct.csv"
config_file = str(Path(__file__).resolve().parent / "config" / "tsukuba_config.yaml")


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ape_beta.config import load_config  # noqa: E402
from ape_beta.data import InputPaths  # noqa: E402
from ape_beta.demo import generate_demo_data  # noqa: E402
from ape_beta.exceptions import ApeBetaError  # noqa: E402
from ape_beta.pipeline import predict_pipeline, train_pipeline  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "AM・可降水量ω・AODから地点別βとAPE_betaを推定し、残差MLPでAPEを補正します。"
        )
    )
    parser.add_argument(
        "--config",
        default=config_file,
        help="YAML configuration path",
    )
    parser.add_argument("--ape-file", help="APE pickle/CSV path")
    parser.add_argument("--am-file", help="AM CSV file or CSV-directory path")
    parser.add_argument("--aod-file", help="AOD CSV path")
    parser.add_argument("--w-file", help="Precipitable-water (omega) CSV path")
    parser.add_argument(
        "--output-dir", help="Override the configured output root directory"
    )
    parser.add_argument(
        "--predict-model-dir",
        help="Run inference with a saved run directory; APE_true is not required",
    )
    parser.add_argument(
        "--prediction-output", help="Optional CSV path for inference predictions"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Generate public synthetic inputs under data/demo and train on them",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Short smoke run (30 epochs, patience 8, 3 beta OOF folds)",
    )
    parser.add_argument(
        "--no-plots", action="store_true", help="Skip diagnostic figure generation"
    )
    parser.add_argument(
        "--debug", action="store_true", help="Show a full traceback on failure"
    )
    return parser


def _is_placeholder(value: str) -> bool:
    return Path(value).name.casefold().startswith("xxx.")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        if args.quick:
            config.mlp.max_epochs = 30
            config.mlp.patience = 8
            config.beta.oof_splits = 3
        if args.predict_model_dir:
            selected = {
                "am": args.am_file or am_file,
                "aod": args.aod_file or aod_file,
                "omega": args.w_file or w_file,
            }
            placeholders = [
                name for name, value in selected.items() if _is_placeholder(value)
            ]
            if placeholders:
                raise ValueError(
                    "Inference input paths are still placeholders for: "
                    + ", ".join(placeholders)
                )
            prediction = predict_pipeline(
                args.predict_model_dir,
                selected["am"],
                selected["aod"],
                selected["omega"],
                args.prediction_output,
            )
            print(f"APE predictions: {prediction.output_file}")
            return 0
        if args.demo:
            config.data.ape.trusted_pickle = True
            paths = generate_demo_data(PROJECT_ROOT / "data" / "demo", config.seed)
            print(f"Synthetic demo inputs: {paths.ape.parent}", flush=True)
        else:
            selected = {
                "ape": args.ape_file or ape_file,
                "am": args.am_file or am_file,
                "aod": args.aod_file or aod_file,
                "omega": args.w_file or w_file,
            }
            placeholders = [name for name, value in selected.items() if _is_placeholder(value)]
            if placeholders:
                raise ValueError(
                    "Input paths are still placeholders for: "
                    + ", ".join(placeholders)
                    + ". Edit the four variables, pass CLI paths, or run with --demo."
                )
            paths = InputPaths.from_strings(
                selected["ape"], selected["am"], selected["aod"], selected["omega"]
            )
        result = train_pipeline(
            paths,
            config,
            output_root_override=args.output_dir,
            save_plots_override=False if args.no_plots else None,
        )
        print(f"Run completed: {result.run_directory}")
        return 0
    except (ApeBetaError, ValueError, RuntimeError) as exc:
        if args.debug:
            raise
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
