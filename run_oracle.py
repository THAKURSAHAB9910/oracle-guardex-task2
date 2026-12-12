"""CLI entrypoint for ORACLE — Open-world Recognition through Adaptive Classical Learning and Evidence."""

import argparse
from pathlib import Path
import sys
import cv2

from oracle import OracleConfig, OraclePipeline
from oracle.exemplars import load_exemplars_from_dir, select_exemplars_interactive
from oracle.visualize import render_annotated_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ORACLE: Classical CV multi-exemplar fruit detector (apples, oranges, open-world)."
    )
    parser.add_argument("--image", required=True, help="Path to input photograph.")
    parser.add_argument(
        "--apple-crops",
        default=None,
        help="Directory of apple reference crop images (if omitted, uses interactive ROI picker).",
    )
    parser.add_argument(
        "--orange-crops",
        default=None,
        help="Directory of orange reference crop images (if omitted, uses interactive ROI picker).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory to save annotated image, JSON, and CSV results (default: outputs).",
    )
    parser.add_argument(
        "--unknown-thresh",
        type=float,
        default=0.42,
        help="Confidence threshold below which candidates are marked unknown (default: 0.42).",
    )
    parser.add_argument(
        "--ambiguity-margin",
        type=float,
        default=0.07,
        help="Minimum class score margin before marking a candidate ambiguous (default: 0.07).",
    )
    parser.add_argument(
        "--hide-unknown",
        action="store_true",
        help="Do not draw unknown/rejected boxes on the annotated output image.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the annotated result in an OpenCV window.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    img_path = Path(args.image)
    if not img_path.exists():
        print(f"Error: Input image not found: {img_path}", file=sys.stderr)
        return 1

    image_bgr = cv2.imread(str(img_path))
    if image_bgr is None or image_bgr.size == 0:
        print(f"Error: Failed to decode image: {img_path}", file=sys.stderr)
        return 1

    config = OracleConfig(
        unknown_score_threshold=args.unknown_thresh,
        ambiguity_margin=args.ambiguity_margin,
    )

    try:
        if args.apple_crops and args.orange_crops:
            exemplars = load_exemplars_from_dir(
                {"apple": args.apple_crops, "orange": args.orange_crops},
                config=config,
            )
        elif args.apple_crops or args.orange_crops:
            print(
                "Error: Provide both --apple-crops and --orange-crops, or omit both for interactive selection.",
                file=sys.stderr,
            )
            return 1
        else:
            print("Launching interactive exemplar selector...")
            exemplars = select_exemplars_interactive(image_bgr, classes=config.classes, config=config)

        pipeline = OraclePipeline(exemplars=exemplars, config=config)
        result = pipeline.detect(image_bgr)
    except Exception as exc:
        print(f"ORACLE execution error: {exc}", file=sys.stderr)
        return 1

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = img_path.stem

    annotated = render_annotated_image(image_bgr, result, show_unknown=not args.hide_unknown)
    out_img_path = out_dir / f"{stem}_oracle.png"
    out_json_path = out_dir / f"{stem}_oracle.json"
    out_csv_path = out_dir / f"{stem}_oracle.csv"

    cv2.imwrite(str(out_img_path), annotated)
    result.save_json(str(out_json_path))
    result.save_csv(str(out_csv_path))

    print(f"=== ORACLE Summary ({img_path.name}) ===")
    print(f"Recognized Fruits : {result.total_recognized_fruits} {result.class_counts}")
    print(f"Uncertain/Ambig.  : {result.ambiguous_count}")
    print(f"Unknown Rejected  : {result.unknown_count}")
    print(f"Execution Time    : {result.elapsed_ms:.1f} ms")
    print("Adaptive Weights  :", {k: round(v, 3) for k, v in result.feature_weights.items()})
    print(f"Saved Annotated   : {out_img_path}")
    print(f"Saved JSON        : {out_json_path}")
    print(f"Saved CSV         : {out_csv_path}")

    if args.show:
        cv2.imshow("ORACLE Detections", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
