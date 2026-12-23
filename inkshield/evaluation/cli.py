import argparse
from pathlib import Path

from inkshield.evaluation.mimicry import retrieval
from inkshield.evaluation.stealth import reference_stealth
from inkshield.evaluation.content import ocr_content
from inkshield.evaluation.quality import writer_quality


def parse_args():
    parser = argparse.ArgumentParser(description="Writer Mimicry Protection Evaluation (WMPE).")
    subparsers = parser.add_subparsers(dest="command", required=True)

    mimicry = subparsers.add_parser("mimicry", help="Evaluate writer mimicry protection success.")
    mimicry.add_argument(
        "--evaluator",
        choices=["deepwriter", "supervised_cnn"],
        default="supervised_cnn",
    )
    mimicry.add_argument("--gallery_root", required=True, help="Real/reference writer gallery root with writer subdirectories.")
    mimicry.add_argument(
        "--gallery_manifest",
        default="",
        help=(
            "Optional CSV selecting gallery images. Supports clean_relative_path, relative_path, "
            "or writer+image columns. Paths are resolved under --gallery_root."
        ),
    )
    mimicry.add_argument("--query_dir", default="", help="Optional query root for evaluator validation.")
    mimicry.add_argument(
        "--query_manifest",
        default="",
        help="Optional split/protocol CSV selecting query images under --query_dir.",
    )
    mimicry.add_argument(
        "--query_split",
        default="",
        help="Optional split name to filter --query_manifest, for example test.",
    )
    mimicry.add_argument("--clean_gen_dir", default="", help="Optional clean generation root with writer subdirectories.")
    mimicry.add_argument("--protected_gen_dir", default="", help="Optional protected generation root with writer subdirectories.")
    mimicry.add_argument(
        "--target_pool_csv",
        default="",
        help=(
            "Optional InkShield target-pool CSV. When provided with --target_slot, WMPE reports target-attraction "
            "metrics using source_writer -> target_writer mappings."
        ),
    )
    mimicry.add_argument(
        "--target_slot",
        default="",
        help="Target slot to read from --target_pool_csv, for example far_p80.",
    )
    mimicry.add_argument(
        "--target_metrics_csv",
        default="",
        help=(
            "Optional InkShield metrics.csv containing image-level target_writer records. "
            "Image-level mappings take precedence over --target_pool_csv."
        ),
    )
    mimicry.add_argument("--output_dir", required=True)
    mimicry.add_argument("--device", default="cuda")
    mimicry.add_argument("--batch_size", type=int, default=64)
    mimicry.add_argument("--max_gallery_per_writer", type=int, default=5)
    mimicry.add_argument("--max_images", type=int, default=0)
    mimicry.add_argument("--progress_every", type=int, default=100)
    mimicry.add_argument(
        "--balanced_query",
        action="store_true",
        help="Select query images per writer instead of taking the global sorted prefix.",
    )
    mimicry.add_argument(
        "--query_max_per_writer",
        type=int,
        default=0,
        help="When --balanced_query is set, keep at most this many query images per writer. 0 means all available.",
    )
    mimicry.add_argument(
        "--exclude_gallery_from_query",
        action="store_true",
        help="When query_dir and gallery_root overlap, remove selected gallery images from the query set.",
    )
    mimicry.add_argument("--strict", action="store_true", help="Require decodable, disjoint gallery and query inputs.")

    mimicry.add_argument("--hwd_root", default="generation/HWD-main")
    mimicry.add_argument("--hwd_height", type=int, default=32)
    mimicry.add_argument(
        "--hwd_weight_url",
        default="https://github.com/aimagelab/font_square/releases/download/VGG-16/VGG16_class_10400.pth",
        help="HWD VGG16 weight URL/path. Use an empty string to let HWD build an uninitialized model for debugging only.",
    )
    mimicry.add_argument("--dinov2_model", default="dinov2_vits14", help="DINOv2 torch.hub model name.")
    mimicry.add_argument(
        "--dinov2_repo_or_dir",
        default="facebookresearch/dinov2",
        help="DINOv2 GitHub repo id or local torch.hub directory.",
    )
    mimicry.add_argument(
        "--dinov2_source",
        choices=["github", "local"],
        default="github",
        help="Use github for torch.hub remote loading, or local for an already cloned/cached repo.",
    )
    mimicry.add_argument(
        "--dinov2_weights",
        default="",
        help="Optional local DINOv2 checkpoint path or URL passed to the official torch.hub model as weights.",
    )
    mimicry.add_argument("--dinov2_image_size", type=int, default=224)
    mimicry.add_argument("--dinov2_no_trust_repo", action="store_true")
    mimicry.add_argument("--deepwriter_ckpt", default="", help="DeepWriter-family checkpoint path.")
    mimicry.add_argument("--deepwriter_strip_stride", type=int, default=56)
    mimicry.add_argument("--supervised_cnn_ckpt", default="", help="Supervised CNN writer checkpoint path.")

    stealth = subparsers.add_parser("stealth", help="Evaluate reference-level perturbation imperceptibility.")
    stealth.add_argument("--clean_root", required=True, help="Clean reference root with writer subdirectories.")
    stealth.add_argument("--protected_root", required=True, help="Protected reference root with writer subdirectories.")
    stealth.add_argument(
        "--manifest",
        default="",
        help=(
            "Optional CSV selecting paired references. Supports clean_relative_path, relative_path, "
            "or writer+image columns. Paths are resolved under both roots."
        ),
    )
    stealth.add_argument("--method_name", required=True)
    stealth.add_argument("--output_dir", required=True)
    stealth.add_argument("--mask_mode", choices=reference_stealth.MASK_MODE_CHOICES, default="auto")
    stealth.add_argument("--mask_threshold", type=float, default=0.92)
    stealth.add_argument("--foreground_dilation", type=int, default=0)
    stealth.add_argument("--edge_threshold", type=float, default=0.12)
    stealth.add_argument("--edge_width", type=int, default=1)
    stealth.add_argument("--soft_width", type=int, default=3)
    stealth.add_argument("--resize_height", type=int, default=0)
    stealth.add_argument("--lpips", action="store_true")
    stealth.add_argument("--lpips_net", choices=["alex", "vgg", "squeeze"], default="alex")
    stealth.add_argument("--device", default="cpu")
    stealth.add_argument("--max_images", type=int, default=0)
    stealth.add_argument("--progress_every", type=int, default=100)
    stealth.add_argument("--strict", action="store_true")

    content = subparsers.add_parser("content", help="Evaluate generated-image text content preservation.")
    content.add_argument("--gen_dir", required=True, help="Generation root with writer subdirectories.")
    content.add_argument("--method_name", required=True)
    content.add_argument("--output_dir", required=True)
    content.add_argument(
        "--manifest",
        default="",
        help=(
            "Optional CSV selecting images and target text. Supports target_text/text/word, "
            "relative_path/clean_relative_path, or writer+image columns."
        ),
    )
    content.add_argument("--ocr_backend", choices=["trocr", "filename_echo"], default="trocr")
    content.add_argument("--trocr_path", default="microsoft/trocr-base-handwritten")
    content.add_argument("--local_files_only", action="store_true")
    content.add_argument("--strict", action="store_true", help="Reject missing or unreadable OCR inputs.")
    content.add_argument("--device", default="cuda")
    content.add_argument("--batch_size", type=int, default=16)
    content.add_argument("--max_images", type=int, default=0)
    content.add_argument("--max_new_tokens", type=int, default=32)
    content.add_argument("--valid_cer_threshold", type=float, default=0.5)
    content.add_argument("--case_sensitive", action="store_true")
    content.add_argument("--keep_punctuation", action="store_true")
    content.add_argument("--progress_every", type=int, default=500)

    quality = subparsers.add_parser("quality", help="Evaluate writer-level unpaired generated-image quality.")
    quality.add_argument("--gen_dir", required=True, help="Generation root with writer subdirectories.")
    quality.add_argument("--real_dir", required=True, help="Real IAM root with writer subdirectories.")
    quality.add_argument("--method_name", required=True)
    quality.add_argument("--output_dir", required=True)
    quality.add_argument("--device", default="cuda")
    quality.add_argument("--batch_size", type=int, default=32)
    quality.add_argument("--strict", action="store_true", help="Require complete inputs and all Table 1 quality metrics.")
    quality.add_argument("--max_writers", type=int, default=0)
    quality.add_argument("--max_images_per_writer", type=int, default=0)
    quality.add_argument("--height", type=int, default=32)
    quality.add_argument("--fid_dims", type=int, default=2048)
    quality.add_argument("--inception_root", default="")
    quality.add_argument("--inception_weights", default="")
    quality.add_argument("--hwd_weights", default="")
    quality.add_argument("--local_bfid_backend", choices=["hwd_inception", "onedm_inception"], default="hwd_inception")
    quality.add_argument("--kid_subsets", type=int, default=100)
    quality.add_argument("--kid_subset_size", type=int, default=1000)
    quality.add_argument("--kid_seed", type=int, default=20260614)
    quality.add_argument("--blank_ink_threshold", type=float, default=0.005)
    quality.add_argument("--min_width", type=int, default=8)
    quality.add_argument("--min_height", type=int, default=8)
    quality.add_argument("--bad_aspect_min", type=float, default=0.5)
    quality.add_argument("--bad_aspect_max", type=float, default=50.0)

    return parser.parse_args()


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if args.command == "mimicry":
        retrieval.run(args)
    elif args.command == "stealth":
        reference_stealth.run(args)
    elif args.command == "content":
        ocr_content.run(args)
    elif args.command == "quality":
        writer_quality.run(args)
    else:
        raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
