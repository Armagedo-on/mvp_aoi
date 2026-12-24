import argparse

from dataset_tools import inventory


def main():
    parser = argparse.ArgumentParser(description="SMT dataset preparation")
    cmds = parser.add_subparsers(dest="command", required=True)
    for name in ["inventory", "validate", "unify", "split"]:
        phase = cmds.add_parser(name)
        phase.add_argument("--limit", type=int)
        phase.add_argument("--spec", action="append", default=[])
    cmds.add_parser("download")
    augment = cmds.add_parser("augment")
    augment.add_argument(
        "--profile",
        choices=["geometry", "lighting", "camera", "combined"],
        default="combined",
    )
    augment.add_argument("--count", type=int, choices=range(1, 6), default=1)
    augment.add_argument("--minority", action="store_true")
    augment.add_argument("--limit", type=int)
    export = cmds.add_parser("export")
    export.add_argument("--format", choices=["yolo", "coco"], default="yolo")
    export.add_argument("--augmented")
    cmds.add_parser("evaluate")
    cmds.add_parser("robustness-test").add_argument("--limit", type=int, default=4)
    cmds.add_parser("statistics")
    cmds.add_parser("galleries")
    args = parser.parse_args()
    if args.command in {"inventory", "validate", "unify", "split"}:
        inventory.run(args.limit, args.spec)
    elif args.command == "download":
        from dataset_tools.sources import download

        download()
    elif args.command == "augment":
        from dataset_tools.augmentation import generate

        generate(args.profile, args.count, args.minority, args.limit)
    elif args.command == "export":
        from dataset_tools.export import export as save

        save(args.format, args.augmented)
    elif args.command == "evaluate":
        from dataset_tools.evaluation import evaluate

        evaluate()
    elif args.command == "robustness-test":
        from dataset_tools.evaluation import robustness

        robustness(args.limit)
    else:
        from dataset_tools.figures import galleries, statistics

        (statistics if args.command == "statistics" else galleries)()


if __name__ == "__main__":
    main()
