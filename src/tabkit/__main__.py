"""Command-line entry point for the model catalog."""

import argparse
import json

from . import list_models, model_info


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m tabkit")
    commands = parser.add_subparsers(dest="command", required=True)
    catalog = commands.add_parser("list-models", help="List available models")
    catalog.add_argument("--task", choices=("classification", "regression"))
    catalog.add_argument("--requires", nargs="+", default=(), help="Require all listed capabilities")
    catalog.add_argument(
        "--interface", choices=("estimator", "native"), default="estimator"
    )
    info = commands.add_parser(
        "model-info", help="Show supported tasks, options and execution defaults as JSON"
    )
    info.add_argument("name", help="Model name or alias")
    args = parser.parse_args(argv)

    if args.command == "model-info":
        try:
            details = model_info(args.name)
        except ValueError as exc:
            info.error(str(exc))
        print(json.dumps(details, indent=2, ensure_ascii=False))
        return

    try:
        names = list_models(args.task, interface=args.interface, requires=args.requires)
    except ValueError as exc:
        parser.error(str(exc))
    for name in names:
        print(name)


if __name__ == "__main__":
    main()
