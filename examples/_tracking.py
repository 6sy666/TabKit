"""Trackio lifecycle shared by the training examples."""

from argparse import BooleanOptionalAction
from contextlib import contextmanager
from pathlib import Path


def tracking_arguments(parser, *, enabled):
    parser.add_argument("--trackio", action=BooleanOptionalAction, default=enabled)
    parser.add_argument("--project", default="tabkit")
    parser.add_argument("--run-name")


@contextmanager
def tracking_run(args, **config):
    if not args.trackio:
        yield None
        return
    try:
        import trackio
    except ImportError as exc:
        raise SystemExit(
            "Install 'tfmkit[trackio]' for local logging or pass --no-trackio"
        ) from exc

    settings = {key: str(v) if isinstance(v, Path) else v for key, v in vars(args).items()}
    run = trackio.init(project=args.project, name=args.run_name, config={**settings, **config})
    try:
        yield run
    finally:
        run.finish()
