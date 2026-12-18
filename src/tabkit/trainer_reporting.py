"""Optional local reporters owned by one training run on the main process."""

import json
from contextlib import ExitStack, contextmanager
from pathlib import Path


@contextmanager
def training_reporters(args, state):
    with ExitStack() as stack:
        stream = run = None
        if "trackio" in args.report_to:
            try:
                import trackio
            except ImportError as exc:
                raise ImportError("Install tfmkit[trackio] for report_to='trackio'") from exc
            config = {
                key: getattr(args, key)
                for key in (
                    "epochs", "max_steps", "batch_size", "gradient_accumulation_steps",
                    "optim", "learning_rate", "weight_decay", "lr_scheduler_type", "bf16", "fp16",
                    "warmup_steps", "warmup_ratio", "lr_end_factor", "max_grad_norm",
                    "eval_steps", "logging_steps", "save_steps", "metric_for_best_model",
                )
            }
            run = trackio.init(
                project=args.trackio_project, name=args.run_name, config={**args.trackio_config, **config}
            )
            stack.callback(run.finish)
        if "jsonl" in args.report_to:
            directory = Path(args.output_dir)
            directory.mkdir(parents=True, exist_ok=True)
            stream = stack.enter_context((directory / "trainer_log.jsonl").open("w", encoding="utf8"))
            # Discard any later steps if resuming from an earlier optimizer boundary.
            for record in state.log_history:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()

        def report(record):
            if stream is not None:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                stream.flush()
            if run is not None:
                metrics = {k: v for k, v in record.items() if k not in ("step", "epoch")}
                run.log(metrics, step=record["step"])

        yield report
