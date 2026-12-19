"""Share only portable task heads or estimator bundles, never fitted tables."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .persistence import ESTIMATOR_FILES, HEAD_FILES
from .processing_io import DECODER_FILE, INFERENCE_FILE, PROCESSOR_FILE

_POLICIES = (PROCESSOR_FILE, DECODER_FILE, INFERENCE_FILE)
_FILES = sorted(set(HEAD_FILES + ESTIMATOR_FILES + _POLICIES))


def _check_settings(value):
    """Reject local references and credentials in published metadata."""
    if isinstance(value, dict):
        for key, item in value.items():
            if (
                key.lower()
                in {
                    "token",
                    "api_key",
                    "access_token",
                    "password",
                    "pretrained_dir",
                    "weights",
                    "weights_dir",
                    "model_path",
                    "cache_dir",
                }
                and item is not None
            ):
                raise ValueError(
                    f"Remove private or local setting {key!r} from the bundle"
                )
            _check_settings(item)
    elif isinstance(value, list):
        for item in value:
            _check_settings(item)
    elif isinstance(value, str) and value.startswith(("/", "~/", "../", "file://")):
        raise ValueError("Remove local paths from the bundle")


def _validated_files(path):
    """Accept one complete export and ignore unrelated files such as a README."""
    names = {name for name in _FILES if (path / name).is_file()}
    expected = HEAD_FILES if "model.safetensors" in names else ESTIMATOR_FILES
    if expected == HEAD_FILES:
        expected += tuple(name for name in _POLICIES if name in names)
    if names - set(expected):
        raise ValueError(
            "Use separate Hub repositories for heads and estimator bundles"
        )
    missing = set(expected) - names
    if missing:
        raise ValueError(f"Incomplete Hub model, missing {', '.join(sorted(missing))}")
    for name in expected:
        if name.endswith(".json"):
            _check_settings(json.loads((path / name).read_text(encoding="utf8")))
    return list(expected)


def resolve_pretrained(
    source, *, revision=None, cache_dir=None, local_files_only=False, token=None
):
    """Path objects are always local. Resolve org/repo as a single Hub snapshot."""
    path = Path(source).expanduser()
    if (
        path.exists()
        or not isinstance(source, str)
        or source.startswith((".", "/", "~"))
    ):
        return path
    if source.count("/") != 1:
        return path

    from huggingface_hub import snapshot_download

    path = Path(
        snapshot_download(
            repo_id=source,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
            allow_patterns=_FILES,
        )
    )
    _validated_files(path)
    return path


class HubMixin:
    def push_to_hub(
        self, repo_id, *, private=True, revision=None, token=None, commit_message=None
    ):
        """Upload a fresh export. Private applies to newly created repositories."""
        return publish(
            self.save_pretrained, repo_id, private=private, revision=revision, token=token,
            commit_message=commit_message,
        )


def publish(export, repo_id, *, private, revision, token, commit_message):
    from huggingface_hub import HfApi

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "export"
        export(path)
        names = _validated_files(path)
        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
        existing = api.list_repo_files(repo_id=repo_id, revision=revision)
        if set(existing).intersection(_FILES) - set(names):
            raise ValueError(
                "Use separate Hub repositories for heads and estimator bundles"
            )
        return api.upload_folder(
            repo_id=repo_id,
            folder_path=path,
            allow_patterns=names,
            revision=revision,
            commit_message=commit_message or "Upload TabKit model",
        )
