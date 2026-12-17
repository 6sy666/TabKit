"""Select published model weights independently of table and benchmark interfaces."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, kw_only=True)
class HubWeights:
    """Optional overrides for a family's Hugging Face release and download cache."""

    repo_id: str | None = None
    revision: str | None = None
    cache_dir: str | None = None
    local_files_only: bool = False

    def __post_init__(self):
        if self.cache_dir is not None:
            object.__setattr__(
                self, "cache_dir", str(Path(self.cache_dir).expanduser())
            )
        if not isinstance(self.local_files_only, bool):
            raise TypeError("local_files_only must be a boolean")
        for value in (self.repo_id, self.revision):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError("Hub repo_id and revision must be non-empty strings")

    def location(self, repo, revision=None):
        selected = self.repo_id or repo
        return selected, self.revision or (revision if selected == repo else None)

    def cached_file(self, repo, filename, revision=None):
        from huggingface_hub import try_to_load_from_cache

        repo, revision = self.location(repo, revision)
        path = try_to_load_from_cache(
            repo, filename, revision=revision, cache_dir=self.cache_dir
        )
        return Path(path) if isinstance(path, str) else None

    @property
    def offline(self):
        from huggingface_hub.constants import HF_HUB_OFFLINE

        return self.local_files_only or HF_HUB_OFFLINE

    def download(self, repo, filename, revision=None, **kwargs):
        from huggingface_hub import hf_hub_download

        repo, revision = self.location(repo, revision)
        return Path(
            hf_hub_download(
                repo,
                filename,
                revision=revision,
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
                **kwargs,
            )
        )


def release_file(source, repo, filename, revision=None):
    """Read a single-file release from a local file, a snapshot, or the Hub."""
    if source is None or isinstance(source, HubWeights):
        return (source or HubWeights()).download(repo, filename, revision)
    path = Path(source)
    return path / filename if path.is_dir() else path


@dataclass(frozen=True)
class Checkpoint:
    """Resolve a shared file or one file per task from a directory or Hub release."""

    filename: str | dict[str, str] = "model.safetensors"
    repo_id: str | None = None
    revision: str | None = None

    def __post_init__(self):
        if isinstance(self.filename, dict):
            if not self.filename or self.filename.keys() - {"classification", "regression"}:
                raise ValueError("Specify checkpoint files by classification or regression")
            names = self.filename.values()
        else:
            names = (self.filename,)
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("Checkpoint filenames must be non-empty strings")

    def __call__(self, task, source=None):
        filename = self.filename
        if isinstance(filename, dict):
            if task not in filename:
                raise ValueError(f"No checkpoint declared for {task!r}")
            filename = filename[task]
        repo = self.repo_id
        if isinstance(source, HubWeights):
            repo = repo or source.repo_id
        if not repo and (source is None or isinstance(source, HubWeights)):
            raise ValueError("Pass weights=<file or directory> or declare a checkpoint repo_id")
        return release_file(source, repo, filename, self.revision)
