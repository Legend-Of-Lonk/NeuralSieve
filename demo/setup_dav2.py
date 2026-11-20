"""Download self-contained DAV2 demo assets from Hugging Face."""

from pathlib import Path


def main():
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError as exc:
        raise SystemExit("Install the downloader with: python -m pip install huggingface_hub") from exc

    root = Path("demo/assets/dav2")
    project = root / "Depth-Anything-V2"
    checkpoint_dir = root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print("Downloading DAV2 demo code...")
    snapshot_download(repo_id="depth-anything/Depth-Anything-V2", repo_type="space",
                      local_dir=str(project), local_dir_use_symlinks=False)
    print("Downloading DAV2 Small checkpoint...")
    checkpoint = hf_hub_download(repo_id="depth-anything/Depth-Anything-V2-Small",
                                 filename="depth_anything_v2_vits.pth", repo_type="model",
                                 local_dir=str(checkpoint_dir), local_dir_use_symlinks=False)
    print("DAV2 demo assets ready")
    print("project:", project)
    print("checkpoint:", checkpoint)
    print("images:", project / "assets/examples")


if __name__ == "__main__":
    main()
