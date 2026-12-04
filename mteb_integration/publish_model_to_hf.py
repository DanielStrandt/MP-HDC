"""Upload only the approved MP-HDC inference artifact and model card to HF."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from huggingface_hub import HfApi, get_token

REPO_ID = "nilmeruo/MP-HDC"
EXPECTED_SHA256 = "0d7ea5ed61e1fe1c31f6d51f3e4f1597f3cb2bd9cda0aeb8bfcd02f4677e8f2f"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact",
        type=Path,
        default=root / "model_eval" / "mp_hdc_v45.npz",
        help="Existing converted inference artifact; no training files are uploaded.",
    )
    args = parser.parse_args()
    artifact = args.artifact.resolve()
    card = Path(__file__).with_name("huggingface_model") / "README.md"
    if not artifact.is_file():
        raise FileNotFoundError(artifact)
    actual = sha256(artifact)
    if actual != EXPECTED_SHA256:
        raise RuntimeError(f"Artifact checksum mismatch: {actual}")
    if not card.is_file():
        raise FileNotFoundError(card)

    token = get_token()
    if not token:
        raise RuntimeError(
            "No Hugging Face token is configured. Run `hf auth login` for the "
            "DanielStrandt account, then retry."
        )
    api = HfApi()
    identity = api.whoami(token=token)
    if identity.get("name") != "nilmeruo":
        raise RuntimeError(
            "The active Hugging Face account is not nilmeruo; refusing to "
            "publish under a different owner."
        )

    api.create_repo(repo_id=REPO_ID, repo_type="model", private=False, exist_ok=True, token=token)
    info = api.repo_info(repo_id=REPO_ID, repo_type="model", token=token)
    if info.private:
        raise RuntimeError(f"{REPO_ID} exists as a private repository; make it public before continuing.")

    card_commit = api.upload_file(
        path_or_fileobj=str(card),
        path_in_repo="README.md",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Add MP-HDC model card",
        token=token,
    )
    artifact_commit = api.upload_file(
        path_or_fileobj=str(artifact),
        path_in_repo="mp_hdc_v45.npz",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Publish pinned P1/P2 inference artifact",
        token=token,
    )
    print(f"Repository: https://huggingface.co/{REPO_ID}")
    print(f"Artifact SHA-256: {actual}")
    print(f"Card commit: {card_commit.oid}")
    print(f"Artifact commit: {artifact_commit.oid}")


if __name__ == "__main__":
    main()

