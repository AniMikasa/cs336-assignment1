from pathlib import Path, PurePosixPath
import modal

SUNET_ID = "peng"
DATA_PATH = Path("data")
DATA_PATH.mkdir(exist_ok=True)

app = modal.App(f"basics-{SUNET_ID}")

user_volume = modal.Volume.from_name(
    f"basics-{SUNET_ID}",
    create_if_missing=True,
    version=2,
)


def build_image(*, include_tests: bool = False) -> modal.Image:
    image = (
        modal.Image.debian_slim()
        .apt_install("wget", "gzip")
        .uv_sync()
    )

    image = image.add_local_python_source("cs336_basics")

    if include_tests:
        image = image.add_local_dir(
            "tests",
            remote_path="/root/tests",
        )

    return image


VOLUME_MOUNTS: dict[
    str | PurePosixPath,
    modal.Volume | modal.CloudBucketMount
] = {
    f"/root/{DATA_PATH}": user_volume,
}

SWANLAB_SECRET = modal.Secret.from_name("swanlab-secret", required_keys=["SWANLAB_API_KEY"])
