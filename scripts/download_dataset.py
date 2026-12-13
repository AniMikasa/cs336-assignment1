
import subprocess
from pathlib import Path

import modal

from cs336_basics.modal_utils import (
    app,
    build_image,
    DATA_PATH,
    VOLUME_MOUNTS,
    user_volume,
)


DATASETS = [
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
    "https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz",
    "https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz",
]


@app.function(
    image=build_image(),
    volumes=VOLUME_MOUNTS,
    timeout=3600,
    max_containers=2,
)
def download_data(url: str) -> str:
    output_dir = (
        DATA_PATH if modal.is_local()
        else Path("/root/data")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = url.split("/")[-1]
    output_path = output_dir / filename

    final_path = (
        output_path.with_suffix("")
        if filename.endswith(".gz")
        else output_path
    )

    if final_path.exists():
        return f"Already exists: {final_path}"

    # 下载到临时文件，支持断点续传
    temp_path = Path(str(output_path) + ".part")

    subprocess.run(
        ["wget", "-c", url, "-O", str(temp_path)],
        check=True,
    )

    # 下载完成
    temp_path.rename(output_path)

    # 解压 gzip 文件
    if filename.endswith(".gz"):
        subprocess.run(
            ["gunzip", "-f", str(output_path)],
            check=True,
        )

    # 只有云端运行时才提交 Volume
    if not modal.is_local():
        user_volume.commit()

    return f"Downloaded: {final_path}"


# Modal 云端运行入口
@app.local_entrypoint()
def modal_main():
    for result in download_data.map(DATASETS):
        print(result)


# 普通 Python 本地运行入口
if __name__ == "__main__":
    for url in DATASETS:
        print(download_data.local(url))
