## Modal 接口

- 进行训练前，参考 cs336_basics/modal_utils.py 中的环境配置，直接调用其中的配置，比如 `@app.function(image=build_image(), volumes=VOLUME_MOUNTS, ...)`
- 本地 `DATA_PATH` 是相对路径 `data/`；云端 `VOLUME_MOUNTS` 会把 `user_volume` 挂载到 `/root/data`；目前已经在云端创建了名字为`basics-peng`的 volume ，使用这个存储节点
- 注意在远程需要使用`user_volume.commit()`将容器中`data`目录下面的数据同步到 volume 中


## PyTorch 使用限制

原则上禁止使用 `torch.nn`、`torch.nn.functional`、`torch.optim` 下的任何定义，包括通过别名或间接导入调用。通用例外只有以下三类：

1. `torch.nn.Parameter`。
2. `torch.nn` 的容器类，如 `Module`、`ModuleList`、`Sequential`。
3. `torch.optim.Optimizer` 基类。

其他 PyTorch 定义可用

## 测试

- 未经用户明确要求，不得自行运行 `pytest`，包括通过 `uv run pytest` 或 `python -m pytest` 调用。

## 作业报告

- 代码实现类题目的解答统一使用模板 `见 []()。`，在方括号中填写实现名称，在圆括号中填写实现文件路径。


