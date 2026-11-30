# AGENTS.md — 改这个仓库的 agent 入口

> 规范源是 [`CONTRIBUTING.md`](CONTRIBUTING.md)；本文件只做路由与判据映射，冲突时以 CONTRIBUTING.md 为准。
> 🔴 本文件不写任何项数/测试数——写死的数字没有闸能抓，必然漂。要数字去 CONTRIBUTING.md 的命令注释或现场 `grep -c`。

## 0 · 30 秒版
1. **先跑基线**：`python -m ruff check .` + `PYTHONPATH=<ComfyUI> python -m unittest discover -s tests -p "test_*.py"`。
2. **改节点参数 = 四处一起动**：`nodes.py` 的 `INPUT_TYPES()` · `README.md`/`README_ZH.md` · 示例 api · 重跑相关生成脚本。新 widget 只能加末尾。
3. **core/ 与热路径零模型名、零同步**：`core/*.py` 不许出现模型名（minimax/h3/moss/qwen/wan/spark/slg/easycache/lazycache），非 `*_cold` 函数不许 `.item()/.cpu()/.tolist()/unique/equal`。有全局红线测试守着。
4. **Registry tripwire**：发布范围代码避免 `os.environ` 读取、`os.system`、`subprocess.*`、`eval/exec`、`shell=True`；`registry-scan` 忽略注释/字符串，例外必须写进 `REGISTRY_ALLOW` 并说明。
5. **示例改动**：仅在新增/修改 `examples/` 工作流或画布布局时，先在活 ComfyUI 上以 512² 真机跑通，留存 result；纯文档提交不重复 GPU 测试，静态机检不替代真机执行。
6. **交 PR 最小集**：`tools/local_ci.py --require-all` + 相关质量门（`tools/quality_gate.py`）。
7. **三禁令**：别给闸接管道（`| tail` 吃退出码）；别把「SKIP/没跑」写成「通过」；别留未跟踪文件。

## 1 · 改什么 → 至少跑什么
| 改了什么 | 至少跑 |
|---|---|
| 任意 Python | `python -m ruff check .` |
| `core/*.py` | 全量 unittest（含红线测试 test_m2a_block_sparse / test_m2a_consolidated / test_hicache 等全局扫描）|
| `nodes.py` INPUT_TYPES | 全量 unittest + 重启宿主确认节点加载 |
| 采样/缓存逻辑 | 同进程 ABA + quality_gate（SSIM/PSNR/LPIPS）|
| `examples/*.json` | 仅在示例内容/布局变更时：512² 真机排队成功 + result.json；schema / 重叠 / UI smoke 是附加门。无变更的纯文档提交不重复 GPU 测试 |
| 发布范围代码 | `tools/local_ci.py --require-all` 的 `registry-scan` PASS |

## 2 · 目录
- `nodes.py` 节点入口 · `core/` 纯模型无关内核（**红线区**：零模型名、非 `*_cold` 零同步）· `lib/` 模型无关引擎（model-aware，可含模型名）· `adapters/` 模型适配 · `tools/` 评测/剖检脚本 · `tests/` L0 · `docs/` 计划与交接 · `examples/` UI+api 示例 · `runs/` 实测产物（不发布）。
