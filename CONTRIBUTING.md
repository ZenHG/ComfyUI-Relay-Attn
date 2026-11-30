# CONTRIBUTING

## 一句话
改代码 → 跑下面闸 → 全绿再提 PR。CPU 确定性门不许 SKIP；真机门缺环境必须明确 SKIP，发布预检用 `--require-all` 把 SKIP 变成未过。

```bash
# 静态检查（CI 第一道）
python -m ruff check .

# L0 单元测试（零 GPU；需宿主 ComfyUI 在 PYTHONPATH 上提供 torch/comfy）
PYTHONPATH=/path/to/ComfyUI python -m unittest discover -s tests -p "test_*.py"

# 轻量本地 CI（CPU 门 + 可选真机门；发布前用 --require-all）
python tools/local_ci.py --require-all

# 质量门（端到端，需真机 + ComfyUI 跑图）
python tools/quality_gate.py REFERENCE.png CANDIDATE.png --track image
```

## Registry tripwire 闸
发布范围（git 跟踪文件减去 `.comfyignore`）里，运行时代码不得新增 `os.environ` 读取、`os.system`、`subprocess.run/Popen/call/check_*`、`eval/exec`、`shell=True`；`local_ci` 的 `registry-scan` 会忽略注释和字符串，并只识别真实调用。确需例外时，在 `tools/local_ci.py` 的 `REGISTRY_ALLOW` 写一条带理由的显式例外。历史踩坑：两处 `os.environ.get("H3_SPARK_CUSTOM_NODE_DIR")` 让 v1.0.0 被 Registry 标为 Flagged。

## 示例工作流真机门
新增或修改 `examples/` 中的 UI/API 工作流，push 前必须完成一次真机最小分辨率验收：在活 ComfyUI 上以 512² 或同等最小分辨率实际排队，拿到 `execution_success`、输出图和 `runs/<name>.result.json`。仅当示例内容或画布布局发生变更时执行；纯文档/无示例变更的提交不重复 GPU 测试。静态 schema、节点重叠、UI smoke、docs-sync 只证明接线和文案，不替代真机执行。

## 红线（core/ 与热路径）
- `core/*.py` 零模型名（minimax/h3/moss/qwen/wan/spark/slg/easycache/lazycache）。
- 非 `*_cold` 函数零 GPU→CPU 同步（`.item()/.cpu()/.tolist()/unique/equal`）。
- 由全局红线测试强制（test_m2a_block_sparse / test_m2a_consolidated 等）。

## 提交纪律
- 不伪造绿；负结果入 `VALIDATION.md` 台账。
- 真实运行耗时从 history execution_start→success 时间戳算（run_prompt elapsed 含排队）。
- 临时文件确认不复用后删除；不留未跟踪文件。
