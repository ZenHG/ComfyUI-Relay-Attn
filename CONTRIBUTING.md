# CONTRIBUTING

## 一句话
改代码 → 跑下面闸 → 全绿再提 PR。没有一道闸可以「这次先跳过」。

```bash
# 静态检查（CI 第一道）
python -m ruff check .

# L0 单元测试（零 GPU；需宿主 ComfyUI 在 PYTHONPATH 上提供 torch/comfy）
PYTHONPATH=/path/to/ComfyUI python -m unittest discover -s tests -p "test_*.py"

# 质量门（端到端，需真机 + ComfyUI 跑图）
python quality_gate.py REFERENCE.png CANDIDATE.png --track image
```

## 红线（core/ 与热路径）
- `core/*.py` 零模型名（minimax/h3/moss/qwen/wan/spark/slg/easycache/lazycache）。
- 非 `*_cold` 函数零 GPU→CPU 同步（`.item()/.cpu()/.tolist()/unique/equal`）。
- 由全局红线测试强制（test_m2a_block_sparse / test_m2a_consolidated 等）。

## 提交纪律
- 不伪造绿；负结果入 `VALIDATION.md` 台账。
- 真实运行耗时从 history execution_start→success 时间戳算（run_prompt elapsed 含排队）。
- 临时文件确认不复用后删除；不留未跟踪文件。
