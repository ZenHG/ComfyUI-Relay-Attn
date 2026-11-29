# SECURITY

## 报告漏洞
请勿在公开 issue 披露。用 GitHub Security Advisory（Private Vulnerability Reporting）或邮件联系维护者。

## 范围
本包是 ComfyUI 自定义节点，在用户本机 ComfyUI 进程内运行；不联网、不上传数据、不执行远程代码。模型/权重由用户自备。
主要风险面：反序列化（仅加载用户自己的 .json/计划文件）、显存/内存耗尽（已有预算与回退）。请只加载可信来源的 workflow / 计划文件。
