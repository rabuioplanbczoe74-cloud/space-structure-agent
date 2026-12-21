# 论文算例输入与运行说明 (`paper_cases/`)

本目录收录论文《面向空间杆系基结构优化的自然语言交互 LLM-Agent 框架》（*A Natural-Language Interactive LLM-Agent Framework for Ground Structure Optimization of Spatial Skeletal Structures*）第 4 章两套三维空间刚架算例的完整自然语言输入文本。

## 目录结构

```text
paper_cases/
  case1_171bar/
    prompt.txt     # 算例1（48节点171杆三维悬臂刚架）完整自然语言输入
  case2_330bar/
    prompt.txt     # 算例2（87节点330杆三维L型三约束刚架）完整自然语言输入
```

## 论文运行参数配置

在项目根目录的 `.env` 中配置好 `DEEPSEEK_API_KEY` 后，建议设置以下与论文第 4.1 节一致的数值收敛容差与预算参数：

```dotenv
DEEPSEEK_MODEL_NAME=deepseek-flash
OPTIMIZATION_SECONDS=2400
OPTIMIZATION_DESIGN_TOLERANCE=5e-3
OPTIMIZATION_TOLERANCE=1e-5
```

## 运行命令

### 1. 算例 1（171 杆三维悬臂刚架，质量约束）

```powershell
python main.py --prompt (Get-Content -Raw -Encoding UTF8 paper_cases/case1_171bar/prompt.txt)
```

### 2. 算例 2（330 杆三维 L 型悬臂刚架，质量 + 位移 + 应力三约束）

```powershell
python main.py --prompt (Get-Content -Raw -Encoding UTF8 paper_cases/case2_330bar/prompt.txt)
```
