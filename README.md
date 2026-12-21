# 面向空间杆系基结构优化的自然语言交互 LLM-Agent 框架

> **A Natural-Language Interactive LLM-Agent Framework for Ground Structure Optimization of Spatial Skeletal Structures**
>
> 本仓库公开论文配套的完整智能体框架源码、各阶段提示词以及论文第 4 章两套空间刚架算例的自然语言输入（详见 [`paper_cases/`](paper_cases/README.md)）。

---


本程序使用 **空间桁架 `space_truss`** 和 **空间刚架 `space_frame`** 模型，由 **DeepSeek + LangGraph** 完成解析、澄清、规划、推导、代码生成、执行、校核和报告，并支持基结构法 MMA 截面优化。明确坐标平面和运动学假设的二维杆系可嵌入对应模型，板壳等结构类型会被校验拒绝。

**有限元建模与结果恢复代码由配置的大模型在每次分析时生成，线性方程统一在本机使用 SciPy/SuperLU 求解。** 单元刚度、坐标变换、分布荷载、整体组装、边界处理和内力恢复来自本次生成的 `generated_solver.py`，生产程序不内置这些有限元实现。生成代码通过宿主固定接口取得自由位移，不再自行编写方程求解算法，也没有失败后的备用算法。

大模型通过配置的云端 API 完成自然语言理解、规划、推导与代码生成。矩阵分解和线性方程求解在本机 Python 子进程执行，不调用远程方程求解服务。

## 快速开始

需要 Python 3.10 或更新版本，以及 DeepSeek API 密钥。Windows PowerShell：

```powershell
cd space-structure-agent
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

在 `.env` 中填写 `DEEPSEEK_API_KEY`，随后启动。

```powershell
.\.venv\Scripts\python.exe main.py
```

逐行输入或完整粘贴自然语言，内容可包含空行。完成后单独输入一行 `END` 并回车提交。如果缺少材料、截面、局部轴或约束，只按程序实际检查出的错误提问，用户可持续补充直到模型完整，每次补充也以单独一行 `END` 提交。单独输入 `q` 立即取消。现有 Python 环境已装依赖时也可直接 `python main.py`。

命令行也支持直接传入描述、调整运行参数和查看帮助。

```powershell
python main.py --prompt '在这里填写完整结构描述'
python main.py --prompt (Get-Content -Raw -Encoding UTF8 paper_cases/case1_171bar/prompt.txt) --max-retries 2 --execution-timeout 60
python -m space_agent --help
```

工作目录可以在其他位置，默认 `.env` 和相对输出路径均相对于本项目目录。

## 本机线性方程接口

执行器向生成模块的全局命名空间注入 `solve_linear_system(K_ff, F_f) -> u_f`，生成代码无需导入该函数。`K_ff` 为完整原始自由刚度子矩阵，`F_f` 为同序一维荷载向量，返回值为一维 `numpy.float64` 位移数组。有限元入口仍为 `analyze(model)`，原有 `K、F、u、reactions、elements` 等结果字段保持不变。

自由度非空时，每次分析恰好调用一次该接口；全约束模型保持全零节点位移，无需调用方程求解，仍须恢复固定端内力。宿主使用 `scipy.sparse.linalg.splu` 对本机 CSC 稀疏矩阵分解，并调用其 `solve` 方法；传入矩阵不加刚度、不改荷载。原有稠密组装和结果输出接口保持不变，仅自由子系统转成 CSC 格式求解。接口依据见 [SciPy 官方 splu 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.splu.html)。

生成代码不得遮蔽该接口、调用后丢弃返回值，或改用 `numpy.linalg.solve/inv/pinv/lstsq`、手写消去、其他分解/迭代求解。奇异矩阵、非有限输入或非有限解必须明确失败，不能通过伪逆、人工弹簧、对角加小数、删自由度或其他算法兜底。稳定性、残差、平衡和能量校核继续保留。

宿主在 `execution.json` 的 `linear_solver` 中记录接口、求解器、SciPy 实际安装版本、调用状态及与原自由子系统/返回解的核对结果，Word和Markdown报告读取同一份记录。全约束显示“无需调用”，不能写成已使用SuperLU；未记录也不能推断已调用。SciPy若不暴露原生SuperLU版本，记录 `superlu_version=null` 与 `version_status=not_exposed_by_scipy`，报告明确说明，不将SciPy版本冒充SuperLU原生版本。

## 支持的结构与范围

| 类型 | 自由度 | 单元与输出 |
| --- | --- | --- |
| `space_truss` 空间桁架 | 每节点 ux、uy、uz | 三维轴向杆；节点位移、轴力、三方向反力 |
| `space_frame` 空间刚架 | 每节点 ux、uy、uz、rx、ry、rz | Euler–Bernoulli 空间梁柱；节点位移及转角、局部六分量杆端力、六分量反力 |

支持任意正整数节点/构件编号、逐构件分配材料与截面、三维任意方向构件、显式零位移支座，以及节点力和节点力矩。桁架不接受节点力矩。

当前分析范围为线弹性、小位移、静力、单一荷载工况。刚架节点刚接，采用 Euler–Bernoulli 空间梁单元；支持节点荷载，以及梁上的均布、三角形、梯形、部分区段和叠加分布荷载，方向可按全局或局部坐标输入。空间桁架保持仅轴向杆单元，承受分布荷载的构件应使用空间刚架梁单元。

不支持杆端释放、非零支座位移、分布力矩、面载、温度、自重自动生成、弹簧支座、屈曲、动力、材料或几何非线性。相关描述会要求澄清，不会静默改成其他问题。桁架与刚架不在同一模型混用。

刚架必须给出截面局部方向：`orientation` 为全局参考向量，将其投影到垂直杆轴的平面后得到局部 y 轴，局部 z = x × y。参考向量不能平行杆轴。`Iy`、`Iz` 必须与此坐标一致。材料需 E 和 G，或 E 和明确的泊松比 nu；后者可通过各向同性关系计算 G。**已经给定 E、G 时，不需要再提供或确认 nu。**

## 分布荷载的输入与恢复

自然语言可以写“构件1整段施加沿全局z负方向1200 N/m均布荷载”，或“构件2从距i端0.5 m至1.5 m，局部y向强度从0线性增至2000 N/m”。必须给出明确方向和区段；“整段”表示完整构件范围。

结构化模型使用 `distributed_loads` 列表，没有分布荷载时可省略或使用 `[]`。列表中的一项示例：

```json
{
  "member_id": 1,
  "coordinate_system": "global",
  "start": 0.0,
  "end": 1.0,
  "q_start": [0.0, 0.0, -1200.0],
  "q_end": [0.0, 0.0, -1200.0]
}
```

`start/end` 为沿局部 x、从 i 端起算的相对位置，满足 `0 <= start < end <= 1`；`q_start/q_end` 是区段起终点的三分量线载荷，单位 N/m，两端相同为均布，不同则线性变化。多条记录叠加。无节点集中荷载时使用 `loads:[]`。

生成代码必须积分形成包含节点力矩的梁一致荷载，不能简单均分成节点力。杆端力按局部刚度乘位移减去一致荷载恢复，并由真实分布力沿程积分生成至少21个截面采样，含端点和全部载荷分界。弯矩图使用这些沿程数据，不把两端弯矩直接连成直线。

## 工作流与错误反馈

```text
输入 → 解析与模型校验 ─→ 信息缺失 → 提问 → 用户补充 → 重新校验
          ↓ 完整
        规划 → 推导 → 生成完整源码 → 独立子进程执行 → 程序校核
          ↑                                                   ↓
          └──────── 错误记录 + 修正建议 ← 未通过且可重试 ────────┤
                                                              ↓
                                              通过或用尽尝试 → 报告
```

`MAX_RETRY_COUNT=2` 表示初次尝试失败后还可重试 **2 次，共最多 3 次**。每次重新请求 DeepSeek 生成完整代码，保留上一次代码及校核错误作为反馈。超过重试次数仍会输出明确标记“未通过校核”的报告。校核失败不会被大模型的解释改为通过。

输出目录示例：

```text
outputs/analysis_日期_时间/
  input.txt                 原始描述及澄清补充
  model.json                经校验和归一化的 SI 模型
  parse_response.txt        解析的原始模型回复
  clarification.json        缺失信息及解析说明
  attempt_01/
    plan.json               求解规划
    derivation.json         理论公式
    generated_solver.py     DeepSeek 生成的有限元源码，调用本机线性接口
    model.json              此次执行的模型
    result.json             K、F、u、反力及单元矩阵/杆端力
    stdout.log / stderr.log 执行日志
    execution.json          执行状态、耗时和宿主线性求解器记录
    verification.json       程序校核结论
    feedback.json           失败后的修正反馈（如有）
  attempt_02/               重试记录（如有）
  verification.json         最终校核结果
  summary.json              最终状态与尝试历史
  structure.png             结构与放大变形图（校核通过时）
  force_diagram.png         真实节点荷载与分布荷载示意图
  fem_viewer.html           离线有限元三维结果与逐杆内力曲线
  fem_viewer_response.txt   本次网页生成的原始回复
  report.docx               主结果报告 Word文档
  report.md                 辅助文本记录
```

主报告输出为 **Word 文档 `report.docx`**，包含模型与荷载、位移转角、支座反力、杆端内力、截面采样极值、受力示意图、放大节点位移图和校核记录。节点位移图按变形后的节点连线。校核通过后，LLM 为本次分析生成交互页面代码，程序将实际有限元数据和本机 Three.js 打包为 `fem_viewer.html`。在桌面 Word 中按住 Ctrl 点击「打开有限元三维结果」，或直接用浏览器打开 HTML，可按杆号查看轴力、剪力、弯矩和扭矩沿程曲线。分享时将 Word 和 HTML 放在同一个文件夹。网页生成失败时，Word 仍提供受力和变形总图、数值表和校核结果。

报告表格和“通过/失败”标签由程序直接生成。附加说明由 DeepSeek 生成，生成失败也不会丢失已有数值及校核记录。失败也输出明确标记失败的 Word 诊断报告。报告生成仅需 python-docx 依赖，无需安装 Word、Pandoc、LaTeX 或 Jupyter。

## 程序校核与生成代码约定

DeepSeek 生成的代码仅导入 NumPy / math，提供 `analyze(model) -> dict`，不自行读写文件、访问网络、打印结果或导入SciPy。方程求解仅调用已注入的 `solve_linear_system`；执行器负责输入、求解调用证据与严格JSON序列化。返回值必须包含：

- 排序后的 `node_ids`、`dof_labels`，完整 `K`、`F`、`u`、`reactions`。
- 每个构件的自由度索引、全局单元刚度 `stiffness_global` 和 `end_forces_global`。
- 桁架返回正拉负压的 `axial_force`；刚架返回 `transformation`、`stiffness_local`、`end_forces_local`、`equivalent_nodal_load_local/global` 和沿程 `section_forces`（x、N、Vy、Vz、T、My、Mz）。

宿主不含单元刚度公式、组装或内力恢复实现；除本机通用线性方程接口外，继续进行独立一致性校核：维数与有限数、自由度及构件覆盖、显式约束、刚度对称与约束后正定、单元刚体运动、刚度与荷载组装、`Ku-F` 残差、反力、`q = k_e u_e - f_equivalent`、等效荷载变换与真实合力合矩、外力虚功、沿程截面平衡、局部/整体转换、整体力和力矩平衡以及能量一致性。可拦截“内力平衡但位移全部为零”或“均分节点力而漏固定端力矩”的错误。构件引用的材料与截面直接传入生成代码。

由于单元刚度也来自生成代码，这些一致性校核无法独立证明它采用的刚度公式就是正确的理论公式。因此本项目提供独立解析解基准测试；实际模型的建模假设与生成源码仍需结合结果审阅。程序不会用伪逆、补弹簧或人为清零残差来掩盖机构和奇异矩阵。

执行采用独立 Python 子进程、导入/AST 检查、受限执行接口、超时和输出大小上限，子进程不会继承 API 密钥。这些措施降低意外执行风险，**不构成操作系统安全沙箱**。

## 配置

DeepSeek Flash 使用以下配置。`DEEPSEEK_THINKING` 留空时采用平台默认的思考模式和强度 `high`，也可填写 `enabled` 或 `disabled`。

```dotenv
DEEPSEEK_API_KEY=your_deepseek_api_key
DEEPSEEK_API_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL_NAME=deepseek-flash
DEEPSEEK_THINKING=
DEEPSEEK_MAX_TOKENS=16384
DEEPSEEK_API_RETRIES=2
```

| 变量 | 默认值 | 含义 |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` | 无 | DeepSeek API 密钥 |
| `DEEPSEEK_API_BASE_URL` | `https://api.deepseek.com` | DeepSeek API 地址 |
| `DEEPSEEK_MODEL_NAME` | `deepseek-flash` | 模型名，可修改 |
| `DEEPSEEK_THINKING` | 空 | 思考设置，空值表示不传该设置 |
| `DEEPSEEK_MAX_TOKENS` | `16384` | 最大生成长度；响应截断会报错而不会执行残缺代码 |
| `API_TIMEOUT` | `180` | 单次 API 请求超时秒数 |
| `DEEPSEEK_API_RETRIES` | `2` | 临时网络/API 故障后的额外重试次数 |
| `CODE_EXECUTION_TIMEOUT` | `45` | 每次代码执行的超时秒数 |
| `MAX_RETRY_COUNT` | `2` | 校核或生成失败后的额外计算尝试次数 |
| `MAX_MODEL_DOFS` | `900` | 模型总自由度上限；当前稠密组装/输出，自由子系统用CSC/SuperLU求解 |
| `OUTPUT_DIR` | `outputs` | 输出根目录 |

接口与工作流文档见 [DeepSeek 接口说明](https://api-docs.deepseek.com/) 和 [LangGraph StateGraph](https://docs.langchain.com/oss/python/langgraph/graph-api)。

## 退出码说明

校核通过返回 `0`，分析、执行或校核失败返回 `1`，缺少配置或澄清阶段取消返回 `2`，按 `Ctrl+C` 中断返回 `130`。

## 代码目录

```text
main.py
space_agent/
  cli.py          命令行交互和连续澄清
  config.py       配置与超时/重试设置
  workflow.py     LangGraph 状态与条件路由
  llm.py          DeepSeek API、JSON 提取及截断检查
  prompts.py      各阶段提示词与严格数据约定
  models.py       输入规范化与完整性校验
  executor.py     生成代码静态检查及子进程管理
  runner.py       子进程执行入口，不含有限元算法
  linear_solver.py 本机SciPy/SuperLU线性接口与求解器版本记录
  validation.py   通用矩阵与物理一致性校核
  reporting.py    固定数值表、报告和三维绘图
  figures.py      受力总图
  word_report.py  Word报告排版与图表嵌入
paper_cases/
```

## 基结构法截面优化

在自然语言结构描述中同时给出减重百分比和材料密度即可请求优化。用户指定的其他限值和截面模量会随优化请求保存。没有优化要求时沿用有限元分析流程。

```mermaid
flowchart TD
    A[自然语言与真实缺项补充] --> B[明确初始模型与逐杆变量]
    B --> C[生成有限元源码并校核初始结构]
    C --> P[LLM优化规划与变量约束核对]
    P --> D[生成截面变换和评价工具并自检]
    D --> E[推导和生成伴随灵敏度并检查接口及方程残差]
    E --> F[生成独立核验器并检查基准和扰动模型]
    F --> G[实际模型与有限元分析]
    G --> H[数值校核与独立指标核验]
    H --> I[伴随灵敏度与收敛判断]
    I --> J{继续搜索}
    J -- 是 --> K[调用mmapy更新截面比例]
    K --> G
    J -- 否 --> L{已完成至少一轮MMA}
    L -- 是 --> M[对末轮模型复算与独立核验]
    L -- 否 --> N
    M --> N[Word报告与逐轮记录]
```

MMA 使用固定开源包 `mmapy==0.3.1`，来源为 [GCMMA-MMA-Python](https://github.com/arjendeetman/GCMMA-MMA-Python)，采用 GPL-3.0-or-later，发布和分发应遵守该许可证并保留来源。伴随、指标及核验代码由本次 DeepSeek 请求生成。MMA 子问题在受控子进程调用库，数值超时可以终止；各轮及最终复算复用同一份有限元源码，并核对 SHA256。

每根杆件的截面面积比 `r=A/A0` 是一个独立设计变量。几何相似刚架截面的 A 随 r 缩放，Iy、Iz、J 随 r² 缩放，Wy、Wz 随 r^1.5 缩放。精确零比例执行真实删杆，正比例保留，不作隐含阈值剪裁。未连接且无非零节点荷载的节点从当前自由度系统中移除，原坐标保存在基准模型。当前保留既有分布荷载，删除承受此类荷载的构件会明确失败，需要先明确荷载处理规则。

参考质量固定来自初始结构。质量约束为 `(M-Mlimit)/M0<=0`，其他用户限值为 `value/limit-1<=0`。有效计算可以暂时违反设计约束。收敛、预算停止、停滞及最终候选可行性分别记录。

### 提示词与公式

`optimization_prompts.py` 复用现有模型/响应契约，集中定义优化问题、实际字段路径、执行环境及公式。

| 阶段 | 内容与实际检查 |
| --- | --- |
| 原解析阶段 | 解析优化请求，缺少百分比、密度及必要模量时由程序提问 |
| optimization_plan | 根据本次变量、约束和预算形成优化规划并检查身份 |
| optimization_tools | 生成 build_model/evaluate_response，先检查源码，再用原FE结果自检全1比例 |
| optimization_derive | 根据原FE源码给出简明伴随推导、假设、导数和验证计划 |
| optimization_sensitivity | 生成 sensitivities，核对梯度接口、实际伴随方程矩阵绑定和残差 |
| optimization_verifier | 生成 verify_optimization，独立重算基准与候选指标和逐杆截面关系 |
| 最终复算（宿主） | 对最后一轮完成候选评价的 MMA 设计重新计算并独立核验 |

一般伴随公式采用 `Kᵀλ=∂J/∂u`、`dJ/dr=∂J/∂r+λᵀ(dF/dr-(dK/dr)u)`。固定荷载、对称刚度及零约束位移的柔度具有 `λ=u`，导数为 `-uᵀ(dK/dr)u`。需要其他伴随方程时调用受控本机 SuperLU，矩阵与实际原自由刚度转置绑定。宿主检查梯度身份、顺序、维度和有限性，实际伴随求解记录矩阵绑定和方程残差。源码检查、工具自检与独立核验分别保存证据。

最大位移或应力存在并列控制位置时，宿主依据当前真实 FE 响应选定控制节点或构件采样点，并固定本次梯度计算的位移支持方向和内力符号。每个新设计点重新选择控制信息，并对所选支撑函数计算一致的伴随梯度。实际约束值和最终核验始终使用全局最大响应。`sensitivities` 下的 `constraint_controls.json` 保存控制信息，KKT 记录所用子梯度类型。

### 预算与结果查询

新增配置均在 `config.py`，可通过同名环境变量设置。默认上限为200次MMA外层迭代、400次评价请求、300秒累计数值执行，其中预留60秒及1次评价用于最终复算和核验。`OPTIMIZATION_MAX_ITERATIONS`、`OPTIMIZATION_MAX_EVALUATIONS`、`OPTIMIZATION_SECONDS`、`OPTIMIZATION_FINAL_RESERVE` 分别控制以上参数。`OPTIMIZATION_TOLERANCE` 默认1e-5，控制归一化柔度变化。收敛容差仅用于数值收敛判断。

`OPTIMIZATION_DESIGN_TOLERANCE` 单独控制相邻两轮面积比的最大变化，省略时沿用 `OPTIMIZATION_TOLERANCE`。收敛要求设计变化与归一化柔度变化连续3步达标，并满足全部用户约束。例如可分别设置 `OPTIMIZATION_DESIGN_TOLERANCE=1e-2`、`OPTIMIZATION_TOLERANCE=1e-7`，并用 `OPTIMIZATION_MAX_ITERATIONS=200` 设置迭代上限。KKT残差保存为逐轮诊断记录。旧的 `OPTIMIZATION_KKT_TOLERANCE` 配置保留读取兼容性，收敛判定采用上述变化量与约束条件。

LLM等待时间单独统计，修复不恢复已经使用的预算。初始点编号0，已申请和实际完成的MMA迭代分别记录。每个外层候选进行真实有限元计算、指标检查和独立核验。搜索停止后，直接复算和核验最后一轮完成候选评价的设计，分别记录收敛状态和约束是否达标。若未完成任何 MMA 迭代，仅展示第 0 轮基准。

下一轮时间预测包含一次外层候选评价、伴随灵敏度、独立核验、MMA及收敛检查，并采用20%的预测余量。`history.json` 和 `mma_trace.json` 每轮的 `next_iteration_budget` 保存预计评价数、分项耗时和可用搜索时间。`OPTIMIZATION_SECONDS` 设置累计数值时间上限，例如 `2400` 表示40分钟。

伴随灵敏度及控制点保存于 `sensitivities`。每次 `validation.json` 记录变量/约束身份、顺序、梯度维度和有限性检查的实际结果。实际调用伴随求解器时，`linear_solver.json` 记录原自由刚度矩阵绑定和方程残差。报告按这些实际记录展示检查结果。

优化输出位于本次分析目录的 `optimizations/optimization_时间`。`report.docx` 展示最终候选和过程曲线，`history.json` 提供逐轮候选路径，`evaluations/candidate_编号` 保留实际模型、响应、指标和检查，`artifacts` 保存本次生成的源码、原始回复、版本和摘要。历史错误归档保留，当前状态使用本轮实际检查。

新增业务模块包括 `optimization_validation.py`（契约与数值比较）、`optimization_generation.py`（生成与定向修复）、`optimization_workflow.py`（预算及MMA联调）、`optimization_reporting.py`（同一事实数据输出Word和Markdown）。生产路径不导入测试夹具。

## 论文算例与复现

论文第 4 章的两套三维空间刚架算例（171 杆悬臂刚架、330 杆 L 型三约束刚架）的完整自然语言输入文本与运行参数说明收录于 [`paper_cases/`](paper_cases/README.md)。

## 开源许可与第三方声明

- 本项目调用开源 MMA 求解器包 `mmapy==0.3.1`（来源：[GCMMA-MMA-Python](https://github.com/arjendeetman/GCMMA-MMA-Python)，采用 **GPL-3.0-or-later** 许可），公开发布与二次分发应遵守 **GNU General Public License v3.0 or later (GPL-3.0-or-later)** 协议并保留上游署名。
- 离线三维交互视图内嵌的 Three.js 构建文件位于 `space_agent/assets/three-viewer.bundle.js`，其 MIT 许可声明见 [`space_agent/assets/three.LICENSE.txt`](space_agent/assets/three.LICENSE.txt)。
- 详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
