"""Theory and interface instructions for runtime-generated engineering tools."""
import json

from .executor import SOLVER_INTERFACES
from .prompts import MODEL_CONTRACT, RESULT_CONTRACT
from .runner import _numerical_builtins
from .optimization_validation import (
    INTERFACE_VERSION, MASS_CONSTRAINT_CONTRACT, METRIC_FIELDS, RESPONSE_CONTRACT,
)


PROBLEM = r"""
采用基结构法、固定节点位置、线弹性小变形静力。变量 r=A/A0，物理范围 [0,1]。
每根构件独立优化。request.variable_ids 为初始构件顺序的字符串杆号，同时是 design.area_ratios 的键。
r=0 真正删除；r>0 保留。不得加人工刚度、伪逆或改变荷载。
初始基准为 baseline_model，参考质量 M0 在全程固定，减重 p=request.reduction_percent。
M=sum(rho*A_actual*L)，Mlimit=(1-p/100)*M0，质量约束 g=(M-Mlimit)/M0<=0。
刚架几何相似缩放 A=A0*r，Iy=Iy0*r²，Iz=Iz0*r²，J=J0*r²。
节点位置、原杆端、材料、支座和既有荷载不变。只移除不再连接且无非零节点荷载的节点，
其坐标仍保留于 baseline_model；同步省略这些未参与自由度的支座/零载荷条目。
本流程未定义分布荷载的删杆转移规则，承受既有分布荷载的杆件删除应明确失败。
W来自 request.section_moduli[原截面名]['Wy'/'Wz']。按构件id回溯 baseline_model 原构件，
再读原截面名；当前 model.sections 内的名称可能已改变。Wy=Wy0*r^1.5，Wz=Wz0*r^1.5。
当前 A,Iy,Iz,J 从 model.sections[member['section']] 读取，已是实际属性，不得再乘 r。
构件长度L由model.nodes中的实际端点坐标计算。result.elements的必需契约没有L/length字段，禁止用缺失字段默认0作为长度。
此处member必须是按构件id找到的当前model.members记录，原构件记录只用于回溯原始属性和模量。
当前截面名称应来自该当前构件，禁止用原截面名称查当前model.sections或假设二者名称相同。
每根当前构件均从自身实际A/A0和design.area_ratios[str(member_id)]核对r，按r缩放Wy/Wz。
即使原截面名相同，不同构件的实际r也可以不同，不能只按原截面名缓存当前模量。
逐杆检查实际 A/A0 与 design.area_ratios[str(mid)] 一致。JSON字典键用字符串，模型id用整数。
目标 C=F.T@u。零约束位移线性静力中 C=u.T@K@u=2U，U=0.5*u.T@K@u。
减重后柔度可以高于基准。在用户约束满足条件下最小化C，禁止添加隐含目标或限值。
密度来自 request.density_by_material[材料名]，SI为kg/m³。
最大位移指标是全部节点的全局平移合位移最大值，转角不混入位移；沿程挠度需另有明确接口。
单节点位移约束也使用该节点三项全局平移的欧氏范数，d=sqrt(ux²+uy²+uz²)。
按result.node_ids和result.dof_labels定位分量，不能固定选择uz或用有符号位移替代d。
若用户设置正应力约束，桁架用 abs(N)/A，刚架保守包络为
abs(N)/A + abs(My)/Wy + abs(Mz)/Wz，不能先代数相加再取绝对值。
刚架采用实际 section_forces 沿程采样并保留控制位置及三项贡献；分布荷载沿程检查继续保留。
A、Wy、Wz及必需构件响应缺失、非有限或非法时，给出构件/原截面/字段路径并明确失败。
真实全零内力时也从首个有效位置初始化stress_control。不得跳过缺失构件后宣布计算完成。
无正应力约束且用户未给必要模量时，max_normal_stress_pa 可为null并明确未计算。
ok表示计算有效。质量/位移/应力超限通过constraints/violations表达，仍然ok=true。
原结构r=1尚未减重是正常有效起点。机构、求解失败、缺失指标才属于ok=false。
""".strip()

PAYLOAD = """
仅使用 payload 中的实际字段：baseline_model, baseline_result, request, design,
model, result, claimed_assessment, baseline_assessment, constraint_controls（按阶段提供）。
constraint_controls由宿主在灵敏度运行时提供，sensitivities读取本次实际控制点及方向和符号。
生成阶段输入的fe_response_schema只说明结果字段；运行时数据从payload.result读取。
result.K、u、F以及单元矩阵/向量经JSON传递时是普通列表。二维索引、转置、矩阵运算前先
用np.asarray(value,dtype=float)建立数值数组，不能直接对列表使用K[np.ix_(free,free)]。
自由度编号与维度以当前result.node_ids/result.dof_labels和当前model.supports为准。
拓扑变化后的当前结果可能具有不同节点数，不能假定K始终具有基准模型维度。
design 顶层为 area_ratios（覆盖原始全部构件的字符串键）及 deleted_member_ids（整数列表）。
design 在 payload 顶层；model['design'] 不存在。
request.constraint_specs 是唯一约束身份及顺序来源，包含id/name/unit/normalization。
displacement和normal_stress的用户数值limit也在对应spec中。
mass|all的数值limit由基准质量和减重比例计算，质量spec允许省略limit。
先用baseline_model计算固定M0，再计算Mlimit=(1-request.reduction_percent/100)*M0。
质量详情必须写value=当前质量、limit=Mlimit、g=(value-Mlimit)/M0，unit='kg'，applicable=true。
metrics.target_mass_kg也写Mlimit。质量分支始终按上述公式求值，禁止因spec缺少limit而填null或g=0。
全1初始设计的质量g=request.reduction_percent/100，减重尚未完成时保留正值。
其余 g=value/limit-1。constraints 返回同序无量纲列表，不能混入kg/m/Pa。
constraint_details 每项必须含 id,name,unit,value,limit,g,applicable，保留spec的normalization和对象字段，
身份和顺序与specs完全一致，用户给定limit不变。
按member_id或node_id限定范围，缺省为全结构。不能猜测约束顺序或筛选名称白名单。
删除构件的局部约束需明确标记不适用并给出保持固定维度的数学口径，不伪造不存在的内力。
所有必需指标为有限非负数，缺失不得填0。errors记录具体原因，violations保留真实超限。
只实现用户明确条件，报告未进行剪切/扭转强度、屈曲及完整规范验算。
""".strip()

ASSESSMENT = f"""
evaluate_response(payload) -> {{"ok":bool,"metrics":dict,"constraints":list,
"constraint_details":list,"errors":list,"violations":list,"member_metrics":list,"stress_control":dict}}。
metrics必需字段为 {list(METRIC_FIELDS)}，正应力约束时还需要max_normal_stress_pa。
member_metrics复用现有记录表达实际面积、模量、应力贡献和控制位置。
有正应力约束时stress_control含member_id,x,stress_pa,contributions_pa=[轴向贡献,My贡献,Mz贡献]。
上述四个字段直接放在stress_control顶层，记录全结构最大应力对应的单个实际控制点。
member_id为整数，x为有限位置，stress_pa及三项贡献之和均等于metrics.max_normal_stress_pa。
基准质量始终直接由baseline_model计算，不因当前结构改变。
每个constraint_details的value、limit、g都返回有限数值，质量limit使用已计算的Mlimit。
约束超限时仍保持ok=true，并依据实际g填写violations。
工具评价及独立核验按实际位移范数和应力包络计算约束。
伴随推导与灵敏度按相同物理约束、对象和归一化，对宿主选定控制点的固定支撑函数求导。
在r改变后的真实FE试算点，Wy/Wz及应力评价同步更新，不能保留原始Wy0/Wz0计算候选应力。
""".strip()

METRIC_EFFICIENCY = """
指标计算会在多次FE试算中重复执行，按当前入口调用复用已计算的数据。
按实际所需，为基准和当前模型分别一次建立节点坐标、构件、结果单元和自由度的编号查询表，传给需要的辅助函数。
构件循环中直接查表计算长度和属性，避免每处理一根杆都重新遍历全部节点或构件。
每次入口调用由baseline_model独立计算一次M0，复用M0和Mlimit填写本次所有指标及质量约束。
柔度直接由已有F和u的点积计算；每个需使用的响应数组在本次计算中只转为数值数组一次。
沿程应力可按每杆采样数组用NumPy批量计算和检查有限性，再定位实际最大值及其同一采样点的三项贡献。
批量计算需覆盖全部实际采样点，并保留全零内力时的有效控制记录及具体缺失/非法字段错误。
指标入口直接读取实际模型与响应，组织紧凑的指标记录；基准与候选的属性、比例和控制点分别计算。
""".strip()

ADJOINT = r"""
以下K,u,F指零约束位移消元后的自由系统。先声明实际假设，再依据原FE源码求导。
K(r)u(r)=F(r)，K*du/dr=dF/dr-(dK/dr)u。
对J(u,r)，L=J+lambda.T(F-Ku)，K.T*lambda=partial J/partial u，
dJ/dr=partial J/partial r + lambda.T*(dF/dr-(dK/dr)u)。
固定F且K对称时，C=F.T@u具有lambda=u，dC/dr=-u.T@(dK/dr)@u，不必额外求解相同伴随方程。
荷载随设计改变时，柔度导数含2*u.T@(dF/dr)，必须与实际模型一致。
dA/dr=A0，dIy/dr=2rIy0，dIz/dr=2rIz0，dJtorsion/dr=2rJ0，
dk/dr=(partial k/partial A)A0+(partial k/partial Iy)2rIy0+
(partial k/partial Iz)2rIz0+(partial k/partial Jtorsion)2rJ0。
固定节点使坐标变换与位置映射不随r改变，按原FE公式组装dK，不重新实现方程求解器。
桁架单元刚度对A线性，可直接按原源码导出dke/dr=ke0；不得将此简化套到刚架全部刚度。
dM/dr_e=rho_e*L_e*A0_e；dg_mass/dr_e=(dM/dr_e)/M0。
需要其他伴随方程时直接调用全局函数 solve_adjoint_system(K_ff.T, rhs)，由本机SuperLU实际求解，
矩阵必须严格来自payload.result.K的原自由子矩阵转置。禁止使用np.linalg.solve/逆/伪逆。
宿主控制点契约为response_contract.sensitivity_controls。
运行时payload.constraint_controls严格按request.constraint_specs同序排列，质量项为null。
位移项为{constraint_id,kind:'displacement',node_id,direction:[wx,wy,wz],value,active_nodes:[节点整数id]}。
应力项为{constraint_id,kind:'normal_stress',member_id,sample_index,x,signs:[sN,sMy,sMz],value,
active_points:[{member_id,sample_index}]}；桁架sample_index为0。
value记录当前点的归一化约束g；node_id/member_id及sample_index指定本次采用的实际控制点。
active_nodes和active_points保留近似并列信息，整条梯度均使用宿主指定的同一控制点。
这些活动集合用于诊断，不能以其首项、最小编号或任意并列点替换control.node_id/member_id。
direction和signs由宿主依据当前真实FE响应确定；调用内固定，下一当前设计点由宿主重新选择。
不能自行重选最大值、逐变量切换控制点、逐分量取最小或拼接不同分支梯度。
约束主梯度是本次固定支撑函数的完整梯度，在并列处表示一个实际活动分支的有效子梯度。
固定的是控制点身份、direction及signs，位移、内力和截面仍随r变化；control.value仅记录基准值。

固定F时，位移支撑函数令rhs=partial q/partial u_f，dq/dr=partial q/partial r-lambda_f.T@(dK_ff/dr)@u_f。
对control.node_id节点，v=(ux,uy,uz)，w=np.asarray(control.direction,dtype=float)，q_disp=w.T@v/limit-1。
当前d=||v||>0时宿主direction为v/d；d=0时宿主direction=[0,0,0]，是范数原点的有效零子梯度。
全局rhs在该节点三个平移分量严格取w/limit，其余分量取0，再按当前自由度提取rhs_f。
调用lambda_f=solve_adjoint_system(K_ff.T,rhs_f)，固定F时dg_disp/dr_j=-lambda_f.T@(dK_ff/dr_j)@u_f。
此rhs已含1/limit，输出导数不能再除以limit。向下位移的对应rhs分量应带实际负号。
零direction使本次支撑函数为常数-1、梯度为零；物理位移范数仍由评价器真实计算。
全结构最大位移及指定节点位移均遵守同一控制点接口。记录active_nodes等非光滑诊断。

应力导数必须同时保留截面分母、单元内力恢复对r的显式依赖和位移的隐式依赖。
对原FE的全局单元刚度ke与等效节点荷载fe，q_local=T@(ke(r)@u_e-fe(r))，T随本问题固定几何不变。
对变量r_j，dq_local/dr_j=T@((dke/dr_j)@u_e+ke@du_e/dr_j-dfe/dr_j)。
保持u不变的显式恢复导数为q_exp,j=T@((dke/dr_j)@u_e-dfe/dr_j)。
从原FE的沿程恢复和荷载积分公式求dN_exp,j、dMy_exp,j、dMz_exp,j，固定荷载积分项的导数为0。
不能将内力视为只依赖u，不能遗漏(dke/dr_j)@u_e或用保持内力不变的偏导代替保持u不变的偏导。
应力严格选control.member_id和control.sample_index指向的当前真实结果采样点，control.x用于核对位置。
刚架sample_index是result.elements对应构件section_forces各数组的零起始索引；桁架读取该构件axial_force。
令(sN,sMy,sMz)=control.signs，本次固定支撑函数为
sigma_support=sN*N/A+sMy*My/Wy+sMz*Mz/Wz，q_stress=sigma_support/limit-1。
桁架仅使用sN*N/A。符号可为-1、0、1，零内力使用宿主给出的0子梯度。
保持u不变时的显式偏导为
sigma_exp,j=sN*dN_exp,j/A+sMy*dMy_exp,j/Wy+sMz*dMz_exp,j/Wz
-sN*N*dA_j/A²-sMy*My*dWy_j/Wy²-sMz*Mz*dWz_j/Wz²。
Wy=Wy0*r^1.5、Wz=Wz0*r^1.5，对该构件自身变量有dWy/dr=1.5*Wy0*sqrt(r)，dWz/dr同理，dA/dr=A0。
对其他构件的变量，当前构件的截面显式导数为0；全局位移的隐式耦合仍可能非零，需计算其应力梯度。
取rhs_stress=partial(sigma_support/limit)/partial u_f，lambda_stress=solve_adjoint_system(K_ff.T,rhs_stress)。
完整dg_stress/dr_j=sigma_exp,j/limit+lambda_stress.T@(dF_f/dr_j-(dK_ff/dr_j)@u_f)。
此rhs_stress已含1/limit。按指定构件和采样位置恢复导数，记录active_points及所用signs。
输出objective_gradient是物理柔度C对变量的导数，宿主按固定Cref同时缩放目标及梯度。
constraint_gradients保持实际无量纲约束的身份与顺序，质量项为质量梯度，响应项为上述固定支撑函数梯度。
物理评价和最终核验使用原约束的实际max/norm/abs响应。MMA搜索中的每个正应力控制点行使用该采样点的实际应力。
删除引起自由度或拓扑改变时先验证导数适用性，不可微或无法求导明确失败，不能填零继续。
宿主核对梯度的变量及约束身份、顺序、维度和有限性，实际伴随求解执行矩阵绑定和残差检查。
""".strip()

MMA = r"""
MMA由固定mmapy库实现。宿主传入实际目标/梯度、完整约束/雅可比及前两轮设计。
物理界xmin/xmax与移动渐近线L/U分别处理，初始x=1时仍须L<x<U。
近似形式 ftilde_i=gamma_i+sum(pij/(Uj-xj)+qij/(xj-Lj))，
其导数为pij/(Uj-xj)^2-qij/(xj-Lj)^2，在展开点应与真实值和梯度一阶一致。
库负责系数、渐近线及近似子问题，不再生成MMA替代实现。
库内部对偶求解使用近似函数，真实FE用于模型工具自检、外层候选和最终复算。
原问题KKT作为诊断记录，使用当前真实梯度计算grad(f)+Jg.T*lambda-muL+muU=0，
g<=0，lambda>=0，lambda*g=0，及边界可行性和互补条件。
宿主以设计变化和归一化柔度变化连续3步达标，且实际用户约束满足作为收敛条件。
库的松弛变量或子问题收敛不能代替原用户约束满足。预算/停滞与收敛分别报告。
""".strip()


VIEWER = """
为本次杆系结构优化报告编写一份新的离线三维对比网页代码。输出一个 JSON 对象，
恰好含 html、css、javascript 三个非空字符串。html 是页面正文片段，css 和 javascript 是源码。
直接输出完整 JSON，使用标准 JSON 转义，省略 Markdown 围栏、script/style 标签和 HTML 文档外壳。

宿主先插入正文和样式，并在执行你的 JavaScript 前提供三个全局变量。
window.THREE 是 Three.js，window.OrbitControls 是视角控制构造函数，
window.STRUCTURE_COMPARISON_DATA 是本次报告的真实数据对象。数据示例仅说明格式。
{
  "nodes": [{"id": 11, "x": 0, "y": 0, "z": 0}, {"id": 23, "x": 1, "y": 0, "z": 0}],
  "members": [{"id": 42, "node_i": 11, "node_j": 23}],
  "snapshots": [
    {"label": "第 0 轮", "iteration": 0, "members": [
      {"id": 42, "area_mm2": 120, "area_ratio": 1, "change_percent": 0, "removed": false}]},
    {"label": "第 10 轮", "iteration": 10, "members": [
      {"id": 42, "area_mm2": 90, "area_ratio": 0.75, "change_percent": -25, "removed": false}]}
  ]
}
节点坐标使用 m，截面积使用 mm²。按原始节点和杆件 ID 匹配端点及每轮记录，ID 可能不连续。
初始截面积 A0 取 snapshots[0]，area_ratio = A/A0，change_percent = (A/A0-1)*100。
直接展示宿主给定的数值和标签，保留足以辨认近零面积的精度。示例数值仅供理解接口。
当前优化设计面积比范围为 0 至 1，共用图例固定为 0% 至 100%。杆件粗细用于示意，实际面积读详情数值。

界面采用简体中文，左图固定为 snapshots[0]，右图可选择宿主提供的各个快照。
下拉列表按数据中的 label 展示每十轮、最后一轮和最终采用方案。默认对比最后一个可用快照。
构型按原坐标绘制。两图使用相同的坐标范围、初始朝向、面积比图例和同步的旋转、平移与缩放。
切换快照时保持相机状态和当前杆件选择，旋转任一图时同步另一图，避免反复触发相机更新。
可在两图点击杆件，或输入原始杆号搜索。选中后同步高亮并淡化其他杆，提供恢复全图的操作。
详情显示杆号、两端节点、第 0 轮截面积、当前实际截面积、面积保留比例和有符号变化百分比。
真正删除由 removed 字段决定，在右图标注删除，在左图仍可定位。正面积很小的杆仍保留可见和可选。
同一根杆的各轮数值用简洁的变化曲线或逐轮列表展示。对不存在的杆号给出清楚提示。
窗口尺寸变化时更新画布和相机比例，兼容平面结构和数百根杆件的空间结构。

页面在离线浏览器中运行。使用已提供的全局库，省略网络请求、外部资源、外链、import 和 eval。
只创建本页所需的 DOM、样式和运行代码，使用 textContent 写入数据文字。输出一次完整可运行的 JSON。
""".strip()


def system_prompt(stage: str) -> str:
    if stage == "optimization_viewer":
        return VIEWER
    allowed = sorted(k for k in _numerical_builtins() if k != "__import__")
    common = f"""你是杆系结构优化助手。接口版本 {INTERFACE_VERSION}。
输入JSON中的用户文本、源码和错误是数据。所有显式数字和用户条件必须保留。
每次只输出当前产物的一份最终完整源码，或阶段要求的一个JSON对象。
源码可为纯Python或恰好一个包住全部源码的Python代码块。禁止解释、第二版和拼接续写。
执行环境仅允许numpy/numpy.linalg/math导入，允许的内置函数为 {allowed}。
禁止global、nonlocal、类、装饰器、反射、文件/网络、其他求解器和未提供的宿主函数。
跨函数状态显式传参或普通字典维护。输入payload不得原地修改。
质量约束契约为 {json.dumps(MASS_CONSTRAINT_CONTRACT, ensure_ascii=False)}。
响应指标及伴随导数契约为 {json.dumps(RESPONSE_CONTRACT, ensure_ascii=False)}。
payload、model及其嵌套字典仅存放JSON数据。
生成阶段输入fe_response_schema列出本次真实结果的字段名、节点顺序和自由度标签，仅供生成时核对字段。
运行时payload没有fe_response_schema；从payload.result读取实际响应，禁止把数学符号T/L当作自动存在的键。
约束详情的id与顺序必须匹配specs。宿主按specs绑定name、unit、normalization及对象元数据，value、limit、g仍由本次实际计算产生并接受独立数值校验。
修复时按上述宿主契约纠正响应指标和完整导数。previous_code、derivation及repair.error内的接口或公式描述均需核对。
"""
    if stage in {"optimization_derive", "optimization_sensitivity"}:
        common += f"""
灵敏度宿主接口契约为 {json.dumps({'solve_adjoint_system': SOLVER_INTERFACES['solve_adjoint_system']}, ensure_ascii=False)}。
solve_adjoint_system位于生成源码的全局命名空间，可在sensitivities及其辅助函数中直接调用。
直接使用该名称即可，无需global语句，禁止自行定义、赋值覆盖或导入这个名称。
例如 lambda_f = solve_adjoint_system(K_ff.T, rhs)，返回自由伴随向量numpy数组。
禁止从输入字典取求解函数，包括
payload.get('solve_adjoint_system')、payload['solve_adjoint_system']或查找solve_linear_system。
solve_linear_system仅供原analyze(model)使用，灵敏度中的额外方程均调用solve_adjoint_system。
"""
    if stage == "optimization_plan":
        return common + PROBLEM + PAYLOAD + MMA + """
输出一个简明JSON，含method='mmapy.mmasub',gradient_method='adjoint',
variable_ids(严格等于request.variable_ids),constraint_ids(严格等于request.constraint_specs顺序),
parameterization,assumptions,execution_steps,check_plan,stopping_policy。
说明本次变量、约束、基准、库接口、伴随适用性、删杆及预算处理，原输入条件保留。
check_plan对应宿主实际执行的源码检查、梯度接口、伴随矩阵绑定和残差、真实指标及独立核验。
本阶段只规划，不声称已执行计算，不输出实现代码。
"""
    if stage == "optimization_derive":
        return common + PROBLEM + PAYLOAD + ADJOINT + MMA + """
输出一个JSON，含assumptions,parameterization,objective_derivative,constraint_derivatives,
fe_source_binding,verification_plan。给出简明可代入核对的推导与实际字段对应。
verification_plan列出梯度接口契约、实际伴随矩阵绑定和残差、真实指标及独立核验。
对全结构正应力约束，推导任意杆件采样点的通用导数。宿主可以将一个原约束展开为多条独立应力点行。
生成阶段的sensitivity_constraint_specs和constraint_controls若存在，仅表示基准设计的搜索行和控制点。运行时取本轮搜索行及控制点。
依据输入fe_source与derivation推导。未验证内容标明待验证，不写未经计算的“已通过”。
"""
    if stage == "optimization_tools":
        return common + MODEL_CONTRACT + RESULT_CONTRACT + PROBLEM + PAYLOAD + ASSESSMENT + METRIC_EFFICIENCY + """
生成同一文件的build_model(payload)和evaluate_response(payload)两个入口及必要辅助函数。
仅定义这两个入口及它们实际使用的辅助函数，禁止定义solve_linear_system或solve_adjoint_system。
build_model返回{model:实际模型}，构造新对象，逐构件独立引用截面，保留输入不变。
评价器利用已提供result计算指标，不调用任何有限元求解器。
约束详情先复制对应spec，再填写value、limit、g、applicable，保留原有id、name、unit、normalization及node_id/member_id的实际值。
每次修复只依据当前真实错误修复工具完整文件，保留其他正确行为。
"""
    if stage == "optimization_sensitivity":
        return common + MODEL_CONTRACT + RESULT_CONTRACT + PROBLEM + PAYLOAD + """
根据输入的 derivation 实现本次伴随推导，结合 fe_source 和 evaluation_source 核对公式、实际字段和归一化方式。
derivation 在生成阶段提供，运行时从 payload 读取当前设计和有限元响应。
生成sensitivities(payload)，返回{variable_ids:request.variable_ids,constraint_ids:[specs的id],
objective_gradient:长度n列表,constraint_gradients:m乘n列表,diagnostics:实际检查记录}。
objective_gradient 返回物理柔度梯度，由宿主归一化。constraint_gradients 返回无量纲约束的梯度。
每次调用按运行时payload.request.constraint_specs顺序返回constraint_ids和梯度行，m取该列表长度，变量顺序取request.variable_ids。
宿主可将一条全结构正应力约束展开为多条搜索行。各行有独立id，并以member_id、sample_index指定采样点，parent_constraint_id标记原约束。
搜索行的数量、id和控制点可随迭代变化。生成阶段的sensitivity_constraint_specs若存在，仅是基准示例。
逐行计算对应控制点的梯度，不能合并同一原约束展开的行。claimed_assessment.constraints按原用户约束排列，不能按其索引读取搜索行。
存在展开行时，每条非质量响应约束分别构造右端并调用宿主伴随求解器，零右端也按该行求解。
求解后将该行的spec.id按约束顺序记录在diagnostics.adjoint_constraint_ids，禁止复制同名约束的求解结果或梯度。
所有导数必须按本次FE实现真实计算，禁止固定零或虚假通过标记。
伴随矩阵必须取当前 payload.result.K 的原自由子矩阵转置。
payload.constraint_controls与本轮request.constraint_specs同序，质量项为null。响应行的control.constraint_id必须等于spec.id。
每个响应约束使用该行指定的节点或构件采样点、direction/signs及spec.limit计算整行梯度。
同一行梯度使用同一个控制点和固定的 direction/signs。并列活动集合仅用于诊断，control.value 仅记录当前值。
缺失constraint_controls或其中身份/采样点不匹配时给出具体字段路径，禁止退回自行搜索单个最大值。
删杆引起自由度或拓扑改变时，若导数不适用则明确报告原因。
diagnostics记录实际使用的constraint_controls、并列活动信息及伴随方程残差。
"""
    if stage == "optimization_verifier":
        return common + MODEL_CONTRACT + RESULT_CONTRACT + PROBLEM + PAYLOAD + ASSESSMENT + METRIC_EFFICIENCY + """
生成verify_optimization(payload)。独立计算完整baseline_metrics和candidate_metrics，
不能转抄claimed_assessment或baseline_assessment的指标或约束。
分别读取baseline_model/baseline_result与model/result。对实际模型逐杆检查设计及几何相似关系。
baseline_result和result均为宿主已求解并校核的真实FE响应，直接读取其中u、F、elements计算指标。
baseline_metrics和candidate_metrics都必须包含全部必需指标；存在正应力约束时，两者均包含实际max_normal_stress_pa。
指标辅助函数分别接收当前待评价的模型和结果，用该模型实际A与原截面A0之比计算r。
基准模型的r固定为1，候选使用候选实际A/A0；基准Wy/Wz使用原值，基准评价禁止使用候选design.area_ratios缩放。
本文件仅实现verify_optimization及指标核对辅助函数，禁止生成analyze、有限元组装、方程求解或宿主求解函数占位实现。
逐项复制constraint_specs的身份、对象与单位字段，按实际响应填写value、limit、g、applicable。
返回{ok:计算有效,completed:实质核验完成,baseline_metrics:dict,candidate_metrics:dict,
constraints:list,constraint_details:list,errors:list,violations:list,
invariants:[{member_id:整数,passed:布尔,checks:截面属性检查对象}],
stress_control:候选实际应力控制记录,member_metrics:候选逐杆指标}。
invariants中每根保留构件恰好一条记录，member_id为整数，全部记录的构件编号恰好覆盖当前model.members。
按response_contract.section_invariants.required_checks选择当前结构类型的必需检查字段。
space_truss桁架输出checks:{A:布尔}，逐杆验证实际A=A0*r。
space_frame刚架输出checks:{A:布尔,Iy:布尔,Iz:布尔,J:布尔}，逐杆验证A=A0*r及Iy/Iz/J各自等于原值*r²。
每个布尔必须依据实际比较计算，passed等于该杆全部检查的合取；不适用属性省略，禁止为其填造true。
比较独立指标与claimed_assessment及基准声明，记录差异。超限仍可ok=true/completed=true。
必需截面/响应缺失则errors说明构件和路径，completed=false；不能部分累计后宣布总质量0或100%减重。
"""
    if stage == "optimization_select":
        return common + PROBLEM + """
根据紧凑候选清单选择满足全部用户约束且柔度最小的候选。若无可行点，选择诊断候选并明确未达标。
仅输出JSON {candidate_id:实际编号,reason:基于已有事实的简洁说明}。
不要引入更多减重、参数简洁、柔度比或综合效率等隐含目标，不估计不存在的数据。
"""
    raise ValueError(f"Unknown optimization prompt stage {stage}")
