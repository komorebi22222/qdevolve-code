# QDEvolve / QDCoevolve — paper experiment code

依据[项目网站](https://komorebi22222.github.io/qdevolve/)所链接论文整理的独立源码目录。
论文文件 SHA256：`5c2a28549c1a73fbb17a96608f88fa76b516be3293ed5dafdded015d676e8aba`。
配置依据、PDF 页码和未明确的参数见 [PAPER_PROTOCOL.md](docs/PAPER_PROTOCOL.md)；
机器可读设置见 [paper_protocol.yaml](configs/paper_protocol.yaml)。

本目录包含方法实现、任务环境、提示、初始程序、规则对手、基线适配、评价代码和测试。
**不包含实验结果、历史演化策略、模型权重、训练 checkpoint、日志、视频或论文 PDF。**
原有研究目录与结果均未修改。这里整理的是论文设置对应的可运行代码，未重新开展完整
100 轮实验，也不声称重新整理后的运行会逐值重现论文表格。

## 实验设置

所有论文演化配置使用 Qwen3.6-27B，开启 thinking，temperature=0.7、top-p=0.95。
每次搜索为 100 个提案槽；保留 Pilot 时为 30＋70，去 Pilot 时为 0＋100。
修复调用、初始程序评估、校准与对手刷新单独记账，100 个槽不等于100次模型请求。

| 实验域 | 环境与接口 | 搜索及评估 |
|---|---|---|
| 协作 | 十任务；10机器人、300步；`10×61`观测、`10×2`连续动作 | QDEvolve/AdaEvolve/OpenEvolve/ShinkaEvolve；8训练、32验证；5个训练候选中选1，200测试场景 |
| 统一追逃 | 同一游戏的 runner/pursuer 两角色 | 每角色100提案；4演化＋4 MARL；MARL每角色5M团队环境步；40 Official＋42 Cross-play |
| MCTF | PyQuaticus 3v3、160×80场地、600模拟秒；统一阵营适配 | 4演化＋4 MARL；24验证；40 Official＋42 Cross-play；最终胜负只按夺旗差值 |

协作使用论文的统一300步、61维旧任务实现，**不使用后来 Fresh 100步与 Supplement
难任务拼接的版本**。协作表不额外加入论文未使用的 MARL 对照。

论文没有给出的参数明确归入“实现默认值”：例如具体随机种子与场景编号、追逃详细物理、
MCTF MARL训练步数及部分选模细节。默认 seed42 只是代码默认值，不表示论文提供了多种子
统计。追逃默认2追1逃、220步、目标保持8步；其验证按每角色12场、双方共24场解释，可覆盖。
MCTF保留已有 improved MARL 配置，默认200k环境步，包含该配置原有的模仿初始化；这些细节
均不是论文明确规定，见 [MCTF设置说明](docs/mctf_portability.md)。

## 目录

```text
QDEvolvePaperCode/
  run.py, run.sh, setup.sh   统一启动与依赖安装
  configs/                  论文协议、待运行面板的示例输入
  requirements/             VMAS/MCTF环境及锁定上游基线
  experiments/
    cooperation/            论文十任务、QDEvolve、三基线、三消融
    pursuit_escape/         统一追逃、QDCoevolve、七基线、三消融
    mctf/                   PyQuaticus、QDCoevolve、七基线、三消融
  docs/                     论文对应关系、来源与移植说明
  scripts/                  源码校验、清洁审计与源码打包
  tests/                    发布入口与论文协议检查
  MANIFEST.json             源码文件SHA256
```

三域保留独立引擎快照并用子进程隔离导入，避免同名 `skydiscover`、`suite` 等模块串用。
OpenEvolve 与 ShinkaEvolve 分别固定在论文版本 `411fb59` 与 `9912af1`。

## 安装与离线检查

已有 Conda 时运行：

```bash
bash setup.sh all
# 可只安装一个域所需的环境：bash setup.sh vmas / mctf
bash run.sh check --suite cooperation
bash run.sh check --suite pursuit_escape
bash run.sh check --suite mctf
python3 scripts/verify_package.py
```

环境默认安装到 `~/.cache/qdevolve/envs/`，不写入源码目录。VMAS使用Python3.11，
MCTF使用Python3.10，以兼容本地PyQuaticus依赖。默认CPU Torch；可设置 `TORCH_INDEX_URL`。
上游基线按 Git commit 安装；`QDEVOLVE_INSTALL_UPSTREAM=0` 可跳过可选依赖。

也可以指定已有兼容解释器：

```bash
python3 run.py check --suite cooperation --python /path/to/vmas/bin/python
python3 run.py check --suite mctf --python /path/to/mctf/bin/python
```

`check`不请求LLM；`check --search`在协作/MCTF上额外执行临时目录中的mock搜索。
追逃合同测试可在该域执行 `python run.py test`。完整新服务器安装尚未重新下载验证；
实际离线验证范围见 [VALIDATION.md](docs/VALIDATION.md)。

## 模型连接与运行

需要外部 OpenAI-compatible 模型服务；本包不下载或启动模型。参考 `.env.example`，在
shell中导出服务端点及密钥。Shinka还需要本地MiniLM，路径通过 `--embedding-path` 指定；
模型文件不在源码包内。

```bash
export QDEVOLVE_API_BASE=http://127.0.0.1:8001/v1
export OPENAI_API_KEY=local-vllm
export QDEVOLVE_API_KEY=local-vllm

# 先检查命令；--dry-run不创建输出或提交请求。
bash run.sh run --suite cooperation --method QDEvolve --task crossing --seed 42 --dry-run

# 正式搜索；所有新产物写入显式指定的独立目录。
bash run.sh run --suite cooperation --method QDEvolve --task crossing \
  --seed 42 --output outputs/cooperation/crossing/QDEvolve/seed42
bash run.sh run --suite pursuit_escape --method QDCoevolve \
  --seed 42 --output outputs/pursuit_escape/QDCoevolve/seed42
bash run.sh run --suite mctf --method QDCoevolve \
  --seed 42 --output outputs/mctf/QDCoevolve/seed42

# 同一入口选择AdaEvolve/OpenEvolve/ShinkaEvolve；竞争域还支持IPPO/MAPPO/VDN/QMIX。
bash run.sh run --suite cooperation --method ShinkaEvolve --task exploration \
  --embedding-path /path/to/all-MiniLM-L6-v2 --output outputs/cooperation/exploration/ShinkaEvolve/seed42
```

协作任务列表：aggregation、flocking、shaping、encircling、crossing、coverage、exploration、
pursuing、bridging、clustering。协作 pursuing 是合作跟踪，不能与对抗追逃角色混用。
恢复搜索在原命令后加 `--resume`；不得修改原配置、预算、源代码或已冻结的模型身份。
不提供从历史研究结果导入策略的入口。

## 消融

```bash
# 协作：仅成功率排序、去Pilot、同时去两项。
bash run.sh run --suite cooperation --method QDEvolve --task coverage \
  --variant no_mpe --output outputs/ablations/cooperation/coverage/no_mpe
# 将variant改为no_pilot或no_both。

# 竞争：仅成功率排序、去Pilot、去历史对手及其复评。
bash run.sh run --suite pursuit_escape --method QDCoevolve \
  --variant no_history --output outputs/ablations/pursuit_escape/no_history
bash run.sh run --suite mctf --method QDCoevolve \
  --variant no_pilot --output outputs/ablations/mctf/no_pilot
# 竞争域还支持no_mpe；不使用协作的no_both设置。
```

去多指标评价保留行为档案，只用成功数/胜局数排序；去Pilot保留预定义固定行为网格。
竞争的去历史组件同时关闭历史对手课程与相应档案复评。

## 最终竞争评估

搜索/训练和验证选模完成后，再冻结正式评估输入。不会从包内读取任何已选历史策略。

- 追逃：在 `experiments/pursuit_escape` 中运行 `python -m vmas_suite.common_panel
  freeze/run/report`；详见 [追逃说明](docs/pursuit_portability.md)。
- MCTF：每个方法的运行产生验证选定的 `selected.json`。按
  `configs/mctf_panel_entries.example.json` 填入八种方法的选择记录，在
  `experiments/mctf` 中执行：

```bash
python -m suite.panel freeze --entries /path/to/panel_entries.json --output /path/to/panel
python -m suite.panel run --output /path/to/panel --workers 4
python -m suite.panel report --output /path/to/panel
```

主面板固定八方法，排除自战，双方角色均衡，共488场物理对局；每方法40＋42＝82次计分。
Cross-play每场同时为双方计分，闭池总平均必须严格为50%。Pooled按82场等权汇总。
消融通过同一主面板的七个baseline对手评估，不能把四个消融配置另组成主对手池。
MCTF消融使用 `freeze --reference-panel /path/to/main_panel/manifest.json`。

## 源码校验与打包

```bash
python3 scripts/verify_package.py
# 源码有意修改后，先审查，再更新清单：
python3 scripts/verify_package.py --write-manifest
python3 scripts/archive.py --output ../QDEvolvePaperCode.tar.gz
```

打包器只收集源码和明确允许的配置/运行资源，拒绝权重、结果文件、外部符号链接和缓存。
依赖版本、源码来源与第三方许可分别见 `requirements/`、`docs/*sources.json` 和
[THIRD_PARTY.md](THIRD_PARTY.md)。
