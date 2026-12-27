<p align="center"><a href="README.md">English</a> &nbsp;·&nbsp; <strong>简体中文</strong></p>

![MoE First Choice。TinyMoE 真实批次丢失的 210 个首选中，131 个不可避免，79 个可以挽回。](assets/cover-zh.svg)

<p align="center">
  <strong><a href="paper/first-choice-moe-zh.pdf">MoE 路由均衡时，共享偏置会多牺牲多少首选？</a></strong><br>
  EasonQin &nbsp;·&nbsp; 上海科技大学 &nbsp;·&nbsp; 研究预印本
</p>
<p align="center">
  <a href="paper/short/body_zh.pdf">6 页正文</a> &nbsp;·&nbsp;
  <a href="paper/first-choice-moe-zh.pdf">15 页含附录</a> &nbsp;·&nbsp;
  <a href="paper/first-choice-moe.pdf">English paper</a> &nbsp;·&nbsp;
  <a href="demo.html">逐步演示</a> &nbsp;·&nbsp;
  <a href="paper/short/README.md">复核指南</a>
</p>

## 8 位专家，每位恰好接收 720 个词元。负载图漏掉了什么？

TinyMoE 的这一批有 2,880 个词元，每个词元选两位专家。给每位专家统一加一个偏置后，负载完全均衡了。可总共还有 **210 个词元，连自己原来排第一的专家都没选上**。

其中，851 个词元把 6 号专家排在第一位。它只能接收 720 个，至少有 131 个词元要让位。其他专家都有足够的名额接下所有把自己排第一的词元。多丢掉的 **79 个首选**，能不能在每位专家的负载都不变的前提下拿回来？

![编号 2714 的词元用专家 2 换回自己的首选专家 0，编号 2858 的词元也保留了专家 1。](assets/swap-zh.svg)

看图里的第一步。编号 2858 的词元本来就没拿到首选专家 6，让出专家 0 不会让它再损失一个首选。编号 2714 的词元却正好需要专家 0。**交换一次，多保住一个首选，每位专家接收的词元数都没变。**

再交换 78 次，就只剩下无论如何都无法满足的 131 个首选。想看看每一步换了谁、门控总分付出了多少代价，可以打开[双语交互演示](demo.html)，点击 **Download raw file** 保存 `demo.html`，再用浏览器打开。数据都在文件里，离线也能用。

## 用 CPU 跑一遍

下方命令只下载主分支，传输量约 16 MB。也可以直接[下载 ZIP](https://github.com/Q-Yicheng/MoE-FirstChoice/archive/refs/heads/main.zip)。两种方式都包含 TinyMoE 和 OLMoE 的真实路由样例。只需 Python 3.11 和 NumPy，无需下载模型，也无需显卡或优化求解器。

```bash
git clone --depth 1 https://github.com/Q-Yicheng/MoE-FirstChoice.git
cd MoE-FirstChoice
python -m pip install -r requirements.txt
python firstchoice.py --by-expert
```

```text
TinyMoE L4 | 2,880 tokens | top-2 of 8 experts
First choices missed   210 -> 131
First choices restored 79 in 79 swaps
Expert loads unchanged 8/8
```

再试试 `python firstchoice.py --example olmoe`。这次每位专家始终接收 360 个词元，丢失的 **53 个首选可以全部挽回**。换成 `--example toy` 可以重现论文第 1 页的双词元例子。

<details>
<summary><strong>只用两个数组，检查自己的 MoE 路由结果</strong></summary>

```python
import numpy as np
from firstchoice import audit, example, repair

first, selected, e = example("tiny")  # 换成你自己的专家编号和专家总数
before = audit(first, selected, experts=e)
print(before.missed, before.forced, before.recoverable)  # 210 131 79

repaired = repair(first, selected, experts=e)
after = audit(first, repaired, experts=e)
assert np.array_equal(after.loads, before.loads)
assert after.missed == before.forced
```

`first[t]` 是词元 `t` 在**加偏置前**排名第一的专家编号，最高分并列时指定其中一位。`selected[t]` 是路由后实际选中的 `K` 位不同专家，编号从 0 开始。所有词元选择的专家数必须相同，且每个词元都可以分派给任意专家。

[接口](firstchoice.py)返回一份新的专家编号数组。每行视为无序集合，混合权重需要另行计算。对 $T$ 个词元、$E$ 位专家，[交换算法](paper/short/repair.py)的时间复杂度为 $O(TK+E)$。

</details>

## 为什么正好能挽回 79 个？

共享偏置给同一位专家在**所有词元**上的分数加上相同的值。有些冲突即使允许路由器看完整批数据、任意调节实数偏置，也无法化解。

记 $M$ 为当前未满足的首选数，$c_i$ 为把专家 $i$ 排第一的词元数，$n_i$ 为它实际接收的词元数。保持各专家负载不变，能挽回的首选数恰好是

$$
G = M - \sum_i \max(0, c_i - n_i).
$$

求和项是负载本身迫使我们放弃的首选数。至多交换 $G$ 次就能达到这个下限。若初始分派由共享偏置产生，且所有词元共用同一套同分优先序，或每个词元的原生最高分都唯一，那么**最少也得交换 $G$ 次**。对一般分派，一次交换有可能同时恢复两个首选。[正文第 2–3 页的证明与极端例子](paper/short/body_zh.pdf)

## 如果只能改一层，你会选哪层？

![OLMoE 的 16 层中，第 3 层每批平均可挽回 5.89 个首选，第 14 层可挽回 137.82 个。](assets/layers-zh.svg)

在 [OLMoE-1B-7B-0924](paper/short/data/olmoe.csv) 上，第 3 层每批平均丢掉 **1,397.11** 个首选，却只能挽回 **5.89** 个。第 14 层平均丢掉 **158.41** 个，却能挽回 **137.82** 个。如果仅按丢掉的首选总数选层，优先顺序恰好会反过来。

| 问题 | 用 PG-19 上记录的门控分数得到的答案 |
| :--- | :--- |
| 名额够用，就能保住全部首选吗？ | OLMoE 有 **425 / 704** 个层与批次组合能在完全均衡下保住所有首选。其中 **422 / 425** 个组合无论怎样调共享偏置都做不到，即使允许最有利的同分处理。 |
| 还有改善空间的情况多吗？ | OLMoE 有 **685 / 704** 个组合可以多保住首选。对 44 本书各取首批，在 16 层上分别计算，每个词元从 64 位专家中选 8 位。 |
| 多给 10% 容量够不够？ | TinyMoE 第 4 层的单专家上限从 720 放宽到 792 后，仍可证明[至少 613 / 704 批](paper/short/data/brackets.csv)存在差距。其余 91 批尚无定论。这里的 704 批来自 44 本书，每本 16 批。 |

### 保住首选，能让语言模型预测得更好吗？

在[另一组离线对照](paper/short/data/quality_summary.csv)里，我们固定每位专家的负载，比较“先尽量保住首选，再最大化门控总分”和“直接最大化门控总分”。在追加的 44 本书上，前者平均每词元的负对数似然降低了 **0.000326 纳特**，按书配对重采样的 95% 区间为 [0.000184, 0.000467]。最初 32 本书上的区间包含零。

两种干预的损失都高于原生路由，而且整批求解时能看到后续位置。这组实验没有评测演示中贪心交换的语言损失，也没有证明在线推理能提速。

## 复核论文结果

```bash
python -m unittest discover -s tests -v
python scripts/replay.py --check
python scripts/summary.py
python paper/short/audit.py quick
```

[汇总脚本](scripts/summary.py)只用 Python 标准库就能从表格重算首页的关键数字。快速核验覆盖两张实际分数矩阵、15,282 个小规模带首选标记的分派、552 组固定负载、按书配对重采样的汇总结果，以及 2,112 对上下界的表间一致性。

<details>
<summary><strong>从完整门控分数和损失记录复核结果（737 MB）</strong></summary>

```bash
python scripts/fetch_inputs.py
python paper/short/audit.py all
```

脚本从三个数据分支的指定版本下载冻结记录，逐一核对 1,588 个文件的校验值。附加数据包括门控分数、专家编号、实测损失和核验信息，不含权重、书籍原文或词表编号。此处重放的是路由分析，无需重新运行语言模型。

如需只下载 206 MB 的 TinyMoE 记录来核验容量上下界，可查阅[复核指南](paper/short/README.md)，其中也列出了各图表的数据来源和 LaTeX 编译方法。

</details>

[复核指南](paper/short/README.md) · [论文源码](paper/short/main.tex) · [数值表格](paper/short/data) · [验证材料](results/short) · [首页绘图脚本](scripts/figures.py) · [文件校验值](SHA256SUMS)

## 引用与署名

引用、复现、改编或基于本项目开展研究时，**请明确注明 EasonQin（上海科技大学）**，并附论文或仓库链接。[引用信息](CITATION.cff) · [使用声明](NOTICE.md)

```bibtex
@misc{easonqin2026firstchoice,
  author       = {{EasonQin}},
  title        = {The First-Choice Cost of Shared Biases in {MoE} Routing},
  year         = {2026},
  howpublished = {Research preprint, ShanghaiTech University},
  url          = {https://github.com/Q-Yicheng/MoE-FirstChoice}
}
```

对抄袭、隐去署名或未经授权的使用，作者保留要求更正、下架及依法追究相关责任的权利。
