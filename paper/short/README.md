# Reproduce MoE First Choice · 复核指南

[Project](../../README.md) · [中文首页](../../README.zh-CN.md) · [English PDF](../first-choice-moe.pdf) · [中文 PDF](../first-choice-moe-zh.pdf) · [Shared source](main.tex) · [Study design](PLAN.md)

**EasonQin · ShanghaiTech University / 上海科技大学**

*The First-Choice Cost of Shared Biases in MoE Routing*

Both preprints are 15 pages. The separate [English](body_en.pdf) and [Chinese](body_zh.pdf) short versions contain the six pages of main text and references. The work uses the [ICML preprint style](../venue/README.md). It has not been accepted or peer reviewed.

中英文各 15 页。建议先看第 1、4、5 页，依次了解两行交换、跨模型计数与语言损失对照。两个版本共用公式、证据与图表脚本。

| Pages | Where to look | 对应内容 |
| :--- | :--- | :--- |
| 1–3 | [Fixed loads](allocation.tex) and [spare capacity](capacity.tex) | 固定负载的交换距离、容量放宽后的下界 |
| 4–6 | [Evidence](evidence.tex), [language loss](quality.tex) and [references](sources.bib) | 计数、配对损失、相关工作与边界 |
| 7–8 | [A](supp/a.tex) works through 79 swaps. [B](supp/b.tex) tests ties. | 实例、同分与非唯一解 |
| 9–10 | [C](supp/c.tex) brackets the optimum. [D](supp/d.tex) tests one request. | 上下界与第 1405 行的排除过程 |
| 11–12 | [E](supp/e.tex) reports all layers. [F](supp/f.tex) separates books and positions. | 分层、逐书与分位置对照 |
| 13–14 | [G](supp/g.tex) fixes edited rows. [H](supp/h.tex) checks a separate timing study. | 改派对照和另一项双卡计时实验 |
| 15 | [I](supp/i.tex) identifies models and books. | 书号、模型版本和核验范围 |

## 1 · Portable checks / 快速核验

Run all commands from the repository root. These checks use only Python 3.11 and NumPy 2.2.6. Once installed they run offline. The checksum command uses GNU Coreutils and should run **before** regenerating files.

```bash
python -m pip install -r requirements.txt
sha256sum --check --quiet SHA256SUMS
python -m unittest discover -s tests -v
python scripts/replay.py --check
python paper/short/audit.py quick
```

- [Two real examples](data/example.npz) use PG-19 book 40700. TinyMoE layer 4 goes from 210 misses to 131 with all 79 swaps verified. At cap 792 the best shared bias has between 5 and 81 extra misses over the cap floor of 59. In OLMoE layer 1, all first choices fit but the balancing bias misses 53.
- [Small cases](small.py) compare the swap distance with breadth-first search over 15,282 marked assignments, including 12,042 with the required order. A second enumeration covers 552 fixed-load groups, including 265 with multiple score optima.
- [Table checks](audit.py) recompute the 52 paired bootstrap summaries from 1,216 batch records and compare all 2,112 pairs of bounds across the released tables. Rechecking every certificate against its input matrix requires the full records described below.

请在仓库根目录运行。安装依赖后，以上步骤不需要网络、GPU、模型或求解器。建议在重新生成文件前核验校验值。快速版从两张实际矩阵重放样例，并检查小规模穷举、逐书重采样及表间一致性。

## 2 · Evidence / 证据与数据

| Record | Meaning / 说明 |
| :--- | :--- |
| [tiny.csv](data/tiny.csv) | 1,728 TinyMoE matrices. `books` is the initial 32-book panel and `match` the additional 44. 书与批次从 0 编号，层从 1 编号。 |
| [olmoe.csv](data/olmoe.csv) | 704 GPU matrices from 16 layers plus 88 first-layer CPU checks. 对同一批书重复测量，各层分别求解。 |
| [grid.csv](data/grid.csv) | 24-bit, cap-400 offsets from [an earlier record](../../tables/past_depth.csv). 固定每次重放实际产生的负载向量。 |
| [728](data/trials_8.csv) · [756](data/trials_36.csv) · [792](data/trials_72.csv) | `floor` counts forced misses. `bound` uses bias differences and `tightened` adds individual exclusions. 下界为零时不能断言没有差距。 |
| [brackets.csv](data/brackets.csv) | A cap-feasible score maximizer supplies an upper bound. 上下界来自同一批次，均已扣除容量强制丢失数。 |
| [quality.csv](data/quality.csv) · [summary](data/quality_summary.csv) | S maximizes score. R prioritizes retention, then score. 报告差值 S 减 R，按书配对重采样。 |
| [Prediction](../../docs/PAST_ANCHOR_QUALITY.md) · [slot controls](../../tables/past_slot_books.csv) · [timings](../../tables/past_ep_full_batches.csv) | The original 44-book prediction and the records for Appendices G–H. 计时实验使用另一种基于历史批次的控制器。 |

In the exact-balance tables, `unique` tests uniqueness of the score optimum. `mask_fixed` tests whether the same tokens retain their first choice across all optima. `fixed` asks if their per-expert counts agree. These counts agree on every matrix reported at exact balance. `gap` is the number of recoverable first choices. The optional `d1` through `d16` columns are earlier sorted-count bounds and do not enter the slack results.

The recorded language losses compare two offline objectives. The batch can include future positions. Neither the greedy swap demo nor the exact objectives were timed in the separate two-GPU experiment. The 44 books were previously used for other questions. See the [scope note](PLAN.md) for the distinction between the original prediction and exploratory comparisons.

## 3 · Full verification / 全量复核

The repository contains the [stored solutions and certificates](../../results/short), tables, plots and two example matrices. The full commands additionally read frozen numeric records from `results/past/`. They never download weights, call a model or change saved solutions.

| Command after adding records | Checks |
| :--- | :--- |
| `python paper/short/audit.py counts` | Fixed-load assignments, OLMoE grid replays and paired language losses |
| `python paper/short/audit.py bounds` | Bias extrema, 25,201 individual exclusions and 2,112 upper bounds with dual objectives |
| `python paper/short/audit.py all` | All of the above and the portable checks |

完整复核需要额外的数值记录。`counts` 核对分派和语言损失，`bounds` 使用独立阈值计算核对逐词元排除与三档容量的上下界。`all` 包含上述两项和快速核验。重算表格无法复现原硬件的计时，重新跑模型还需要相应的权重和文本。

## 4 · Rebuild the PDFs / 重编译论文

The checked-in vector figures and numerical tables are sufficient for both builds. Install pdfLaTeX, XeLaTeX, BibTeX, TeX Gyre Termes, Noto Serif CJK SC or Fandol, and the Poppler tools `pdfinfo`, `pdftotext` and `pdffonts`.

```bash
bash paper/short/build.sh --body
bash paper/short/build.sh
```

To regenerate the plots and typeset numbers first, install the optional dependencies and suitable fonts. The README figures use Lato, DejaVu Sans Mono and a CJK font. See [the figure script](../../scripts/figures.py) for fallbacks.

```bash
python -m pip install -r requirements-figures.txt
python scripts/figures.py
python paper/short/present.py
python paper/short/supplement.py
```

重新排版可直接使用仓库中的矢量图。`--body` 更新两个六页版，默认命令更新两个含附录版本。编译脚本检查页数、字体、引用、链接与关键数值。生成图表需另装 Matplotlib 和中文字体，换字体后文件校验值可能改变。

<details>
<summary><strong>Optional solver runs / 可选的候选解重算</strong></summary>

With all frozen inputs present, OR-Tools 9.14.6206 and a C++17 compiler can regenerate candidate solutions. They are not required to check the stored certificates. Use a fresh output directory.

```bash
out=$(mktemp -d)
python paper/short/olmoe.py --solve --folder "$out"
python paper/short/envelope.py --solve --folder "$out"
python paper/short/bracket.py --solve --folder "$out"
g++ -std=c++17 -O3 -shared -fPIC paper/short/pressure.cc -o "$out/kernel.so"
python paper/short/pressure.py --lib "$out/kernel.so" --folder "$out" --extra
```

Tied cap-constrained maximizers may give different valid upper bounds. Exact-balance first-choice counts are invariant across the recorded optima. 容量放宽后，若多个解门控总分相同，不同候选解可能给出不同的有效上界。

</details>
