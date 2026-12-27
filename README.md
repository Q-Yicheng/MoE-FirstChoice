<p align="center"><strong>English</strong> &nbsp;·&nbsp; <a href="README.zh-CN.md">简体中文</a></p>

![MoE First Choice. In a real TinyMoE batch, 131 of 210 missed first choices are forced by the loads and 79 can be restored.](assets/cover.svg)

<p align="center">
  <strong><a href="paper/first-choice-moe.pdf">The First-Choice Cost of Shared Biases in MoE Routing</a></strong><br>
  EasonQin &nbsp;·&nbsp; ShanghaiTech University &nbsp;·&nbsp; Research preprint
</p>
<p align="center">
  <a href="paper/short/body_en.pdf">6-page paper</a> &nbsp;·&nbsp;
  <a href="paper/first-choice-moe.pdf">With appendix</a> &nbsp;·&nbsp;
  <a href="paper/first-choice-moe-zh.pdf">中文论文</a> &nbsp;·&nbsp;
  <a href="demo.html">Interactive replay</a> &nbsp;·&nbsp;
  <a href="paper/short/README.md">Reproduce</a>
</p>

## Eight experts. Exactly 720 tokens each. What did the load chart miss?

In a batch of 2,880 tokens, TinyMoE sends each token to two experts. A shared bias balances the load perfectly. Yet **210 tokens lose the expert they ranked first** before the bias was applied.

Expert 6 is the first choice of 851 tokens. It can take only 720, so at least 131 must miss out. Every other expert has room for all its first-choice requests. Can we get the remaining **79** back without changing a single expert's load?

![Token 2714 gets expert 0 from token 2858 and gives up expert 2. Both keep expert 1.](assets/swap.svg)

Token 2858 already missed its first choice, expert 6. Giving up expert 0 costs it no further first choice. Token 2714 gets its favorite expert back. **One swap, one recovery, identical expert counts.**

Repeat this 78 more times and the remaining 131 misses are unavoidable. You can inspect each swap, including the gate score it costs, in the [bilingual replay](demo.html). Save `demo.html` with **Download raw file** and open it locally. The data are embedded and it works offline.

## Try it on a CPU

The command below downloads the main branch only (about 16 MB over the wire). You can also [download the ZIP](https://github.com/Q-Yicheng/MoE-FirstChoice/archive/refs/heads/main.zip). Both include TinyMoE and OLMoE examples. Python 3.11 and NumPy are enough. No model, GPU or optimization solver is needed.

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

Try `python firstchoice.py --example olmoe` to recover all **53** misses at 360 assignments per expert, or `--example toy` for the two-token example on page 1.

<details>
<summary><strong>Audit your own routing decisions with two arrays</strong></summary>

```python
import numpy as np
from firstchoice import audit, example, repair

first, selected, e = example("tiny")  # replace with your own IDs
before = audit(first, selected, experts=e)
print(before.missed, before.forced, before.recoverable)  # 210 131 79

repaired = repair(first, selected, experts=e)
after = audit(first, repaired, experts=e)
assert np.array_equal(after.loads, before.loads)
assert after.missed == before.forced
```

`first[t]` is the expert with the highest **unbiased** score for token `t`. Mark one expert if several tie. `selected[t]` is the actual set of `K` distinct expert IDs after routing. Use zero-based integers. All tokens must have the same `K`, and all experts must be eligible for every token.

The [API](firstchoice.py) returns a new array of unordered IDs. It does not compute mixture weights. The [swap algorithm](paper/short/repair.py) takes $O(TK+E)$ time for $T$ tokens and $E$ experts.

</details>

## What the count tells you

A shared bias adds the same offset to an expert's score for **every** token. We give the router the whole batch and let it choose any real offsets. A missed first choice can persist even with that freedom.

Let $M$ be the number of misses, $c_i$ the number of tokens ranking expert $i$ first, and $n_i$ its actual load. The exact number of first choices recoverable at those loads is

$$
G = M - \sum_i \max(0, c_i - n_i).
$$

The sum counts the misses forced by the loads. A sequence of at most $G$ swaps reaches that floor. **Exactly $G$ swaps are necessary** for a shared-bias dispatch if all tokens use a common tie order or every token has a unique native maximum. For a general assignment one swap can restore two first choices. [Proof and sharp example, pp. 2–3](paper/short/body_en.pdf)

## Which layer would you repair?

![Mean recoverable first choices per batch over all 16 OLMoE layers. Layer 3 has 5.89 and layer 14 has 137.82.](assets/layers.svg)

In [OLMoE-1B-7B-0924](paper/short/data/olmoe.csv), layer 3 misses **1,397.11** first choices per batch on average. Only **5.89** are recoverable. Layer 14 misses **158.41** yet can recover **137.82**. Ranking layers by total misses would put these two in the opposite order.

| Question | Result on frozen PG-19 gates |
| :--- | :--- |
| Could all first choices fit? | **425 of 704** OLMoE layer–batch pairs allow it at exact balance. In **422 of those 425**, every balancing shared bias still loses at least one, even with favorable ties. |
| How often is there room to improve? | **685 of 704** OLMoE pairs have a positive gap. We balance 16 layers separately on the first batch of each of 44 books, with top-8 routing over 64 experts. |
| Does 10% extra capacity fix it? | At TinyMoE layer 4, raising the per-expert cap from 720 to 792 leaves a [provable gap](paper/short/data/brackets.csv) in **at least 613 of 704** batches. The other 91 are unresolved. Here the 704 batches come from 16 batches per book. |

### Does recovering first choices improve language modeling?

A separate [offline comparison](paper/short/data/quality_summary.csv) held every expert's load fixed and prioritized first choices before maximizing the original gate score. Against maximizing that score alone, this reduced mean negative log-likelihood by **0.000326 nats/token** on the 44-book panel. The paired 95% book-bootstrap interval was [0.000184, 0.000467]. The interval on the initial 32 books included zero.

Both interventions performed worse than native routing. They can use future positions within a batch. We did not measure language loss for the greedy swap demo or establish an online latency improvement.

## Verify the results

```bash
python -m unittest discover -s tests -v
python scripts/replay.py --check
python scripts/summary.py
python paper/short/audit.py quick
```

[The summary script](scripts/summary.py) recomputes the headline counts from the tables using only the Python standard library. The quick audit checks two recorded matrices, 15,282 small marked assignments, 552 fixed-load groups, the paired bootstrap summaries and the consistency of 2,112 reported bound pairs.

<details>
<summary><strong>Check the results against all recorded scores and losses (737 MB)</strong></summary>

```bash
python scripts/fetch_inputs.py
python paper/short/audit.py all
```

This downloads the frozen records from three pinned data branches and checks all 1,588 file hashes. The optional inputs contain scores, expert IDs, measured losses and verification metadata. They exclude weights, book text and vocabulary token IDs. The checks replay the routing analysis without rerunning a language model.

For the 206 MB TinyMoE-only check, see the [reproduction guide](paper/short/README.md). It also maps each figure to its evidence and covers the LaTeX build.

</details>

[Reproduction guide](paper/short/README.md) · [Paper source](paper/short/main.tex) · [Numerical tables](paper/short/data) · [Certificates](results/short) · [Figure generator](scripts/figures.py) · [Checksums](SHA256SUMS)

## Citation and attribution

If you cite, reproduce, adapt or build on this work, **credit EasonQin (ShanghaiTech University)** and include a link to the paper or this repository. [Citation metadata](CITATION.cff) · [Usage notice](NOTICE.md)

```bibtex
@misc{easonqin2026firstchoice,
  author       = {{EasonQin}},
  title        = {The First-Choice Cost of Shared Biases in {MoE} Routing},
  year         = {2026},
  howpublished = {Research preprint, ShanghaiTech University},
  url          = {https://github.com/Q-Yicheng/MoE-FirstChoice}
}
```

For plagiarism, omitted attribution or unauthorized reuse, the author reserves the right to request correction or removal and pursue remedies under applicable law.
