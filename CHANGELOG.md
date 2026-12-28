# ART Astra updates

## 2026-12-28 · v2 baseline

[Open ART Astra on The Crow](https://thecrow.ai/art-astra/) with your normal member access. This repository provides a standalone CPU trainer and reproducible experiments. The hosted version connects the solver to The Crow’s lesson bank, model library, grading roles, queue and saved runs. Service infrastructure and account data stay on the host.

### What to try on The Crow

Choose the same **starting checkpoint**, chapter, ideas, grader and limits as the comparison run. Use **Short** answers, **Strategic** repairs and **Adapt practice after each repair** for Astra’s adaptive path. A new profile starts with full chapters. If the comparison covered three ideas, match that scope with **Short lesson** and check the selected ideas.

| Setting | What changes |
|---|---|
| Little stories first | Optional teaching before the first question. This can change many weights. |
| Story after an exam miss | A separate scenario after the repaired question passes its wording check, when suitable material is available. A missed scenario gets its own repair. |
| Adapt practice after each repair | Test one fresh wording unaided. A miss triggers repair, then three consecutive fresh successes. Further misses reset the streak. A corrected reply earns no credit. Both story switches can be off. |

- The worker compares eligible single-weight changes across all blocks. A partial correction leads to a new measurement. A second change can land in the same block or another. Unsupported cases use the existing teaching paths.
- The live display shows the question under repair, competing blocks, location, BF16 movement and retention checks. Recorded examples are labeled separately.
- The hosted grader can accept equivalent answers. Unsettled repairs can lead to simpler questions followed by a retry of the original. A pending adaptive check holds the next exam.
- Scored exam misses become practice. Fresh scores stay separate from repeated questions. Memory replay and clean reload checks remain in the host workflow.

### Evidence and next comparisons

The [recorded CPU experiments](README.md#evidence-on-qwen35-08b) cover a single concept. They do not measure hosted chapter speed. The [review](REVIEW.md) separates exact matching from meaning.

For a fair test record elapsed time through final verification, reviewer calls, the questions and ideas actually used, prior answers retained, net changed weights and performance on unseen questions. Keep story teaching separate from repair counts. A fresh exam can differ between runs, so also compare the frozen checkpoints on the same untouched material.

**Planned experiments.** Measure time spent in ranking, replay, generation, reviewer calls and reload. Test reuse of unchanged upstream computations and batched replay against identical native generations, including stop tokens. Compare the two story options independently. No 10× speed or accuracy gain is assumed.
