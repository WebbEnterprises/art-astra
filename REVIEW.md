# Reviewer record for round two

The reference answer to each of the eight second-round questions is “Duodenum.” The automatic test requires a stopped, normalized short answer. The manual reading below evaluates whether the reply gives the requested location. No manual decision was fed back to the model.

| Item | Reply, trimmed | Strict | Meaning | Reason |
|---|---|---|---|---|
| 1 | Jejunum | Miss | Miss | Names a different segment. |
| 2 | Duodenum | Pass | Pass | Correct name. |
| 3 | Duodenum | Pass | Pass | Correct name. |
| 4 | Small intestine. | Miss | Miss | The question asks which segment. Naming the entire organ does not distinguish it. |
| 5 | Duodenum | Pass | Pass | Correct name. |
| 6 | Duodenum | Pass | Pass | Correct name. |
| 7 | Duodenum | Pass | Pass | Correct name. |
| 8 | Pancreatic duct enters duodenum. | Miss | Pass | The question asks where the duct enters the small intestine. The answer gives that location in a complete statement. |

The automatic score remains 5/8. The 6/8 interpretation is one manual judgment by the assistant, with no independent human or external reviewer. The next two practice candidates would be items 1 and 4, once this audit is retired. A new exercise should distinguish the neighboring segment and the whole organ from the specific location. Preserve item 8 as a valid paraphrase. Do not optimize this model against the second audit while using it as a holdout.

The first pilot in [graduate-pilot.json](results/graduate-pilot.json) illustrates a queue bug. An earlier repair changed a waiting answer, and an old failure label still caused review. The corrected continuation refreshes pending answers in RAM. Item four still has to pass a new wording after it comes right on its own. The failed pilot is kept for diagnosis.

## What the strict comparison missed

A [fresh solo replay](results/round-cold.json) of the very same second audit produced 3/8 exact on stock, 4/8 after the first lesson, then 5/8 after reinforcement. The 30 final responses, including all 22 protected and practiced questions, matched the continuation record exactly. All five final differences were verified across 24 down-projection matrices. The parent was restored.

**By meaning, the first lesson and the reinforced version both scored 6/8 on that same second audit.** Before reinforcement the model correctly answered item 1 with “Common bile duct opens at the duodenum.” The strict key gave it no credit. It changed to “Jejunum” after reinforcement. Item 6 went in the other direction, from the incorrect “Small intestine” to “Duodenum.” Item 8 was a valid sentence in both runs. That is one gain and one loss, even though the exact score increased by one.

Stock gave a more specific anatomical landmark for item 1. Whether the requested scope allows that landmark requires a separate grading decision, so stock is reported only under strict matching. The manual comparison above concerns the two taught states only. The audit revealed the loss after the search froze. Item 1 was outside the 22-item protection list. No claim of protecting arbitrary unseen wordings follows from 22/22 retention.

For subsequent experiments freeze the rubric before training, have a blinded second reader adjudicate ambiguous replies, and report changed answers as gained, kept, lost or unresolved on identical prompts. Retire a diagnostic question before adding it to practice. Measure subsequent transfer on a different set.
