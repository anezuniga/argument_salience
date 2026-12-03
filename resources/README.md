# Committed resources

These files are small and are needed by the notebooks together with the dataset on Hugging Face.

| File | Contents | Source |
|---|---|---|
| `argkp_keypoints.csv` | The 243 key points of the 28 topics, with id and stance (1 = supports the topic statement, -1 = opposes it) | ArgKP (Bar-Haim et al., 2020). Rebuilt by `argsal rerun-pipeline --stage taxonomy` |
| `argkp_questions.csv` | The neutral question and the two stance statements for each topic | Derived from the ArgKP topic statements |
| `political_axis.csv` | The adjudicated political-axis label of each topic (Table 21) | Two annotator models, labels kept where both agree, reviewed by hand (Appendix I) |
| `political_axis_annotator_labels.csv` | The label each annotator model gave each topic, with its reasoning | Raw output of Claude Sonnet 4.5 and GPT-4o |
| `refusals_removed.csv` | The 75 responses removed as refusals | Compared the full design with the released responses |
| `human_annotation/` | Items and labels of the judge validation (Tables 15 to 17) | Two human annotators (A1, A2) |

## Human annotation

Each pass has an items file and a labels file, joined on `id`. The passes are `inclusion`, `segmentation`, and `word_roles`.

- An items file holds what the annotators saw: the response, the key point or target sentence, and the stratum used for sampling.
- A labels file holds the judge's output (`judge`) and the two annotators' labels (`a1`, `a2`).
- For word roles, `a1` and `a2` are `yes` or `no`, marking whether the judge's full tagging of the sentence is correct.
- Both annotators labelled all 200 items of each pass. The `a2_assigned` field marks the 100 items first assigned to A2.

## Licenses

ArgKP is released under the MIT license, and `argkp_keypoints.csv` and `argkp_questions.csv` are derived from it. The other files in this folder are released under CC BY 4.0, like the dataset.
