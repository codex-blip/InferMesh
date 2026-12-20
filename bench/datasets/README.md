# Evaluation dataset

`prompts.jsonl`: 500 questions with known answers, used to train and test the learned router.
Built by `build.py` from public test sets with a fixed seed.

| Source | Items | What | Scored by | Licence |
|---|---|---|---|---|
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | 120 | school maths in words, 1 to 6+ steps | final number | MIT |
| [MMLU](https://huggingface.co/datasets/cais/mmlu) | 100 | exam questions, 56 subjects, 4 options | letter | MIT |
| [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | 100 | harder exam questions, up to 10 options | letter | MIT |
| [PopQA](https://github.com/AlexTMallen/adaptive-retrieval) | 140 | facts about famous and obscure things | any accepted name | MIT |
| [BillSum](https://huggingface.co/datasets/FiscalNote/billsum) | 40 | summarise a US bill | LLM judge, 4 or 5 of 5 passes | CC0 |

| Split | Items | For |
|---|---|---|
| train | 275 | fitting the router |
| val | 100 | choosing its settings and threshold |
| test | 125 | the final numbers; look at it once, at the end |

`items.py` defines how a question is asked and how the reply is scored.

## Known limits

- **No coding questions.** Scoring them means running code written by a model, which needs a sandbox.
- **Public test sets.** Models may have seen them in training, so scores can be better than in real use.
- **Exam questions aren't chat.** A router trained on them may judge everyday prompts less well.
- **English only.**
- **125 test items** give an accuracy to within about 7 points (95% confidence, at 80% accuracy).
- A few source answers are wrong or out of date. That hits all models alike.
