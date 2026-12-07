# Evaluation of LLM responses

The performance of different models and retrieval methods within {{ project }} can be assessed using the `llm_document_analysis.evaluation` module.

## End-to-end evaluation

### Dataset

The first step in the evaluation process is providing a dataset of questions and reference answers.

The dataset is stored in a YAML file, as a list of test cases in the following format:

```yaml
prompts:
  - question: "Which types of memory in the SweRV EH2 core are not cacheable and have no side effects?"
    answer: >
      The memory types which are not cacheable and have no side effects are:
      * ICCM (Instruction Closely Coupled Memory)
      * DCCM (Data Closely Coupled Memory)
    sources:
      - document:
        path: "RISC-V_VeeR_EH2_PRM.pdf"
```

The questions should be prepared based on a number of sample documents.
Before proceeding with the evaluation, construct a database containing these documents with each variant of {{ project }} that you want to test, e.g., [vector RAG](vector-db) and [LightRAG](https://github.com/hkuds/lightrag) with different parameters.

### Evaluation flow

Collect responses to each question in the dataset:

```bash
for c in config1 config2; do
  llm-analysis-evaluate run_inference \
  --llm-model-name $MODEL \
  --dataset $DATASET \
  --test-file $RESPONSES_DIR/$c.json \
  --config $c
done
```

Then, run the following command to score the responses:

```bash
llm-analysis-evaluate compare_all $RESPONSES_DIR \
--result-dir $RESULT_DIR \
--config $EVAL_CONFIG \
```

The `compare_all` command employs the LLM-as-a-judge approach to compare responses between all provided configurations across all questions in the dataset.

The responses are submitted to the judge in pairs with the prompt:

```{literalinclude} ../../llm_document_analysis/evaluation/metrics.py
:start-at: comparison_prompt
:end-before: GRADES
```

Each pair is submitted twice (in different order) to mitigate the potential bias the judge might have towards the first or second answer.

### Metrics

The LLM judge scores the responses on the following metrics used in [GraphRAG](https://arxiv.org/pdf/2404.16130#page=7) and [LightRAG](https://arxiv.org/pdf/2410.05779#page=6).
The metrics are simply prompts provided to the judge model along with the question, reference answer, and a pair of LLM responses.

* **comprehensiveness**: `How much detail does the answer provide to cover all the aspects and details of the question?`
* **diversity**: `How varied and rich is the answer in providing different perspectives and insights on the question?`
* **directness**: `How specifically and clearly does the answer address the question?`
* **empowerment**: `How well does the answer help the reader understand and make informed judgements about the topic without being misled or making fallacious assumptions?`

Additionally, we use a custom **correctness** metric prompting the judge model to check how well the response matches the expected answer.
The metric is defined for the judge as:

```
How well does this answer match the expected response?
The answer can be more verbose and provide additional details not included in expected response.
Your job is to check if verifiable facts and figures stated in the answer are correct.
```

## Retrieval

Evaluating response quality provides limited insight into the performance of individual components.
A low score could mean that the information necessary to generate a correct answer was not included in the model's context at all, which would indicate a failure of the retrieval component.
Conversely, the information could have been included, but the model might not have been able to combine the facts properly.
This could be a result of poor context formatting or a weakness of the LLM itself.

The `run_inference` command, aside from LLM responses, also stores the context provided to the LLM with each prompt.
Use the `retrieval` command to check how well the retrieved context captures the facts included in the gold-standard response.

```bash
llm-analysis-evaluate retrieval $RESPONSES_DIR \
--plot-file retrieval.png
```

### Metrics

To evaluate retrieval quality, we use the **context precision** and **context recall** metrics.
They are defined as:

```{math}
\text{Context Precision} = \frac{|\text{Claims in the retrieved context} \cap \text{Claims in the reference}|}{|\text{Claims in the retrieved context}|}
```

```{math}
\text{Context Recall} = \frac{|\text{Claims in the retrieved context} \cap \text{Claims in the reference}|}{|\text{Claims in the reference}|}
```

Precision checks what percentage of the facts included in the retrieved context are actually relevant, i.e., are also included in the reference answer.
Similarly, recall checks what percentage of the facts in the reference answer are also included in the retrieved context, which makes it possible to assess how well the retrieval method can extract facts necessary to answer the question.
Precision and recall can also be combined to calculate the F1 score.

```{math}
\text{F1} = 2 \times \frac{\text{precision} \times \text{recall}}{\text{precision} + \text{recall}}
```

By default, the `retrieval` command treats documents as claims, which means that we check whether the correct documents were listed as the source for the retrieved context.
Provide the `--tokenize` flag to treat individual tokens as claims instead and calculate the token overlap between the context and the reference.
