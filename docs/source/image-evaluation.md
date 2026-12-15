# Evaluation of image extraction

The image extraction pipeline is evaluated using the LLM-as-a-judge method, where produced answers are graded by an LLM based on a provided ground truth answer.
Each answer is collected under one of four conditions, which differ only in what the model sees.
Besides the system prompt and the test question, the model also gets:

| Condition | Model sees | Measures |
|---|---|---|
| `none` | Nothing | What the model knows without the documents |
| `extraction` | The text extracted from the expected image | Whether the extraction keeps the information |
| `retrieval` | The paragraphs found by the regular search | The system as a whole |
| `image` | The image itself | The best answer the VLM can give |

## Dataset

A dataset is a folder `dataset/<name>/` with a `prompts.yml` file and the images.
Paths of the sources are relative to the dataset folder:

```yaml
prompts:
  - question: "Which bits encode the tens digit of the seconds?"
    answer: "Bits 6 through 4."
    sources:
      - document:
          path: "bit-field/1.png"
```

## Running

To run the pipeline, prepare a `toml` configuration file.
Here is a sample config which uses a local OpenAI-compatible server serving a vision model on port 8000:

```toml
[database]
location = "db-images"

[image.extractor.promptextractor]
model_url = "http://127.0.0.1:8000/v1"
model_name = "meta-models/Muse-Glimmer-30B"
prompt = "Convert the image to text. Extract all readable text accurately, describe all visible components and how they are connected."

[llm.openai]
model = "meta-models/Muse-Glimmer-30B"
server = "127.0.0.1"
port = 8000
```

Fist, scrape the images into a new database:

```bash
llm-analysis scrap 'dataset/images/**/*.png' --config eval.toml
```

The evaluation commands are available as `llm-analysis-evaluate`.
Collect the answers for each condition:

```bash
for c in none extraction retrieval image; do
  llm-analysis-evaluate run_inference --llm-model-name openai --dataset images \
    --context-source $c --config eval.toml --test-file results/$c.json
done
```

With `--context-source image`, the image is sent with the question to the VLM configured for `PromptExtractor`, which answers in place of the answering model.

Grade each file:

```bash
for c in none extraction retrieval image; do
  llm-analysis-evaluate grade --judge-model-name openai --config eval.toml \
    --test-file results/$c.json --result-file results/grades-$c.json
done
```

`grade` prints the score of each file, for example `extraction: score 0.83, {'correct': 12, 'partial': 1, 'incorrect': 2}`.
A correct answer counts as 1, a partial one as 0.5.
`grades-<condition>.json` holds the grade and the judge's reasoning for every question.

## How to read the results

Compare the grades of each question across the `grades-<condition>.json` files (✓ correct, ✗ incorrect, — any):

| none | extraction | retrieval | image | Meaning |
|---|---|---|---|---|
| ✗ | ✓ | ✓ | ✓ | The information came from the image, and the pipeline kept it. |
| ✗ | ✗ | ✗ | ✓ | The extraction lost information contained in the image. |
| ✗ | ✓ | ✗ | ✓ | The extraction is fine, but the search found the wrong paragraphs. |
| ✗ | ✓ | ✓ | ✗ | The VLM misread the image when answering directly, but described it correctly during the extraction. |
| ✓ | — | — | — | The model knew the answer already, so the question tells nothing about the extraction. |
| ✗ | ✗ | ✗ | ✗ | Either the question is too hard, or the reference answer is wrong. |
