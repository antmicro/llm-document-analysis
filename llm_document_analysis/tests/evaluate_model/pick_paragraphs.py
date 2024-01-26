# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Script for testing whether relevant paragraphs are picked by RAG.
"""


import yaml
from rich.console import Console

from llm_document_analysis.cli import LOCAL_ID
from llm_document_analysis.tests.evaluate_model.run_evaluation import (
    scrap_test_docs,
)

# Add sample documents to context
db = scrap_test_docs(":memory:")

# Read the dataset
with open(
    "./llm_document_analysis/tests/evaluate_model/data/prompts.yml", "r"
) as file:
    content = yaml.safe_load(file)

questions = [item["question"] for item in content["prompts"]]
files = [item["sources"][0]["document"]["path"] for item in content["prompts"]]
paragraphs = [
    item["sources"][0]["document"]["paragraphs"][0]
    for item in content["prompts"]
]

# Test whether the relevant paragraph was picked
console = Console()
passed = 0
failed = 0
failed_prompts = []

for question, file, paragraph in zip(questions, files, paragraphs):
    print(f"Prompt: {question}")
    print(f"Expected: {file} > {paragraph}")

    retrieved, _, _ = db.query(question, chat_id=LOCAL_ID, limit=5)
    found = False

    for retrieved_paragraph in retrieved:
        for headings in retrieved_paragraph.headings:
            if paragraph in headings:
                found = True
                break
        else:
            continue
        break

    if found:
        passed += 1
        console.print("PASSED\n", style="green")
    else:
        failed += 1
        failed_prompts.append(
            [question, [file, paragraph], [p.headings for p in retrieved]]
        )
        console.print("FAILED\n", style="red")

# Print summary
print(f"Passed: {passed}")
print(f"Failed: {failed}")

if failed_prompts:
    print("Could not find relevant paragraphs for:")
    for prompt in failed_prompts:
        print(f"- {prompt[0]}")
        print(f"Expected: {prompt[1][0]} > {prompt[1][1]}")
        print(f"Got: {prompt[2]}")
