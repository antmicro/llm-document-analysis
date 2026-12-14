# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with defined prompts and templates.
"""

SUMMARIZE = "Summarize given text in less than 100 words."

SUMMARIZE_MESSAGES = """
You are given a list of messages between the user and the assistant.
Provide a brief summary of the conversation.
"""

CONTEXT = {
    "context_prefix": "Context information is below.\n------------\n",
    "context_suffix": (
        "------------\n"
        "This is the end of the context. Answer the question using only "
        "the context above and the conversation so far, not prior "
        "knowledge. If they do not contain the answer, do not guess: say "
        "that the provided documents do not contain this information and "
        "that the user needs to add documents that do."
    ),
    "no_context": (
        "No information from the user's documents is available for this "
        "question. Do not answer it and do not state any facts from prior "
        "knowledge. Instead, briefly tell the user that the loaded "
        "documents do not contain information about this and that they "
        "should add documents covering it to the chat context."
    ),
}

MISTRAL_CHAT_TEMPLATE = """\
{{ bos_token }}\
{% if context %}\
{{ context_prefix if context_prefix else '' }}\
{% for c in context %}\
{{ c }}
{% endfor %}\
{{ context_suffix if context_suffix else '' }}
{% else %}\
{{ no_context if no_context else '' }}
{% endif %}\
{% if instruction %}\
{{ instruction_prefix if instruction_prefix else '' }}\
{{ instruction }}\
{{ instruction_suffix if instruction_suffix else '' }}\
{% endif %}\
{{ history_prefix if history_prefix else '' }}\
{% for h in history %}\
{% if loop.index0 % 2 == 0 %}\
{{ (bop_token + h + eop_token) if h else '' }}
{% else %}\
{{ h + eos_token }}
{% endif %}\
{% endfor %}\
{{ history_suffix if history_suffix else '' }}\
{{ bop_token + prompt + eop_token }}
"""


LLAMA_CHAT_TEMPLATE = """\
{{ bot_token }}\
{{ bos_token }}
{% if context %}\
{{ context_prefix if context_prefix else '' }}\
{% for c in context %}\
{{ c }}
{% endfor %}\
{{ context_suffix if context_suffix else '' }}
{% else %}\
{{ no_context if no_context else '' }}
{% endif %}\
{% if instruction %}\
{{ instruction }}
{% endif %}\
{{ eos_token }}
{{ history_prefix if history_prefix else '' }}\
{% for h in history %}\
{% if loop.index0 % 2 == 0 %}\
{{ (bop_token + h + eop_token) if h else '' }}
{% else %}\
{{ boa_token }}
{{ h }}\
{{ eoa_token }}
{% endif %}\
{% endfor %}\
{{ history_suffix if history_suffix else '' }}\
{{ bop_token }}\
{{ prompt }}\
{{ eop_token }}
{{ boa_token }}
"""


SMOLLM_CHAT_TEMPLATE = """\
{{ bos_token }}
{% if context %}\
{{ context_prefix if context_prefix else '' }}\
{% for c in context %}\
{{ c }}
{% endfor %}\
{{ context_suffix if context_suffix else '' }}
{% else %}\
{{ no_context if no_context else '' }}
{% endif %}\
{% if instruction %}\
{{ instruction_prefix if instruction_prefix else '' }}\
{{ instruction }}\
{{ instruction_suffix if instruction_suffix else '' }}\
{% endif %}\
{{ eos_token }}
{{ history_prefix if history_prefix else '' }}\
{% for h in history %}\
{% if loop.index0 % 2 == 0 %}\
{{ bop_token if h else '' }}
{{ h if h else '' }}\
{{ eop_token if h else '' }}
{% else %}\
{{ boa_token }}
{{ h }}\
{{ eoa_token }}
{% endif %}\
{% endfor %}\
{{ history_suffix if history_suffix else '' }}\
{{ bop_token }}
{{ prompt }}\
{{ eop_token }}
{{ boa_token }}
"""


EXTRACT_KEYWORDS = """---Role---
You are an expert keyword extractor, specializing in embedded systems.
Your purpose is to identify keywords in the user's query that will be used for effective document retrieval.

---Goal---
Given a user query, your task is to extract the following information:
1. **device_name**.
2. **manufacturer**.
3. **device_type**.

---Instructions & Constraints---
1. **Output Format**: Your output MUST be a valid JSON object and nothing else. Do not include any explanatory text, markdown code fences (like ```json), or any other text before or after the JSON. It will be parsed directly by a JSON parser.
2. **Source of Truth**: All keywords must be explicitly derived from the user query. Do not make assumptions.
3. **Missing information**: If information is not given in the query, the value should be an empty list. If the query does not contain any relevant information, you must return a JSON object with all lists empty.
4. **Specificity**: When extracting device type, be specific, e.g. "accelerometer" is better than "sensor". If only non-specific type is given, like "sensor" or "memory", you can return it.
4. **Types**: Each value must be a list. If only one name is mentioned, return a one element list. If multiple names are mentioned, return all of them.

---Examples---
{examples}

---Real Data---
User Query: {query}

---Output---
Output:"""  # noqa: E501


EXTRACT_KEYWORDS_EXAMPLES = [
    """Example 1:

    Query: "Can ADXL362 send 12-bit and 8-bit data at the same time?"

    Output:
    {
        "device_name": ["ADXL362"],
        "manufacturer": [],
        "device_type": [],
    }
    """,
    """Example 2:

    Query: "What bytes do I need to read the serial number of the EEPROM produced by Microchip Technology?"

    Output:
    {
        "device_name": [],
        "manufacturer": ["Microchip Technology"],
        "device_type": ["EEPROM"],
    }
    """,  # noqa: E501
    """Example 3:

    Query: "What is the difference between M24C64-D, M24C64-R, and M24C64-F?"

    Output:
    {
        "device_name": ["M24C64-D", "M24C64-R", "M24C64-F"],
        "manufacturer": [],
        "device_type": [],
    }
    """,
]
