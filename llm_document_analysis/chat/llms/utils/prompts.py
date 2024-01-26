# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with defined prompts and templates.
"""

SUMMARIZE = "Summarize given text in less than 100 words."

CONTEXT = (
    "Context information is below.\n------------\n",
    "------------\nThis is end of context. Using given context and not prior knowledge answer the question.",  # noqa: E501
)

MISTRAL_CHAT_TEMPLATE = """\
{{ bos_token }}\
{{ context_prefix if context_prefix else '' }}\
{% for c in context %}\
{{ c }}
{% endfor %}\
{{ context_suffix if context_suffix else '' }}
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
{{ context_prefix if context_prefix else '' }}\
{% for c in context %}\
{{ c }}
{% endfor %}\
{{ context_suffix if context_suffix else '' }}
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
{{ context_prefix if context_prefix else '' }}\
{% for c in context %}\
{{ c }}
{% endfor %}\
{{ context_suffix if context_suffix else '' }}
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
