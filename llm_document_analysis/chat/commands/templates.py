# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing templates for interactive command.
"""

LIST_TEMPLATE = """\
{% for label, label_docs in docs.items() %}\
## {{ label }}
{% for doc in label_docs %}\
* {{ doc['path'] }}
{% endfor %}\
{% endfor %}\
"""

HELP_TEMPLATE = """\
# Commands
{% for cmd in commands %}\
* `{{ cmd['name'] }}` - {{ cmd['help'] }}
{% endfor %}
For a specific command help, type: `<command> -h` or `<command> --help`
"""

QUERY_TEMPLATE = """\
{% if entry == None %}\
**Chat history is empty.**\
{% else %}\
\
{% if brief %}\
## Prompt
```{{ entry['prompt'] }}```
{% else %}\
## Full prompt
```{{ entry['full_prompt'] }}```
{% endif %}\

{% if entry['reasoning'] != None %}\
## Reasoning
{{ entry['reasoning'] }}
{% endif %}\
## Response
{{ entry['response'] }}\
\
{% endif %}\
"""

STATS_TEMPLATE = """\
{% if entry == None %}\
**No stats have been collected yet. Please ask a question first.**\
{% else %}\
\
## Stats
{% if entry['retrieval_time'] != None %}\
* Retrieval time: {{ entry['retrieval_time']|round(3) }} s
{% endif %}\
\
{% if entry['llm_processing_time'] != None %}\
* LLM processing time: {{ entry['llm_processing_time']|round(3) }} s
{% endif %}\
\
{% if entry['total_time'] != None %}\
* Overall time: {{ entry['total_time']|round(3) }} s
{% endif %}\
\
{% endif %}\
"""

EXCEPTION_TEMPLATE = """\
{% if session['exception'] and session['trace'] %}\
Exception: {{ session['exception'] }}
Stack trace:
{{ session['trace'] }}\
{% else %}\
**There are no errors to display.**\
{% endif %}
"""
