"""Templates with what Python's Jinja makes of them, in the environment Hugging Face's transformers runs chat templates in: the reference values of the tests Jinja_* (MLTestBase.JinjaTests.cs).

    py -3.13 tools/chat-templates/make_jinja_cases.py SpawnDev.ILGPU.ML.Demo/wwwroot/test-models/jinja-cases.json

All templates here are written for the tests. Needs jinja2.
"""
import json
import sys
from datetime import datetime

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

NOW = datetime(2026, 3, 7, 9, 5, 2)


def environment():
    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters['tojson'] = tojson
    env.globals['raise_exception'] = raise_exception
    env.globals['strftime_now'] = lambda form: NOW.strftime(form)
    return env


TALK = [{'role': 'system', 'content': 'Be brief.'}, {'role': 'user', 'content': '  Hi there!\n'}, {'role': 'assistant', 'content': '<think>\nhm\n</think>\n\nHello.'}, {'role': 'user', 'content': 'How are "you"? \u00e4\U0001F600'}]
TOOLS = [{'type': 'function', 'function': {'name': 'weather', 'description': "The weather of a <place> & it's sky", 'parameters': {'type': 'object', 'properties': {'place': {'type': 'string'}, 'days': {'type': 'integer', 'enum': [1, 2, 7]}}, 'required': ['place']}, 'strict': False, 'more': None, 'weight': 1.5}}]
DATA = {'s': 'Hello World', 'e': '', 'l': [3, 1, 2], 'w': ['b', 'A', 'c', 'a'], 'd': {'b': 2, 'a': 1, 'C': 0}, 'n': None, 't': True, 'i': 7, 'f': 2.5, 'p': [{'k': 'x', 'v': 2}, {'k': 'Y', 'v': 1}, {'k': 'x', 'v': 5}], 'u': '\u00e4\U0001F600z', 'messages': TALK, 'tools': TOOLS, 'bos_token': '<s>', 'eos_token': '</s>', 'add_generation_prompt': True}

# one expression each
EXPRESSIONS = r'''
1 + 2 * 3
(1 + 2) * 3
2 ** 3
-2 ** 2
2 ** -1
7 // 2
-7 // 2
7 % 3
-7 % 3
7 / 2
6 / 2
7.5 // 2
1e3
1.0
0.1 + 0.2
1 / 3
1e16
123456789.125
1e-5
f * 2
i - f
"a" "b"
'it''s'
"a\nb\t\\ \' \" \x41 \u00e4"
'a' ~ 1 ~ none ~ true ~ 1.5
s ~ s
"ab" * 3
[1, 2] + [3]
[1, [2, 'x'], none, true, 1.0]
(1, 2)
(1,)
()
{'a': 1, 'b': [1, 2]}
{1: 2}
l[0]
l[-1]
l[1:]
l[:-1]
l[::-1]
l[::2]
s[1:4]
s[::-1]
s[-3:]
u[1]
u | length
u[::-1]
d.a
d['b']
d.get('zz')
d.get('zz', 5)
d.zz is defined
d.zz is undefined
nothing is defined
nothing
nothing | default('x')
e | default('x')
e | default('x', true)
n | default('x')
n | default('x', true)
n
t
not t
t and i
e or 'x'
n or e or 0
i and s
1 < 2 < 3
1 < 2 > 1 == 1
1 == 1.0
'a' < 'b'
'1' == 1
[1, 2] == [1, 2]
[1] < [1, 2]
true == 1
'x' in 'xyz'
'q' not in 'xyz'
3 in l
'a' in d
'k' in p[0]
i if t else 0
i if e
'a' if e else 'b' if n else 'c'
s | upper
s | lower
s | title
"it's a-b c" | title
"it's a-b c".title()
s | capitalize
s | length
s | replace('l', 'L')
s | replace('l', 'L', 1)
"  x y ".strip()
"  x y ".lstrip() + "|"
"  x y ".rstrip() + "|"
"xxaxx".strip('x')
"\n x \n" | trim
"a,b,,c".split(',')
"a b  c ".split()
"a b c".split(' ', 1)
"a b c".rsplit(' ', 1)
" a  b ".split(None, 1)
" a  b  c ".rsplit(None, 1)
" a  b ".split(None, 0)
" a  b ".rsplit(None, 0)
"a\nb\r\nc\n".splitlines()
"a-b-c".partition('-')
"a-b-c".rpartition('-')
s.startswith('He')
s.startswith(('x', 'He'))
s.endswith('ld')
s.find('o')
s.rfind('o')
s.find('zz')
s.index('W')
s.count('l')
u.find('z')
s.upper().lower()
", ".join(['a', 'b'])
s.replace('l', '')
s.removeprefix('He')
s.removesuffix('ld')
"12".isdigit()
"a1".isalnum()
"ab".isalpha()
" ".isspace()
"AB".isupper()
"7".zfill(3)
"-7".zfill(4)
"x".ljust(3) + "|"
"x".rjust(3) + "|"
"{} and {}".format(1, 'x')
"{1}{0}".format('a', 'b')
"{a:02d}|{b:.2f}|{{}}".format(a=5, b=2.345)
"%s is %d, %.2f %5s|%-5s| %05d %x %%" % ('a', 3, 2.345, 'b', 'c', 42, 255)
"%s" % 'x'
"%(a)s" % {'a': 1}
l | join
l | join(', ')
p | join(',', attribute='k')
l | sort
l | sort(reverse=true)
w | sort
w | sort(case_sensitive=true)
p | sort(attribute='v') | map(attribute='k') | list
p | map(attribute='v') | sum
p | sum(attribute='v')
p | sum(attribute='v', start=10)
w | map('upper') | list
w | map('replace', 'a', 'z') | list
p | map(attribute='q', default='-') | list
l | select('odd') | list
l | reject('odd') | list
l | select('gt', 1) | list
[0, 1, '', 'a', none] | select | list
p | selectattr('k', 'equalto', 'x') | list | length
p | selectattr('v', '>', 1) | map(attribute='v') | list
p | rejectattr('k', 'eq', 'x') | map(attribute='v') | list
p | selectattr('q', 'defined') | list
p | selectattr('k', 'in', ['Y']) | list
l | first
l | last
[] | first
[] | first is defined
l | max
l | min
p | max(attribute='v')
w | min
w | unique | list
[1, 1, 2] | unique | list
l | reverse | list
s | reverse
l | list
s[:3] | list
d | list
d | length
d | dictsort
d | dictsort(by='value')
d | dictsort(case_sensitive=true)
d | dictsort(reverse=true)
d | items | list
d.items() | list
d.keys() | list
d.values() | list
p | groupby('k')
p | groupby('k', case_sensitive=true)
l | batch(2) | list
l | batch(2, 'x') | list
-3 | abs
2.5 | round
3.5 | round
2.45 | round(1)
2.41 | round(1, 'ceil')
2.49 | round(1, 'floor')
7 | round
'42' | int
'42.7' | int
'x' | int
'x' | int(5)
3.9 | int
'1.5' | float
'x' | float
3 | float
3 | string
[1, 'a'] | string
'<a href="x">\'&' | escape
'a b  c' | wordcount
'%s-%s' | format('a', 'b')
"a\nb\n\nc" | indent
"a\nb\n\nc" | indent(2, true)
"a\nb\n\nc" | indent(2, blank=true)
"a\n" | indent
{'b': [1, 2.0, none, true, 'x"\\\n\u00e4/<']} | tojson
{'b': [1, 2], 'a': {}} | tojson(indent=2)
{'b': [], 'a': {'c': 1}} | tojson(indent=4)
{'b': 1, 'a': 2} | tojson(sort_keys=true)
[1, 2] | tojson(separators=(',', ':'))
{'a': [1]} | tojson(separators=(',', ':'), indent=1)
"\u00e4\ud83d\ude00" | tojson
"\u00e4" | tojson(ensure_ascii=true)
"a\u0001\u007f" | tojson
tools | tojson
tools[0].function.parameters | tojson(indent=2)
1.0 | tojson
none | tojson
1 is number
1.0 is number
'1' is number
1 is integer
1.0 is integer
1.0 is float
'a' is string
[1] is iterable
[1] is sequence
'a' is iterable
d is mapping
[1] is mapping
none is none
n is none
n is not none
t is boolean
t is true
t is false
1 is true
3 is odd
4 is even
9 is divisibleby 3
9 is divisibleby(4)
1 is sameas 1
'a' is in ['a']
'AB' is upper
'ab' is lower
3 is ge 3
3 is ne 3
3 is lt(4)
range(3) | list
range(1, 7, 2) | list
range(3, 0, -1) | list
dict(a=1, b=2)
namespace(a=1).a
strftime_now('%d %b %Y')
strftime_now('%Y-%m-%d %H:%M:%S %A %B %j %I %p %y %%')
messages[-1].role
messages[-1]['content']
messages[1:] | length
messages | map(attribute='role') | join(' ')
(messages | first).content
messages[0].content.split('b')[0]
messages[2].content.split('</think>')[-1].lstrip('\n')
true
True
None
'%.1f' % 2
i | string + 'x'
-i | abs
- 3 + 5
not e and t
not (e or t)
1 if true else 2 + 3
[1, 2, 3][1]
{'a': {'b': [1, 2]}}.a.b[1]
"a" in ["a"] and "b" not in ["a"]
(l | length) > 2
l | length > 2
s.split(' ')[1] | lower
'a' ~ 'b' * 2
'a' + 'b' * 2
[l, w] | map('length') | list
[[1, 'x'], [2, 'y']] | map(attribute='1') | list
[[1, 'x'], [2, 'y']] | map('last') | list
'x' | center(5)
s | truncate(5)
'a' is startswith('a')
1 + 'a'
'a' + 1
nothing.a
nothing + 1
none.a is defined
none.a.b
l.append(4)
d.update({'a': 3})
d.pop('a')
s.foo
s.foo()
s.foo is defined
raise_exception('no ' ~ 'way')
1 / 0
l[7]
l[7] is defined
"a".__class__
'''.strip('\n').split('\n')

STATEMENTS = {
    'for': "{% for x in l %}{{ loop.index }}/{{ loop.length }}:{{ x }}{% if not loop.last %}, {% endif %}{% endfor %}",
    'for with all of loop': "{% for x in l %}{{ [loop.index0, loop.revindex, loop.revindex0, loop.first, loop.last, loop.previtem, loop.nextitem, loop.depth, loop.depth0] }}{% endfor %}",
    'for else': "{% for x in [] %}a{% else %}none{% endfor %}{% for x in [1] %}a{% else %}b{% endfor %}",
    'for if': "{% for x in l if x > 1 %}{{ loop.index }}{{ x }}{{ loop.last }} {% endfor %}",
    'for pairs': "{% for k, v in d.items() %}{{ k }}={{ v }};{% endfor %}{% for k in d %}{{ k }}{% endfor %}",
    'for over text': "{% for c in u %}[{{ c }}]{% endfor %}",
    'for over nothing': "{% for x in nothing %}a{% else %}b{% endfor %}",
    'for cycle': "{% for x in range(5) %}{{ loop.cycle('a', 'b') }}{% endfor %}",
    'for changed': "{% for x in [1, 1, 2, 2, 1] %}{% if loop.changed(x) %}{{ x }}{% endif %}{% endfor %}",
    'for recursive': "{% for x in [[1, [2, 3]], [4]] recursive %}{% if x is iterable %}({{ loop(x) }}){% else %}{{ x }}{% endif %}{% endfor %}",
    'nested loops': "{% for a in [1, 2] %}{% for b in [3, 4] %}{{ a }}{{ b }}{{ loop.depth }} {% endfor %}{{ loop.index }}{% endfor %}",
    'break and continue': "{% for x in range(9) %}{% if x == 2 %}{% continue %}{% endif %}{% if x == 5 %}{% break %}{% endif %}{{ x }}{% endfor %}",
    'if elif else': "{% for x in l %}{% if x == 1 %}one{% elif x == 2 %}two{% else %}many{% endif %} {% endfor %}",
    'set': "{% set a = 1 %}{% set b, c = 2, 3 %}{{ a + b + c }}",
    'set block': "{% set a %}x{{ i }}y{% endset %}[{{ a }}]{{ a | length }}",
    'set block with a filter': "{% set a | upper | trim %} x{{ i }}y {% endset %}[{{ a }}]",
    'set inside a loop stays inside': "{% set a = 1 %}{% for x in l %}{% set a = a + x %}{{ a }} {% endfor %}{{ a }}",
    'set inside an if goes out': "{% if true %}{% set a = 5 %}{% endif %}{{ a }}",
    'namespace': "{% set ns = namespace(a=0, b='') %}{% for x in l %}{% set ns.a = ns.a + x %}{% set ns.b = ns.b ~ x %}{% endfor %}{{ ns.a }} {{ ns.b }}",
    'macro': "{% macro m(a, b='B', c=none) %}<{{ a }}{{ b }}{{ c }}>{% endmacro %}{{ m(1) }}{{ m(1, 2) }}{{ m(1, c=3) }}{{ m(b=1, a=2) }}{{ m() }}",
    'macro with varargs': "{% macro m(a) %}{{ a }}{{ varargs }}{{ kwargs }}{% endmacro %}{{ m(1, 2, 3, z=4) }}",
    'macro calls itself': "{% macro m(n) %}{{ n }}{% if n > 0 %}{{ m(n - 1) }}{% endif %}{% endmacro %}{{ m(4) }}",
    'macro sees names from outside': "{% set q = 'Q' %}{% macro m() %}{{ q }}{{ s }}{% endmacro %}{{ m() }}{{ m() | length }}",
    'filter block': "{% filter upper %}a{{ s }}b{% endfilter %}",
    'filter block with arguments': "{% filter replace('a', 'b') | upper %}abc{% endfilter %}",
    'with': "{% with a = 1, b = 2 %}{{ a + b }}{% endwith %}{{ a is defined }}",
    'generation': "{% for m in messages %}{{ m.role[0] }}{% endfor %}",
    'raw': "{% raw %}{{ a }}{% b %}{% endraw %}|",
    'comment': "a{# {{ x }} {% y %} #}b\n{# line #}\nc",
    'dashes': "a \n {%- if true -%} \n b \n {%- endif -%} \n c {{- 'd' -}} \n e",
    'dash in a comment': "a \n {#- x -#} \n b",
    'plus': "a\n  {%+ if true %}b{% endif +%}\nc",
    'trim_blocks and lstrip_blocks': "a\n  {% if true %}\n  b\n  {% endif %}\nc\n  {{ i }}\n  d {% if true %}\n x{% endif %}\n\ny",
    'the last line end goes': "a\n{{ i }}\n",
    'only one of the last line ends': "a\n\n",
    'line ends of windows': "a\r\n{% if true %}\r\nb\r\n{% endif %}\r\nc",
    'braces in text': "{ a } {x{ } }} %} #} {",
    'text inside a tag': "{{ '{{ a }}' }}{{ '%}' }}{{ \"}}\" }}",
    'a tag over lines': "{% set a = [\n 1,\n 2,\n] %}{{ a }}{{ {\n 'a': 1,\n} }}",
    'joiner': "{% set j = joiner(', ') %}{% for x in l %}{{ j() }}{{ x }}{% endfor %}",
    'cycler': "{% set c = cycler('a', 'b') %}{{ c.next() }}{{ c.next() }}{{ c.next() }}{{ c.current }}",
    'refused': "a{{ raise_exception('Only user and assistant roles are supported!') }}",
    'without an end': "{% if true %}a",
    'an unknown tag': "{% frobnicate %}",
    'an unknown filter': "{{ 1 | frobnicate }}",
    'an unknown test': "{{ 1 is frobnicate }}",
    'a wrong expression': "{{ 1 + }}",
    'an open tag': "a {{ 1",
}

CHATS = {
    'turns with markers': "{{ bos_token }}{% for message in messages %}{{ '<|' + message['role'] + '|>\n' + message['content'] | trim + eos_token + '\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}",
    'instructions in brackets': """{%- if messages[0]['role'] == 'system' %}
    {%- set system_message = messages[0]['content'] %}
    {%- set loop_messages = messages[1:] %}
{%- else %}
    {%- set loop_messages = messages %}
{%- endif %}
{{- bos_token }}
{%- for message in loop_messages %}
    {%- if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}
        {{- raise_exception('After the optional system message, conversation roles must alternate user/assistant/user/assistant/...') }}
    {%- endif %}
    {%- if message['role'] == 'user' %}
        {%- if loop.first and system_message is defined %}
            {{- ' [INST] ' + system_message + '\\n\\n' + message['content'] + ' [/INST]' }}
        {%- else %}
            {{- ' [INST] ' + message['content'] + ' [/INST]' }}
        {%- endif %}
    {%- elif message['role'] == 'assistant' %}
        {{- ' ' + message['content'] + eos_token }}
    {%- else %}
        {{- raise_exception('Only user and assistant roles are supported, with the exception of an initial optional system message!') }}
    {%- endif %}
{%- endfor %}
""",
    'tools, dates and reasoning': """{%- set ns = namespace(system='', last=-1) %}
{%- for m in messages %}{% if m.role == 'user' %}{% set ns.last = loop.index0 %}{% endif %}{% endfor %}
{%- if messages[0].role == 'system' %}{% set ns.system = messages[0].content %}{% endif %}
{{- '<|start|>system\\nToday: ' ~ strftime_now('%d %B %Y') ~ '\\n' ~ ns.system }}
{%- if tools %}
{{- '\\n# Tools\\n' }}
{%- for tool in tools %}
{{- tool | tojson(indent=2) ~ '\\n' }}
{%- set f = tool.function %}
{{- 'type ' ~ f.name ~ ' = (_: {\\n' }}
{%- for name, p in f.parameters.properties.items() %}
{{- '  ' ~ name ~ ('' if name in f.parameters.required else '?') ~ ': ' ~ ('number' if p.type in ['integer', 'number'] else p.type) ~ (' // ' ~ p.enum | join(' | ') if p.enum) ~ '\\n' }}
{%- endfor %}
{{- '}) => any;\\n' }}
{%- endfor %}
{%- endif %}
{{- '<|end|>' }}
{%- for m in messages if m.role != 'system' %}
{%- set content = m.content %}
{%- if m.role == 'assistant' and '</think>' in content and loop.index0 < ns.last %}{% set content = content.split('</think>')[-1].lstrip('\\n') %}{% endif %}
{{- '<|start|>' ~ m.role ~ '\\n' ~ content ~ '<|end|>' }}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|start|>assistant\\n' }}{% if enable_thinking is defined and not enable_thinking %}{{- '<think>\\n\\n</think>\\n\\n' }}{% endif %}{% endif %}
""",
    'texts as parts': "{% for m in messages %}[{{ m.role }}]{% if m.content is string %}{{ m.content }}{% else %}{% for c in m.content %}{% if c.type == 'text' %}{{ c.text }}{% endif %}{% endfor %}{% endif %}{% endfor %}",
    'macros write the messages': """{%- macro turn(role, content, end=eos_token) -%}
<|{{ role }}|>{{ content.strip() }}{{ end }}
{%- endmacro -%}
{%- for m in messages -%}
{{ turn(m.role, m.content) }}
{% endfor -%}
{{ turn('assistant', '', end='') if add_generation_prompt }}""",
}


def main():
    env = environment()
    cases = []

    def case(name, source, names):
        try:
            made = {'text': env.from_string(source).render(**names)}
        except Exception as e:  # noqa: BLE001 (every fault of a template is one here)
            made = {'fault': type(e).__name__}
            if type(e) is jinja2.exceptions.TemplateError:
                made['raised'] = str(e)
        cases.append({'name': name, 'template': source, **made})

    for x in EXPRESSIONS:
        case(x, '{{ ' + x + ' }}', DATA)
    for name, source in {**STATEMENTS, **CHATS}.items():
        case(name, source, DATA)
    with open(sys.argv[1], 'w', encoding='utf-8', newline='\n') as f:
        f.write('{"jinja2": ' + json.dumps(jinja2.__version__) + ', "now": ' + json.dumps(NOW.isoformat()) + ',\n"names": ' + json.dumps(DATA, ensure_ascii=True) + ',\n"cases": [\n' + ',\n'.join(json.dumps(c, ensure_ascii=True) for c in cases) + '\n]}\n')
    print(len(cases), 'cases,', sum('fault' in c for c in cases), 'of them faults')
    for c in cases:
        if 'fault' in c:
            print('  ', c['name'][:60], '->', c['fault'])


main()
