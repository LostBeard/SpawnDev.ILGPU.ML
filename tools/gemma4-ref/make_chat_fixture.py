"""Gemma 4 chat prompts as Google's own templates write them, for MLTestBase.Gemma4ChatTemplateTests.

  py -3.13 tools/gemma4-ref/make_chat_fixture.py <12B chat_template.jinja> <E2B chat_template.jinja> <out.json>

The templates: chat_template.jinja of google/gemma-4-12B-it and google/gemma-4-E2B-it (E4B's is E2B's). They differ in one place: with thinking off the 12B's puts an empty thought block behind the
open model turn. Rendered with the settings of transformers' apply_chat_template. The file has, for each conversation: the messages as (role, text) pairs, which is what
ChatTemplates.BuildChatPrompt takes (tool calls and results inside the text, as SpawnDev.AI writes them), the tools, and the text of the prompt. And single turns with pictures and sound."""
import json, re, sys
from jinja2.sandbox import ImmutableSandboxedEnvironment

CONTROL = ['<bos>', '<|turn>', '<turn|>', '<|think|>', '<|channel>', '<channel|>', '<|tool>', '<tool|>', '<|tool_call>', '<tool_call|>', '<|tool_response>', '<tool_response|>', '<|"|>']

def fail(message): raise ValueError(message)
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.globals['raise_exception'] = fail

def call(id, name, **arguments): return {'id': id, 'type': 'function', 'function': {'name': name, 'arguments': arguments}}
def tool(name, description=None, parameters=None, **more):
    f = {'name': name}
    if description is not None: f['description'] = description
    if parameters is not None: f['parameters'] = parameters
    return {'type': 'function', 'function': {**f, **more}}
S = lambda t: {'role': 'system', 'content': t}
U = lambda t: {'role': 'user', 'content': t}
A = lambda t, **more: {'role': 'assistant', 'content': t, **more}
R = lambda id, t: {'role': 'tool', 'tool_call_id': id, 'content': t}

WEATHER = tool('get_weather', 'Weather of a place', {'type': 'object', 'properties': {'place': {'type': 'string', 'description': 'City'}, 'days': {'type': 'integer'}}, 'required': ['place']})
RICH = [
    tool('plan', 'Plans a trip', {'type': 'object', 'required': ['Stops', 'mode'], 'properties': {
        'mode': {'type': 'string', 'enum': ['car', 'train'], 'description': 'How'}, 'tag': {'type': 'string', 'enum': ['x']}, 'note': {'type': 'string', 'nullable': True},
        'Stops': {'type': 'array', 'description': 'Where', 'items': {'type': 'object', 'required': ['name', 'at'], 'properties': {'name': {'type': 'string'}, 'at': {'type': 'number'}}}},
        'ids': {'type': 'array', 'items': {'type': 'integer', 'minimum': 1, 'default': None, 'example': {'b': 1, 'A': 'x'}}}, 'any': {'type': 'array'}, 'many': {'type': 'array', 'items': {'type': ['string', 'null'], 'enum': ['a', 'b']}},
        'who': {'type': 'object', 'description': 'Person', 'required': ['age'], 'properties': {'name': {'type': 'string', 'description': 'Full name'}, 'age': {'type': 'integer'}}},
        'free': {'type': 'object', 'additionalProperties': False, 'limit': {'type': 'integer', 'description': 'Most'}}, 'either': {'type': ['string', 'null']}}}),
    tool('now', 'The time'), tool('ping', None, {'type': 'object', 'properties': {}}), tool('area', 'Size', {'properties': {'r': {'type': 'number'}}, 'type': 'object'}, response={'description': 'Square metres', 'type': 'object'}),
]
TRIP = [call('a', 'get_weather', place='Paris', days=3), call('b', 'get_weather', place='Rome')]
VALUES = call('v', 'set', on=True, off=False, none=None, n=-7, x=2.5, small=0.00001, whole=2.0, big=1e15, bigger=1e16, list=[1, 'two', [3.25]], map={'b': 'x', 'A': {'c': []}}, text='line one\nline "two", {three}: 4')
EDGES = call('n', 'set', a=-1.5e16, b=12345678901234567.0, c=9.999999999999998e16, d=1e17, e=1e100, f=1.5e-7, g=0.0001, h=123456789.125, i=-1e16, j=9999999999999998.0)

CASES = [
    ('one question', [U('Hi')], {}),
    ('spaces around the texts', [S('  Be brief.\n'), U('\n What is 2 + 2? \n')], {}),
    ('an empty system message', [S(''), U('Hi')], {}),
    ('a developer message', [{'role': 'developer', 'content': 'Be brief.'}, U('Hi')], {}),
    ('several turns', [S('Be brief.'), U('Hi'), A('Hello! '), U('And now?')], {}),
    ('earlier thoughts', [U('Hi'), A('Hello!', reasoning='They greet me.\nI greet back.'), U('And now?'), A('Now this.', reasoning='A second one.'), U('Good')], {}),
    ('thoughts of the running turn', [U('Hi'), A('Hello!', reasoning='They greet me.')], {}),
    ('two answers in a row', [U('Hi'), A('Hello!'), A('Are you there?'), U('Yes')], {}),
    ('a system message later on', [U('Hi'), A('Hello!'), S('Now in French.'), U('Again')], {}),
    ('one tool', [U('Weather in Paris?')], {'tools': [WEATHER]}),
    ('one tool and a system message', [S('Be brief. '), U('Weather in Paris?')], {'tools': [WEATHER]}),
    ('all kinds of parameters', [U('Go')], {'tools': RICH}),
    ('a call without its result', [U('Weather in Paris?'), A('', tool_calls=TRIP[:1])], {'tools': [WEATHER]}),
    ('a call and its result', [U('Weather in Paris?'), A('', tool_calls=TRIP[:1]), R('a', 'Sunny, 21 C\n')], {'tools': [WEATHER]}),
    ('words before the call', [U('Weather in Paris?'), A('I look.', tool_calls=TRIP[:1]), R('a', 'Sunny')], {'tools': [WEATHER]}),
    ('thoughts, a call and its result', [U('Weather in Paris?'), A('', tool_calls=TRIP[:1], reasoning='I need the weather.'), R('a', 'Sunny')], {'tools': [WEATHER]}),
    ('two calls and an answer', [U('Paris and Rome?'), A('', tool_calls=TRIP), R('a', 'Sunny'), R('b', 'Rain'), A('Sun in Paris, rain in Rome.'), U('Thanks')], {'tools': [WEATHER]}),
    ('calls of two tools', [U('Paris, and the time?'), A('', tool_calls=[TRIP[1], call('t', 'now')]), R('b', 'Rain'), R('t', '12:30')], {'tools': [WEATHER, RICH[1]]}),
    ('call after call', [U('Paris and Rome?'), A('', tool_calls=TRIP[:1]), R('a', 'Sunny'), A('', tool_calls=TRIP[1:]), R('b', 'Rain')], {'tools': [WEATHER]}),
    ('all kinds of values', [U('Go'), A('', tool_calls=[VALUES]), R('v', '{"ok": true}')], {}),
    ('numbers where the exponent begins', [U('Go'), A('', tool_calls=[EDGES]), R('n', 'ok')], {}),
]

def flat(messages, tool_role):
    out = []
    for m in messages:
        text = m['content']
        if m.get('reasoning'): text = '<|channel>thought\n' + m['reasoning'] + '\n<channel|>' + text
        for c in m.get('tool_calls', []): text += '\n<tool_call>\n' + json.dumps({'name': c['function']['name'], 'arguments': c['function']['arguments']}) + '\n</tool_call>'
        if m['role'] == 'tool': out.append(['tool', text] if tool_role else ['user', '<tool_response>\n' + text + '\n</tool_response>'])
        else: out.append([m['role'], text])
    return out

# single turns, as a conversation whose earlier turns are in the K/V cache reads them (Gemma4MultimodalPipeline): pictures and sound come before the text, and a later turn is what stands behind the answer before it
ANSWER = 'Hello!'
TURNS = [(system, media, text, first) for system in (None, '  Be brief.\n') for media in ('', 'image', 'audio', 'image image audio') for text, first in (('Hi', True), ('\n What is 2 + 2? \n', True), ('And now?', False))]

templates, cases, turns = {}, [], []
for size, path in (('12B', sys.argv[1]), ('E2B', sys.argv[2])):
    source = open(path, encoding='utf-8').read(); template = env.from_string(source)
    templates[size] = source[source.rindex('{%- if add_generation_prompt'):]                 # the part that says how a prompt ends: all the library reads of it
    for name, messages, more in CASES:
        for thinking in (False, True):
            text = template.render(messages=messages, bos_token='<bos>', add_generation_prompt=True, enable_thinking=thinking, **more)
            for tool_role in ((False, True) if any(m['role'] == 'tool' for m in messages) else (False,)):
                cases.append({'name': name + (', results as tool messages' if tool_role else ''), 'template': size, 'thinking': thinking, 'messages': flat(messages, tool_role), 'tools': more.get('tools'), 'text': text})
    for system, media, text, first in TURNS:
        for thinking in (False, True):
            user = {'role': 'user', 'content': [{'type': m} for m in media.split()] + [{'type': 'text', 'text': text}]}
            messages = ([S(system)] if system else []) + ([] if first else [U('Hi'), A(ANSWER)]) + [user]
            whole = template.render(messages=messages, bos_token='<bos>', add_generation_prompt=True, enable_thinking=thinking)
            turns.append({'template': size, 'thinking': thinking, 'system': system, 'first': first, 'user': text, 'media': [f'<|{m}|>' for m in media.split()], 'text': whole if first else whole[whole.index(ANSWER) + len(ANSWER):]})
json.dump({'control': CONTROL, 'templates': templates, 'cases': cases, 'turns': turns}, open(sys.argv[3], 'w', encoding='utf-8', newline='\n'), ensure_ascii=False, indent=1)
print(len(cases), 'prompts,', len(CASES), 'conversations,', len(turns), 'single turns')
