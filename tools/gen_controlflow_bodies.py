"""Small models of what the bodies of If, Loop and Scan have to get right, with ONNX Runtime's outputs -> references/controlflow/bodies.json
(MLTestBase.ControlFlowBodyTests). Several runs a model: same shapes, other values. Needs onnx and onnxruntime.
    py -3.13 tools/gen_controlflow_bodies.py SpawnDev.ILGPU.ML.Demo/wwwroot/references/controlflow/bodies.json"""
import base64, json, sys
import numpy as np, onnx, onnxruntime as ort
from onnx import helper as h, TensorProto as T, numpy_helper as nh

F, I, B = T.FLOAT, T.INT64, T.BOOL
def v(name, t=F, shape=None): return h.make_tensor_value_info(name, t, shape)
def n(op, i, o, **a): return h.make_node(op, i.split(), o.split(), **a)
def c(name, value, dtype=np.int64): return h.make_node('Constant', [], [name], value=nh.from_array(np.array(value, dtype)))
def opt(op, i, o, **a): return h.make_node(op, i, o.split(), **a)          # inputs may be ''
def body(nodes, i, o, name='body'): return h.make_graph(nodes, name, i, o)
rng = np.random.default_rng(7)
def f(*shape): return rng.normal(size=shape).astype(np.float32)
def i64(x): return np.array(x, np.int64)
cases = {}
def case(name, nodes, i, o, runs, init=()):
    m = h.make_model(h.make_graph(nodes, name, i, o, [nh.from_array(np.asarray(x), k) for k, x in init]), opset_imports=[h.make_opsetid('', 17)], ir_version=8)
    onnx.checker.check_model(m); s = ort.InferenceSession(m.SerializeToString(), providers=['CPUExecutionProvider'])
    def t(x): x = np.asarray(x); return dict(shape=list(x.shape), data=[float(y) for y in x.reshape(-1)])
    cases[name] = dict(model=base64.b64encode(m.SerializeToString()).decode(), runs=[dict(inputs={k: t(x) for k, x in r.items()}, outputs={k.name: t(y) for k, y in zip(o, s.run(None, {k: np.asarray(x) for k, x in r.items()}))}) for r in runs])
    print(name, len(m.SerializeToString()), [[y['shape'] for y in r['outputs'].values()] for r in cases[name]['runs']])

# a number the graph computes and only the branch reads, on the host: it decides the shape there. Every run has another one, of the same shape.
cut = lambda name, extra: body([c('zero', [0]), c('one', [1]), n('Unsqueeze', 'k zero', 'end'), n('Slice', 'x zero end zero one', 'part')] + extra, [], [v(name, F, [None, 3])], name + '_branch')
case('value_changes', [c('two', 2), n('Add', 'i two', 'k'), n('If', 'flag', 'y', then_branch=cut('a', [n('Relu', 'part', 'a')]), else_branch=cut('b', [n('Neg', 'part', 'b')]))],
     [v('x', F, [8, 3]), v('i', I, []), v('flag', B, [])], [v('y', F, [None, 3])],
     [dict(x=f(8, 3), i=i64(k), flag=np.array(b)) for k, b in ((1, True), (5, True), (3, True), (2, False), (6, False), (0, True))])

# the result of a product that a fusion would swallow (product, bias, Relu) is read by a branch; in the second model it is an output of the graph
keep = lambda op: body([n(op, 'p', 'r')], [], [v('r', F, [4, 5])], op)
linear = [n('MatMul', 'x w', 'p'), n('Add', 'p bias', 'q'), n('Relu', 'q', 'y')]; init = [('w', f(6, 5)), ('bias', f(5))]
case('read_by_a_branch', linear + [n('If', 'flag', 'z', then_branch=keep('Neg'), else_branch=keep('Abs'))], [v('x', F, [4, 6]), v('flag', B, [])], [v('y', F, [4, 5]), v('z', F, [4, 5])],
     [dict(x=f(4, 6), flag=np.array(b)) for b in (True, False)], init)
case('inner_values_are_outputs', linear + [n('ReduceMean', 'x', 'mean', axes=[-1]), n('Sub', 'x mean', 'd'), c('exp', 2, np.float32), n('Pow', 'd exp', 'd2'), n('ReduceMean', 'd2', 'var', axes=[-1]),
     c('eps', 1e-5, np.float32), n('Add', 'var eps', 've'), n('Sqrt', 've', 'sd'), n('Div', 'd sd', 'norm'), n('Mul', 'norm scale', 'ns'), n('Add', 'ns shift', 'ln')],
     [v('x', F, [4, 6])], [v('y', F, [4, 5]), v('p', F, [4, 5]), v('ln', F, [4, 6]), v('sd', F, [4, 1])], [dict(x=f(4, 6))], init + [('scale', f(6)), ('shift', f(6))])

# no step at all, some steps, a condition that ends it early; rows of an unknown number
steps = body([n('Mul', 's half', 's_out'), n('ReduceSum', 's_out', 'sum', keepdims=0), n('Greater', 'sum limit', 'go'), n('Add', 's_out s', 'row')],
     [v('i', I, []), v('go_in', B, []), v('s', F, [2, 3])], [v('go', B, []), v('s_out', F, [2, 3]), v('row', F, [2, 3])])
case('loop_steps', [n('Loop', 'm start x', 'last rows', body=steps)], [v('m', I, []), v('start', B, []), v('x', F, [2, 3]), v('limit', F, [])], [v('last', F, [2, 3]), v('rows', F, [None, 2, 3])],
     [dict(m=i64(m), start=np.array(s), x=np.abs(f(2, 3)) + 1, limit=np.float32(l)) for m, s, l in ((3, True, -1), (0, True, -1), (5, False, -1), (9, True, .5), (5, True, -1))], [('half', np.float32(.5))])

# without a trip count only the condition ends it: 130 steps
case('loop_without_a_count', [opt('Loop', ['', 'yes', 'zero'], 'last rows', body=body([n('Add', 's one', 's_out'), n('Less', 's_out limit', 'go'), n('Mul', 's_out s_out', 'row')],
     [v('i', I, []), v('go_in', B, []), v('s', F, [1])], [v('go', B, [1]), v('s_out', F, [1]), v('row', F, [1])]))], [v('limit', F, [])], [v('last', F, [1]), v('rows', F, [None, 1])],
     [dict(limit=np.float32(130)), dict(limit=np.float32(3))], [('yes', np.array(True)), ('zero', np.zeros(1, np.float32)), ('one', np.float32(1))])

# states change places, one is handed on from another, one is the step number itself, one never changes
case('loop_states_change_places', [n('Loop', 'm yes a b number same', 'a1 b1 number1 same1 numbers', body=body([n('Identity', 'b', 'a_out'), n('Add', 'a b', 'b_out'), n('Identity', 'i', 'number_out'),
     n('Identity', 'same', 'same_out'), n('Identity', 'go_in', 'go'), n('Add', 'number i', 'both')], [v('i', I, []), v('go_in', B, []), v('a', F, [2]), v('b', F, [2]), v('number', I, []), v('same', F, [2])],
     [v('go', B, []), v('a_out', F, [2]), v('b_out', F, [2]), v('number_out', I, []), v('same_out', F, [2]), v('both', I, [])]))],
     [v('m', I, []), v('a', F, [2]), v('b', F, [2]), v('number', I, []), v('same', F, [2])], [v('a1', F, [2]), v('b1', F, [2]), v('number1', I, []), v('same1', F, [2]), v('numbers', I, [None])],
     [dict(m=i64(m), a=f(2), b=f(2), number=i64(77), same=f(2)) for m in (7, 1, 12)], [('yes', np.array(True))])

# a state grows at every step
case('loop_state_grows', [n('Loop', 'm yes x', 'y', body=body([n('Mul', 's two', 'd'), n('Concat', 's d', 's_out', axis=0), n('Identity', 'go_in', 'go')], [v('i', I, []), v('go_in', B, []), v('s', F, [None, 2])],
     [v('go', B, []), v('s_out', F, [None, 2])]))], [v('m', I, []), v('x', F, [1, 2])], [v('y', F, [None, 2])], [dict(m=i64(m), x=f(1, 2)) for m in (3, 2)], [('yes', np.array(True)), ('two', np.float32(2))])

# an If in the body of a Loop reads the graph around both; the quotient of two integers is an integer there too
inner = lambda op, o: body([n('Div', 'i three', 'q'), n('Cast', 'q', 'qf', to=F), n(op, 'x2 qf', o)], [], [v(o, F, [3])], o + '_branch')
case('if_in_a_loop', [n('Mul', 'x x', 'x2'), n('Loop', 'm yes x', 'last rows', body=body([n('Mod', 'i two', 'odd'), n('Cast', 'odd', 'is_odd', to=B), n('If', 'is_odd', 'r', then_branch=inner('Add', 'r1'), else_branch=inner('Mul', 'r2')),
     n('Add', 's r', 's_out'), n('Identity', 'go_in', 'go'), n('Identity', 'r', 'row')], [v('i', I, []), v('go_in', B, []), v('s', F, [3])], [v('go', B, []), v('s_out', F, [3]), v('row', F, [3])]))],
     [v('m', I, []), v('x', F, [3])], [v('last', F, [3]), v('rows', F, [None, 3])], [dict(m=i64(8), x=f(3)), dict(m=i64(8), x=f(3)), dict(m=i64(5), x=f(3))], [('yes', np.array(True)), ('two', i64(2)), ('three', i64(3))])

# integers from outside in a body: a quotient of two of them, both of the graph's inputs
case('integers_in_a_branch', [n('If', 'flag', 'q', then_branch=body([n('Div', 'a b', 'q1')], [], [v('q1', I, [4])]), else_branch=body([n('Mod', 'a b', 'q2')], [], [v('q2', I, [4])], 'other'))],
     [v('a', I, [4]), v('b', I, [4]), v('flag', B, [])], [v('q', I, [4])], [dict(a=i64([7, 9, 20, 5]), b=i64([2, 4, 3, 6]), flag=np.array(b)) for b in (True, False)])

# every combination of axes and directions; the second scan output lies along the last axis; an element handed on as a state
for k, (ax, back, oax, oback) in enumerate([((1, 0), (0, 0), (0, -1), (0, 0)), ((1, 0), (1, 0), (1, 1), (1, 0)), ((-1, 0), (1, 1), (0, 2), (1, 1))]):
    scan = body([n('Mul', 'e w', 'ew'), n('Add', 's ew', 's_out'), n('Identity', 'e', 'before_out'), n('Sub', 'e before', 'step'), n('Unsqueeze', 's_out axis', 'wide')], [v('s', F, [3]), v('before', F, [3]), v('e', F, [3]), v('w', F, [])],
         [v('s_out', F, [3]), v('before_out', F, [3]), v('step', F, [3]), v('wide', F, [1, 3])])
    a, b = 5, 3; o2 = [None] * 3
    case(f'scan_axes_{k}', [n('Scan', 's0 s1 x w', 's before steps wide', body=scan, num_scan_inputs=2, scan_input_axes=ax, scan_input_directions=back, scan_output_axes=oax, scan_output_directions=oback)],
         [v('s0', F, [3]), v('s1', F, [3]), v('x', F, [3, 5]), v('w', F, [5])], [v('s', F, [3]), v('before', F, [3]), v('steps', F, [None, None]), v('wide', F, o2)], [dict(s0=f(3), s1=f(3), x=f(3, 5), w=f(5)) for _ in range(2)], [('axis', i64([0]))])
# an If on an input of the graph is taken apart when the model is loaded: with a computed condition its branches stay bodies
case('read_by_a_computed_branch', linear + [n('Not', 'flag', 'other'), n('If', 'other', 'z', then_branch=keep('Neg'), else_branch=keep('Abs'))], [v('x', F, [4, 6]), v('flag', B, [])], [v('y', F, [4, 5]), v('z', F, [4, 5])],
     [dict(x=f(4, 6), flag=np.array(b)) for b in (False, True)], init)
case('integers_in_a_computed_branch', [n('Not', 'flag', 'other'), n('If', 'other', 'q', then_branch=body([n('Div', 'a b', 'q1')], [], [v('q1', I, [4])]), else_branch=body([n('Mod', 'a b', 'q2')], [], [v('q2', I, [4])], 'other_one'))],
     [v('a', I, [4]), v('b', I, [4]), v('flag', B, [])], [v('q', I, [4])], [dict(a=i64([7, 9, 20, 5]), b=i64([2, 4, 3, 6]), flag=np.array(b)) for b in (True, False)])
# the place in a list is a number the run computes on the device
case('places_in_a_list', [n('ReduceMax', 'picks', 'most', keepdims=0), n('Cast', 'most', 'k', to=I), n('Neg', 'x', 'nx'), n('Mul', 'x x', 'xx'), n('SequenceConstruct', 'x nx xx', 'list'), n('SequenceAt', 'list k', 'at'),
     n('SequenceErase', 'list k', 'fewer'), n('SequenceInsert', 'fewer picks k', 'other'), n('ConcatFromSequence', 'other', 'all', axis=0)], [v('x', F, [2, 3]), v('picks', F, [2, 3])], [v('at', F, [2, 3]), v('all', F, [6, 3])],
     [dict(x=f(2, 3), picks=np.float32([[-1, k, 0], [0, -3, k - 1]])) for k in (1, 0, 2)])
# what an optional holds comes out of either branch, and only one of them has the shape the compiler sees first
kept = lambda name, node: body([node, n('Optional', 'v', name)], [], [h.make_value_info(name, h.make_optional_type_proto(h.make_tensor_type_proto(F, [None, 3])))], name + '_branch')
case('an_optional_from_a_branch', [n('Not', 'flag', 'other'), n('If', 'other', 'maybe', then_branch=kept('some', n('Gather', 'x two', 'v', axis=0)), else_branch=kept('all', n('Neg', 'x', 'v'))),
     n('OptionalHasElement', 'maybe', 'has'), n('OptionalGetElement', 'maybe', 'held'), n('Abs', 'held', 'y')], [v('x', F, [4, 3]), v('flag', B, [])], [v('held', F, [None, 3]), v('y', F, [None, 3])],
     [dict(x=f(4, 3), flag=np.array(b)) for b in (False, True, False)], [('two', i64([2, 0]))])
# lists: a value put into one stays what it was, whatever becomes of the tensor it came from; lists go into bodies, out of them and from step to step
seq = lambda name, t=F, shape=None: h.make_tensor_sequence_value_info(name, t, shape)
grow = body([n('Add', 'i one', 'end1'), n('Unsqueeze', 'end1 first', 'end'), n('Slice', 'x first end second', 'part'), n('Mul', 'part two', 'piece'), n('SequenceInsert', 's piece', 's_out'), n('Identity', 'go_in', 'go')],
     [v('i', I, []), v('go_in', B, []), seq('s')], [v('go', B, []), seq('s_out')])
case('a_loop_makes_a_list', [n('SequenceEmpty', '', 'none'), n('Loop', 'm yes none', 'parts', body=grow), n('ConcatFromSequence', 'parts', 'y', axis=-1), n('SequenceLength', 'parts', 'count'), n('Unsqueeze', 'count first', 'c1'),
     n('Concat', 'c1 c1', 'counts', axis=0), n('SequenceAt', 'parts last', 'end')], [v('x', F, [2, 6]), v('m', I, [])], [v('y', F, [2, None]), v('counts', I, [2]), v('end', F, [2, None])],
     [dict(x=f(2, 6), m=i64(m)) for m in (3, 5, 1, 3)], [('yes', np.array(True)), ('one', i64(1)), ('two', np.float32(2)), ('first', i64([0])), ('second', i64([1])), ('last', i64(-1))])
# three places, the oldest element leaves at every step; the list from outside is one of the states and read by the body as well
turn = body([n('SequenceAt', 's zero', 'old'), n('SequenceAt', 'list i3', 'from_outside'), n('Add', 'old from_outside', 'sum'), n('SequenceErase', 's zero', 'fewer'), n('SequenceInsert', 'fewer sum', 's_out'), n('Identity', 'go_in', 'go'),
     n('Mul', 'sum half', 'row')], [v('i3', I, []), v('go_in', B, []), seq('s')], [v('go', B, []), seq('s_out'), v('row', F, [4])], 'turn')
case('a_list_that_turns', [n('Neg', 'x', 'nx'), n('Mul', 'x x', 'xx'), n('SequenceConstruct', 'x nx xx', 'list'), n('Loop', 'm yes list', 'turned rows', body=turn), n('Add', 'x half', 'a'), n('Sub', 'x half', 'b'), n('Mul', 'a b', 'c'),
     n('ConcatFromSequence', 'turned', 'y', axis=0, new_axis=1), n('ConcatFromSequence', 'list', 'before', axis=1, new_axis=1)], [v('x', F, [4]), v('m', I, [])],
     [v('y', F, [3, 4]), v('before', F, [4, 3]), v('rows', F, [None, 4]), v('c', F, [4])], [dict(x=f(4), m=i64(m)) for m in (3, 2, 0, 3)], [('yes', np.array(True)), ('zero', i64(0)), ('half', np.float32(.5))])
# one branch makes a list, the other hands on the one from outside, or an optional with a list in it
split = body([n('SplitToSequence', 'x two', 'l1', axis=0)], [], [seq('l1')], 'split')
case('a_list_from_a_branch', [n('ReduceSum', 'x', 'sum', keepdims=0), n('Greater', 'sum limit', 'more'), n('Sin', 'x', 'sx'), n('SequenceConstruct', 'x sx', 'pair'), n('If', 'more', 'list', then_branch=split, else_branch=body([n('Identity', 'pair', 'l2')], [], [seq('l2')], 'same')),
     n('Cos', 'x', 'cx'), n('ConcatFromSequence', 'list', 'y', axis=0), n('SequenceAt', 'list one', 'second')], [v('x', F, [5, 3]), v('limit', F, [])], [v('y', F, [None, 3]), v('second', F, [None, 3]), v('cx', F, [5, 3])],
     [dict(x=f(5, 3), limit=np.float32(l)) for l in (-1e9, 1e9, -1e9)], [('two', i64(2)), ('one', i64(1))])
some = lambda name, nodes: body(nodes + [n('Optional', 'inner', name)], [], [h.make_value_info(name, h.make_optional_type_proto(h.make_sequence_type_proto(h.make_tensor_type_proto(F, None))))], name + '_branch')
case('an_optional_list_from_a_branch', [n('Not', 'flag', 'other'), n('If', 'other', 'maybe', then_branch=some('o1', [n('Neg', 'x', 'nx'), n('SequenceConstruct', 'nx x', 'inner')]), else_branch=some('o2', [n('SplitToSequence', 'x', 'inner', axis=1)])),
     n('OptionalGetElement', 'maybe', 'list'), n('SequenceAt', 'list one', 'y')], [v('x', F, [2, 3]), v('flag', B, [])], [v('y', F, [2, None])], [dict(x=f(2, 3), flag=np.array(b)) for b in (False, True)], [('one', i64(1))])
# places from the end, and an insertion in front of the last element
case('places_from_the_end', [n('SequenceConstruct', 'a b c', 'l'), n('SequenceInsert', 'l d m1', 'l1'), n('SequenceInsert', 'l1 e m4', 'l2'), n('ConcatFromSequence', 'l2', 'five', axis=0), n('SequenceErase', 'l2 m2', 'l3'), n('SequenceErase', 'l3', 'l4'),
     n('ConcatFromSequence', 'l4', 'three', axis=0), n('SequenceAt', 'l2 m2', 'at')], [v(k, F, [2]) for k in 'abcde'], [v('five', F, [10]), v('three', F, [6]), v('at', F, [2])], [{k: f(2) for k in 'abcde'}], [('m1', i64(-1)), ('m2', i64(-2)), ('m4', i64(-4))])
# all the ways to cut
cuts = [('SplitToSequence', 'x', dict(axis=1)), ('SplitToSequence', 'x', dict(axis=2, keepdims=0)), ('SplitToSequence', 'x two', dict(axis=-1)), ('SplitToSequence', 'x sizes', dict(axis=1)), ('SplitToSequence', 'x whole', dict(axis=0, keepdims=0))]
case('ways_to_cut', [n(op, i, f'l{k}', **a) for k, (op, i, a) in enumerate(cuts)] + [n('SequenceAt', f'l{k} zero', f'first{k}') for k in range(5)] + [n('ConcatFromSequence', 'l0', 'y0', axis=2), n('ConcatFromSequence', 'l1', 'y1', axis=0, new_axis=1),
     n('ConcatFromSequence', 'l2', 'y2', axis=-1), n('ConcatFromSequence', 'l3', 'y3', axis=1), n('ConcatFromSequence', 'l4', 'y4', axis=-1, new_axis=1), n('SplitToSequence', 'row', 'numbers', keepdims=0), n('SequenceInsert', 'numbers most', 'more'),
     n('ConcatFromSequence', 'more', 'y5', axis=0, new_axis=1)], [v('x', F, [2, 4, 5]), v('row', F, [3]), v('most', F, [])],
     [v(f'first{k}', F, [None] * (2 if k == 1 else 3)) for k in range(5)] + [v(f'y{k}', F, [None] * (4 if k == 4 else 1 if k == 5 else 3)) for k in range(6)], [dict(x=f(2, 4, 5), row=f(3), most=np.float32(9))], [('zero', i64(0)), ('two', i64(2)), ('sizes', i64([3, 0, 1])), ('whole', i64([2]))])
# a body for every element: one list, a second one beside it, and a tensor it gets whole; two results
each = body([n('Mul', 'e w', 'p'), n('Add', 'p k', 'm1'), n('ReduceSum', 'e', 'm2', keepdims=1)], [v('e', F, [None, 2]), v('w', F, [None, 2]), v('k', F, [])], [v('m1', F, [None, 2]), v('m2', F, [1, 1])], 'each')
case('a_body_for_every_element', [n('SplitToSequence', 'x sizes', 'l', axis=0), n('SplitToSequence', 'z sizes', 'l2', axis=0), n('SequenceMap', 'l l2 k', 'a b', body=each), n('ConcatFromSequence', 'a', 'y', axis=0), n('ConcatFromSequence', 'b', 'sums', axis=0)],
     [v('x', F, [6, 2]), v('z', F, [6, 2]), v('k', F, [])], [v('y', F, [6, 2]), v('sums', F, [3, 1])], [dict(x=f(6, 2), z=f(6, 2), k=np.float32(k)) for k in (1, 7)], [('sizes', i64([1, 3, 2]))])
# a state that begins with nothing in it
case('a_state_grows_from_nothing', [n('Loop', 'm yes none', 'y', body=body([n('Mul', 'x two', 'd'), n('Concat', 's d', 's_out', axis=0), n('Identity', 'go_in', 'go')], [v('i', I, []), v('go_in', B, []), v('s', F, [None, 2])],
     [v('go', B, []), v('s_out', F, [None, 2])], 'more'))], [v('m', I, []), v('x', F, [1, 2])], [v('y', F, [None, 2])], [dict(m=i64(m), x=f(1, 2)) for m in (3, 2)], [('yes', np.array(True)), ('two', np.float32(2)), ('none', np.zeros((0, 2), np.float32))])
# a shape without numbers makes a scalar, in a body too
case('a_number_made_in_a_body', [n('Loop', 'm yes x zero', 'y t', body=body([n('ReduceSum', 's', 'one', keepdims=1), n('Reshape', 'one no_sides', 'sum'), n('Div', 's sum', 's_out'), n('Add', 't sum', 't_out'), n('Identity', 'go_in', 'go')], [v('i', I, []), v('go_in', B, []), v('s', F, [2, 3]), v('t', F, [])],
     [v('go', B, []), v('s_out', F, [2, 3]), v('t_out', F, [])], 'shares'))], [v('m', I, []), v('x', F, [2, 3])], [v('y', F, [2, 3]), v('t', F, [])], [dict(m=i64(3), x=np.abs(f(2, 3)) + 1)], [('yes', np.array(True)), ('zero', np.float32(0)), ('no_sides', np.zeros(0, np.int64))])
json.dump(cases, open(sys.argv[1], 'w', newline='\n')); print(len(cases), 'models')
