"""gen_tf_saved_models.py OUT.json : small TensorFlow SavedModels, all their files, with inputs and what TensorFlow gives for them. For MLTestBase.TFSavedModelTests.

Written as programs write them: tf.saved_model.save, Keras' export, and the builder of TensorFlow 1. "refused": words of the message that says why a model cannot run.
Needs: pip install tensorflow-cpu (runs on GitHub's Linux machines in about two minutes).
"""
import base64, json, os, shutil, sys, tempfile
import numpy as np, tensorflow as tf

v1 = tf.compat.v1; rng = np.random.default_rng(11); cases = []; left = []; F = tf.float32
def f(*shape, lo=-2.0, hi=2.0): return (rng.random(shape) * (hi - lo) + lo).astype(np.float32)
def flat(a): a = np.asarray(a); return dict(shape=list(a.shape), type=str(a.dtype), values=[float(v) for v in a.astype(np.float64).ravel()])
def spec(name, *shape, t=F): return tf.TensorSpec(shape, t, name=name)


def add(name, save, runs=(), signature=None, within=1e-5, shapes=None, refused=None, tags=None):
    """save: folder -> None. runs: inputs by the signature's names. The values are those of the model as TensorFlow loads it again."""
    folder = tempfile.mkdtemp()
    try:
        save(folder); files = {}
        for at, _, names in os.walk(folder):
            for n in sorted(names):
                p = os.path.join(at, n); r = os.path.relpath(p, folder).replace(os.sep, "/")
                if r == "saved_model.pb" or r.startswith("variables/"): files[r] = base64.b64encode(open(p, "rb").read()).decode()
        c = dict(name=name, files=files, within=within)
        if signature: c["signature"] = signature
        if tags: c["tags"] = tags
        if shapes: c["shapes"] = shapes
        if refused: c["refused"] = refused
        else:
            call = tf.saved_model.load(folder, tags=tags).signatures[signature or "serving_default"]; c["runs"] = []
            for x in runs: y = call(**{k: tf.constant(v) for k, v in x.items()}); c["runs"].append(dict(inputs={k: flat(v) for k, v in x.items()}, outputs={k: flat(v) for k, v in sorted(y.items())}))
        cases.append(c); print(name, "|", len(files), "files,", sum(len(v) for v in files.values()) * 3 // 4, "bytes")
    except Exception as e: left.append(name); print("LEFT OUT", name, type(e).__name__, str(e).replace("\n", " ")[:300])
    finally: shutil.rmtree(folder, ignore_errors=True)


def module(call, *specs, **variables):          # a tf.Module with these variables and one function
    m = tf.Module()
    for k, v in variables.items(): setattr(m, k, v)
    m.call = tf.function(lambda *a: call(m, *a), input_signature=specs); return m


a, b = f(6, 5), f(5); add("a layer", lambda d: tf.saved_model.save(module(lambda m, x: tf.nn.relu(x @ m.w + m.b), spec("x", None, 6), w=tf.Variable(a), b=tf.Variable(b)), d), [dict(x=f(2, 6)), dict(x=f(5, 6))])
def several(d):
    m = tf.Module(); m.w = tf.Variable(f(4, 3), name="w"); m.scale = tf.Variable(2.5)
    m.double = tf.function(lambda x: dict(twice=x * 2., scaled=x * m.scale), input_signature=[spec("x", None, 4)]); m.score = tf.function(lambda left, right: dict(score=left @ m.w, total=tf.reduce_sum(right) + m.scale), input_signature=[spec("left", None, 4), spec("right", 3)])
    tf.saved_model.save(m, d, signatures=dict(double=m.double, score=m.score))
add("several signatures: score", several, [dict(left=f(2, 4), right=f(3))], signature="score"); add("several signatures: double", several, [dict(x=f(3, 4))], signature="double")
add("several signatures, none named", several, refused=["'double'", "'score'", "TFSavedModelOptions.Signature"]); add("a signature that is not there", several, signature="other", refused=["'other'", "'double'"])

def kinds(d):
    v = dict(half=tf.Variable(f(3, 4).astype(np.float16)), brain=tf.Variable(tf.cast(f(4), tf.bfloat16)), double=tf.Variable(f(3, 4).astype(np.float64)), whole=tf.Variable(rng.integers(-9, 9, (3, 4)), dtype=tf.int32), long=tf.Variable(rng.integers(-9, 9, 4), dtype=tf.int64), yes=tf.Variable([True, False, True, True]), small=tf.Variable(np.int8([-3, 4, 5, -128])), byte=tf.Variable(np.uint8([3, 4, 5, 255])))
    tf.saved_model.save(module(lambda m, x: dict(half=x * tf.cast(m.half, F), brain=x + tf.cast(m.brain, F), double=tf.cast(m.double, F) - x, whole=m.whole + tf.cast(x, tf.int32), long=tf.cast(m.long, F) * x, yes=tf.where(m.yes, x, -x), small=x * tf.cast(m.small, F), byte=x * tf.cast(m.byte, F)), spec("x", None, 4), **v), d)
add("variables of every kind", kinds, [dict(x=f(3, 4))])
add("a table of rows", lambda d: tf.saved_model.save(module(lambda m, ids: tf.nn.embedding_lookup(m.table, ids) + m.table[2], spec("ids", None, None, t=tf.int32), table=tf.Variable(f(50, 8))), d), [dict(ids=np.int32([[1, 2, 49], [0, 7, 7]]))])
def places(m, ids): return tf.gather_nd(m.table, ids), m.table[1:, ::2], tf.shape(m.table), tf.transpose(m.table) @ m.table
add("a variable read in many ways", lambda d: tf.saved_model.save(module(places, spec("ids", None, 2, t=tf.int32), table=tf.Variable(f(6, 5))), d), [dict(ids=np.int32([[1, 2], [5, 4], [0, 0]]))])
add("a filter, which is turned", lambda d: tf.saved_model.save(module(lambda m, x: tf.nn.bias_add(tf.nn.conv2d(x, m.f, 2, "SAME"), m.b), spec("picture", None, 9, 9, 3), f=tf.Variable(f(3, 3, 3, 8)), b=tf.Variable(f(8))), d), [dict(picture=f(1, 9, 9, 3)), dict(picture=f(2, 9, 9, 3))])
def loops(m, x):
    y = tf.zeros([tf.shape(x)[0], 4])
    for t in tf.range(3): y = tf.tanh(x @ m.w + y @ m.u) if tf.reduce_sum(x) > float("-inf") else y
    return y
add("variables inside a loop and a branch", lambda d: tf.saved_model.save(module(loops, spec("x", None, 6), w=tf.Variable(f(6, 4)), u=tf.Variable(f(4, 4))), d), [dict(x=f(2, 6))])
class Inner(tf.Module):
    def __init__(self, k): super().__init__(); self.w = tf.Variable(f(4, 4), name="weight"); self.g = tf.Variable(f(4) * k, name="weight")
    @tf.function
    def __call__(self, x): return tf.nn.tanh(x @ self.w) * self.g
class Outer(tf.Module):
    def __init__(self): super().__init__(); self.parts = [Inner(k) for k in range(5)]; self.shared = self.parts[1]
    @tf.function(input_signature=[spec("x", None, 4)])
    def __call__(self, x):
        for p in self.parts: x = x + p(x)
        return dict(y=self.shared(x), x=x)
add("the same name five times, and an output with an input's name", lambda d: (lambda m: tf.saved_model.save(m, d, signatures=m.__call__))(Outer()), [dict(x=f(3, 4))])
def counting(d):
    m = tf.Module(); m.w = tf.Variable(f(4)); m.n = tf.Variable(0.)
    def call(x): m.n.assign_add(1.); return x * m.w + m.n
    m.call = tf.function(call, input_signature=[spec("x", None, 4)]); tf.saved_model.save(m, d)
add("a variable that the model changes", counting, refused=["changes while it runs"])
def nothing(d): m = tf.Module(); m.w = tf.Variable(f(4)); tf.saved_model.save(m, d)
add("no signature", nothing, refused=["no signature", "signatures="])
add("no variables", lambda d: tf.saved_model.save(module(lambda m, x: x @ tf.constant(a), spec("x", None, 6)), d), [dict(x=f(2, 6))])
add("a shape the file does not say", lambda d: tf.saved_model.save(module(lambda m, x: tf.nn.softmax(x) * m.w, tf.TensorSpec(None, F, name="x"), w=tf.Variable(3.)), d), [dict(x=f(2, 6))], shapes=dict(x=[-1, 6]))
def shards(d, size): tf.saved_model.save(module(lambda m, x: x @ m.a @ m.b @ m.c, spec("x", None, 16), a=tf.Variable(f(16, 32)), b=tf.Variable(f(32, 32)), c=tf.Variable(f(32, 3))), d, options=tf.saved_model.SaveOptions(experimental_sharding_callback=tf.train.experimental.MaxShardSizePolicy(max_shard_size=size)))
add("several data files", lambda d: shards(d, 5000), [dict(x=f(2, 16))], within=1e-3)
add("a variable in two pieces", lambda d: shards(d, 3000), [dict(x=f(2, 16))], within=1e-3)

# Keras
tf.keras.utils.set_random_seed(5); L = tf.keras.layers; K = tf.keras.Sequential
def keras(name, model, x, within=1e-5): add("Keras: " + name, lambda d: model.export(d, verbose=False), [{"keras_tensor": x}, {"keras_tensor": np.concatenate([x, x[:1] * .5])}], within=within)
def net(shape, *layers): i = tf.keras.Input(shape, name="keras_tensor"); return tf.keras.Model(i, K(list(layers))(i))
keras("dense", net([6], L.Dense(16, "relu"), L.LayerNormalization(), L.Dropout(.5), L.Dense(3, "softmax")), f(2, 6))
keras("pictures", net([12, 12, 3], L.Conv2D(6, 3, 2, "same"), L.BatchNormalization(), L.ReLU(6), L.DepthwiseConv2D(3, padding="same"), L.SeparableConv2D(8, 3), L.GlobalAveragePooling2D(), L.Dense(3)), f(1, 12, 12, 3), within=2e-5)
for n, layer in (("LSTM", L.LSTM), ("GRU", L.GRU)): keras(n, net([7, 4], layer(5, return_sequences=True), L.Dense(2)), f(2, 7, 4), within=2e-5)
i = tf.keras.Input([5, 8], name="keras_tensor"); keras("attention", tf.keras.Model(i, L.LayerNormalization()(i + L.MultiHeadAttention(2, 4)(i, i, use_causal_mask=True))), f(2, 5, 8), within=2e-5)

# TensorFlow 1
def old(resource, pieces=None, both=False):
    def save(d):
        with tf.Graph().as_default() as g:
            x = v1.placeholder(F, [None, 6], name="x"); part = v1.fixed_size_partitioner(pieces) if pieces else None
            with v1.variable_scope("net", use_resource=resource, partitioner=part): w, bias = [v1.get_variable(n, s, initializer=v1.random_uniform_initializer(-1, 1, seed=k)) for k, (n, s) in enumerate((("w", [6, 5]), ("bias", [5])))]
            step = v1.get_variable("step", initializer=np.int64(3), trainable=False, use_resource=resource)
            y = tf.nn.sigmoid(tf.matmul(x, tf.convert_to_tensor(w)) + tf.convert_to_tensor(bias), name="y"); v1.assign_add(step, 1)
            with v1.Session() as s:
                s.run(v1.global_variables_initializer()); m = v1.saved_model.builder.SavedModelBuilder(d); say = {"serving_default": v1.saved_model.signature_def_utils.predict_signature_def({"numbers": x}, {"out": y})}
                if both: m.add_meta_graph_and_variables(s, ["train"], signature_def_map=say); m.add_meta_graph(["serve"], signature_def_map=say)
                else: m.add_meta_graph_and_variables(s, ["serve"], signature_def_map=say)
                m.save()
    return save
x6 = {"numbers": f(2, 6)}; add("version 1", old(False), [x6]); add("version 1, resources", old(True), [x6]); add("version 1, two graphs", old(False, both=True), [x6], tags=["serve"]); add("version 1, a variable in pieces", old(False, 3), [x6]); add("version 1, a resource in pieces", old(True, 3), [x6])

# an index of many blocks, and what it says of its values
folder = tempfile.mkdtemp(); names = sorted(f"model/of/many/parts/{k % 7}/and/many/more/{k * 7919 % 9000}/kernel/.ATTRIBUTES/VARIABLE_VALUE" for k in range(9000)); some = [f(k % 3 + 1, 2) for k in range(9000)]; tf.raw_ops.SaveV2(prefix=folder + "/v", tensor_names=names, shape_and_slices=[""] * 9000, tensors=some)
index = open(folder + "/v.index", "rb").read(); at = np.cumsum([0] + [s.nbytes for s in some]); print("index of", len(index), "bytes")
# two values in pieces that say of a side that it is whole ("-"), which the partitions of TensorFlow 1 above never do
wide, tall = f(4, 3), f(3, 5); tf.raw_ops.SaveV2(prefix=folder + "/c", tensor_names=["wide", "wide", "tall", "tall"], shape_and_slices=["4 3 0,1:-", "4 3 1,3:-", "3 5 -:0,2", "3 5 -:2,3"], tensors=[wide[:1], wide[1:], tall[:, :2], tall[:, 2:]])
cut = dict(index=base64.b64encode(open(folder + "/c.index", "rb").read()).decode(), data=base64.b64encode(open(folder + "/c.data-00000-of-00001", "rb").read()).decode(), wide=np.asarray(wide).ravel().tolist(), tall=np.asarray(tall).ravel().tolist())
json.dump(dict(cases=cases, cut=cut, index=base64.b64encode(index).decode(), entries=[[names[k], int(at[k]), list(some[k].shape)] for k in range(0, 9000, 97)], count=9000), open(sys.argv[1], "w"), separators=(",", ":"), allow_nan=False); print(len(cases), "cases,", len(left), "left out, TensorFlow", tf.__version__)
