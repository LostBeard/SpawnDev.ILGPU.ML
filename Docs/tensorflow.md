# TensorFlow: SavedModels and frozen graphs

`InferenceSession` loads SavedModels, the folders that TensorFlow and Keras write, and frozen graphs (`.pb`, a serialized `GraphDef`) on all six backends. Each operator of the file becomes one or more operators of the shared
graph, so optimizer passes, kernels and backends are the same as for ONNX.

```csharp
using var session = InferenceSession.CreateFromTFGraphDef(accelerator, File.ReadAllBytes("frozen.pb"));
var results = await session.RunAsync(new() { [session.InputNames[0]] = input });
```

## SavedModels

`tf.saved_model.save(model, "folder")` and `model.export("folder")` of Keras write `saved_model.pb`, `variables/variables.index` and one or more `variables/variables.data-...`. Nothing has to be converted:

```csharp
using var session = await InferenceSession.CreateFromSavedModelAsync(accelerator, "folder");                             // on this computer
using var session = await InferenceSession.CreateFromSavedModelAsync(accelerator, http, "https://example.org/folder");   // on a server, also in a browser
using var session = await InferenceSession.CreateFromSavedModelAsync(accelerator, (path, ct) => OpenAsync(path, ct));    // from anywhere: path is "saved_model.pb", "variables/variables.index", ...
```

- Inputs and outputs have the names of the **signature**. It is `serving_default`, or the only one there is; `TFSavedModelOptions.Signature` names another. An output with the name of an input gets `_out` behind it.
- `TFSavedModelOptions.InputShapes` gives shapes to inputs of which the file says none, `Tags` chooses between several graphs in one file.
- The weights go from the files to the device one by one. Only those that need another form there, such as the filters of convolutions, are held in memory for a moment. Variables that were saved in pieces are put together.
- SavedModels of TensorFlow 1 run too, with both kinds of variables.
- Refused by name: a model that changes its variables while it runs, inputs that are sparse or ragged, and operators for text.
- `TFSavedModel.Parse` and `TFCheckpoint.Parse` read the files without a session: which signatures there are, and which values with which shapes.

## Frozen graphs

The weights stand in the file as constants. A lone graph that still reads variables (`VarHandleOp`, `VariableV2`) lacks its weights, and is refused with that reason. To freeze a Keras model or a function:

```python
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

call = tf.function(lambda x: model(x, training=False)).get_concrete_function(tf.TensorSpec([None, 224, 224, 3], tf.float32, name="x"))
graph = convert_variables_to_constants_v2(call).graph.as_graph_def()
open("frozen.pb", "wb").write(graph.SerializeToString())
```

## What a run takes and gives

- The inputs are the graph's `Placeholder` nodes, or what an input pipeline (`IteratorGetNext`, a queue) would hand over. The outputs are the nodes that no other node reads. `TFGraphDefOptions` names others:

  ```csharp
  var options = new TFGraphDefOptions { Inputs = new() { ["image"] = new[] { 1, 299, 299, 3 } }, Outputs = new[] { "logits", "features:1" } };
  using var session = InferenceSession.CreateFromTFGraphDef(accelerator, bytes, options: options);
  ```

  `Inputs` gives shapes to inputs of which the file says none. A node that is no `Placeholder` can be named there too: the graph then begins at it. `Outputs` takes TensorFlow's own names, with `:1` for the second result of a node.
- In a graph whose loops or branches were frozen as nodes, ends that nobody reads can stand beside the real outputs. Name the outputs there.
- Complex numbers live inside the graph (`FFT`, `RFFT`, `tf.signal`). A complex output has one more dimension at the end, of size 2: the real and the imaginary part.
- Pictures stay as the file has them, usually channels last: `[batch, height, width, channels]`. Graphs with `data_format = NCHW` run too.
- Sides that the file leaves open (`None`) can change from run to run.
- Only what the outputs need is translated. Training nodes, summaries and savers in the file do no harm.
- Dropout and batch normalization do what the file says: a graph frozen in training mode computes with the statistics of the batch.

## Branches, loops, lists and functions

TensorFlow writes a branch or a loop in one of two ways, and both run: as a node that names functions of the file (`If`, `While`, `PartitionedCall`), and as nodes between the others (`Switch` and `Merge`, `Enter`, `NextIteration` and `Exit`), as
TensorFlow 1 did and as a frozen graph of TensorFlow 2 has them by default. Lists that loops read and fill (`TensorArray*`, `TensorList*`) become ordinary tensors; one that every step gives its next element is collected without a copy of the list per
step. So the recurrent layers of Keras run in either form.

## Operators

An operator without a translation is refused by its name when the model is loaded. Nothing is skipped or approximated: a model with a hole in it gives numbers that look like results.

**Not supported:**

| Operators | Why |
|-----------|-----|
| Text (`StringSplit`, `RegexReplace`, `DecodeJpeg` from bytes, ...) | The graph's values are numbers |
| Hash tables | Their keys are text or 64-bit numbers |
| `Ragged*`, `Sparse*` | Not yet |
| `CudnnRNN*` | Not yet. The blocks for the processor (`LSTMBlockCell`, `BlockLSTM`, `BlockLSTMV2`, `GRUBlockCell`) run |
| Variables and everything that writes to them | See "Which files" |

Random operators (`RandomUniform`, `RandomStandardNormal`, `Multinomial`, ...) give numbers of the right distribution, not TensorFlow's sequence. 64-bit whole numbers are exact up to 2^24, as everywhere in the library.

## How it is checked

`tools/gen_tf_graph_ops.py` writes a small graph for each operator and option, and small Keras models, and records what TensorFlow gives for them, with other sizes for the open sides. The tests `TFGraph_Operators_*` run every graph on every backend and
compare.
