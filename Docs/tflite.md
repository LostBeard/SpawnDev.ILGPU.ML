# TensorFlow Lite models

`InferenceSession.CreateFromFileAsync`, `CreateFromTFLiteAsync` and `CreateFromTFLiteStreamAsync` load `.tflite` files (TensorFlow Lite, LiteRT, MediaPipe) on all six backends. Each operator of the file becomes one or
more operators of the shared graph, so optimizer passes, kernels and backends are the same as for ONNX.

```csharp
using var session = await InferenceSession.CreateFromFileAsync(accelerator, "model.tflite");
var results = await session.RunAsync(new() { [session.InputNames[0]] = input });
```

## What a run takes and gives

- Pictures stay as the file has them, channels last: `[batch, height, width, channels]`.
- **Quantized models** (INT8, UINT8, INT16): the inputs and outputs of the model are the file's integers, as TensorFlow Lite's own interpreter takes and gives them. Inside, the graph computes with real numbers and rounds behind each operator to the
  values the file's integers can hold. That rounding is part of the model: an activation like RELU6 often stands in the file only as the range of an output. Results can differ from the integer kernels by one step of the output's scale.
- Weights stored as float16, as integers (with one scale or one a channel), or **sparse** (only the values that are not zero) are unpacked when the model is loaded. "Dynamic range" models, with INT8 weights and float inputs, compute with the unpacked
  weights.
- **Models that keep values between runs**: the state of a recurrent layer, a keyword spotter's window, resource variables. `session.HasVariables` says so, `session.ResetVariables()` begins a new sequence. A Keras LSTM written for whole sequences
  keeps its last state in the file's sense too, so call it before every sequence.
- Branches, loops and calls (`IF`, `WHILE`, `CALL_ONCE`, `STABLEHLO_CASE`, `STABLEHLO_COMPOSITE`) run the parts of the file they name.
- The shapes are the ones the file states. TensorFlow Lite's way to give another input size before a run is not there yet.

## Operators

An operator without a translation is refused by its name when the model is loaded. Nothing is skipped or approximated: a model with a hole in it gives numbers that look like results.

**Supported:** every built-in operator that has a kernel in TensorFlow Lite, except those listed below, among them convolutions of two and three dimensions, the recurrent layers (LSTM, RNN, SVDF, one or both directions), non-maximum suppression with and
without soft scores, FFT, sparse lookups, segments and the StableHLO operators with a kernel. In addition the custom operators `TFLite_Detection_PostProcess`, `AudioSpectrogram`, `Mfcc` and MediaPipe's `MaxPoolingWithArgmax2D`, `MaxUnpooling2D`,
`Convolution2DTransposeBias`, `TransformTensorBilinear`, `TransformLandmarks` and `Landmarks2TransformMatrix`.

**Not supported:**

| Operator | Why |
|----------|-----|
| `HASHTABLE`, `HASHTABLE_FIND`, `HASHTABLE_IMPORT`, `HASHTABLE_SIZE`, `SKIP_GRAM`, `LSH_PROJECTION` | They work on text or on 64-bit keys, which the graph's values cannot hold |
| `STABLEHLO_RNG_BIT_GENERATOR` | 64-bit random integers |
| `CONCAT_EMBEDDINGS` and the StableHLO operators that TensorFlow Lite itself has no kernel for | No interpreter runs them, so there is nothing to compare with |
| Custom operators of an application | Only the application knows what they do |

Random operators (`RANDOM_UNIFORM`, `RANDOM_STANDARD_NORMAL`, `MULTINOMIAL`) give numbers of the right distribution, not TensorFlow Lite's sequence.

## How it is checked

`tools/gen_tflite_ops.py` writes a small `.tflite` file for each operator and option and records what TensorFlow Lite's interpreter gives (MediaPipe's own for its operators). The tests `TFLite_Operators_*` run every file on every backend and compare.
