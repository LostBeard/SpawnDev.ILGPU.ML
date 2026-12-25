"""run_in_mediapipe.py DIR : runs every DIR/N.tflite in MediaPipe's own graph with the numbers of DIR/N.npy and writes what comes out to DIR/N.out.npy.

The file takes one picture of float32 numbers [1, 1, n, 1] and gives one list. TensorFlow's interpreter does not know the operators MediaPipe adds, its own package does. Called by gen_tflite_ops.py with the Python that
MEDIAPIPE_PYTHON names (pip install mediapipe==0.10.21, which wants an older numpy than TensorFlow).
"""
import glob, os, sys
import numpy as np, mediapipe as mp
from google.protobuf import text_format
from mediapipe.framework import calculator_pb2
from mediapipe.calculators.tensor import inference_calculator_pb2, tensor_converter_calculator_pb2, tensors_to_floats_calculator_pb2      # their options, for the text below
from mediapipe.calculators.tflite import tflite_custom_op_resolver_calculator_pb2

GRAPH = """
input_stream: "picture" output_stream: "numbers"
node { calculator: "TfLiteCustomOpResolverCalculator" output_side_packet: "OP_RESOLVER:operators" options { [mediapipe.TfLiteCustomOpResolverCalculatorOptions.ext] { use_gpu: false } } }
node { calculator: "TensorConverterCalculator" input_stream: "IMAGE:picture" output_stream: "TENSORS:in"
  options { [mediapipe.TensorConverterCalculatorOptions.ext] { zero_center: false use_custom_normalization: true custom_div: 1 custom_sub: 0 max_num_channels: 1 } } }
node { calculator: "InferenceCalculator" input_side_packet: "OP_RESOLVER:operators" input_stream: "TENSORS:in" output_stream: "TENSORS:out"
  options { [mediapipe.InferenceCalculatorOptions.ext] { model_path: "%s" delegate { tflite {} } } } }
node { calculator: "TensorsToFloatsCalculator" input_stream: "TENSORS:out" output_stream: "FLOATS:numbers" }
"""
for path in sorted(glob.glob(os.path.join(os.path.abspath(sys.argv[1]), "*.tflite"))):
    given = np.load(path[:-7] + ".npy").astype(np.float32).reshape(1, -1); got = []
    try:
        graph = mp.CalculatorGraph(graph_config=text_format.Parse(GRAPH % path, calculator_pb2.CalculatorGraphConfig()))
        graph.observe_output_stream("numbers", lambda name, packet: got.append(np.float32(mp.packet_getter.get_float_list(packet))))
        graph.start_run(); graph.add_packet_to_input_stream("picture", mp.packet_creator.create_image_frame(given, image_format=mp.ImageFormat.VEC32F1).at(0)); graph.wait_until_idle(); graph.close()
        np.save(path[:-7] + ".out.npy", got[0])
    except Exception as e: print("MEDIAPIPE", os.path.basename(path), str(e).replace("\n", " ")[:400])
