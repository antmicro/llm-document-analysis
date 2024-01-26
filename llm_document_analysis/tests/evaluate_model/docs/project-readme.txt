Kenning
*******

Copyright (c) 2020-2024 Antmicro

[image: Kenning][image]

Kenning is a framework for creating deployment flows and runtimes for
Deep Neural Network applications on various target hardware.

Kenning documentation | Core API | kenning.ai | Tutorials [image:
][image]

Contents:

* Introduction

* Kenning installation

* Kenning structure

* Kenning usage

* Using Kenning as a library in Python scripts

* Adding new implementations


Introduction
============

Kenning aims towards providing modular execution blocks for:

* dataset management,

* model training,

* model optimization and compilation for a given target hardware,

* running models using efficient runtimes on target device,

* model evaluation and performance reports.

These can be used seamlessly regardless of underlying frameworks for
the above-mentioned steps.

Kenning's aim is not to bring yet another training or compilation
framework for deep learning models - there are lots of mature and
versatile frameworks that support certain models, training routines,
optimization techniques, hardware platforms and other components
crucial to the deployment flow. Still, there is no framework that
would support all of the models or target hardware devices -
especially the support matrix between compilation frameworks and
target hardware is extremely sparse. This means that any change in the
application, especially in hardware, may end up in a necessity to
change the entirety or a significant part of the application flow.

Kenning addresses this issue by providing a unified API that focuses
on deployment tasks rather than their implementation - the developer
decides which implementation should be used for each task, and with
Kenning, it is possible to do in a seamless way. This way, switching
to another target platform results, in most cases, in a very small
change in the code, instead of reimplementing larger parts of a
project. This is how Kenning can get the most out of the existing Deep
Neural Network training and compilation frameworks.

Seamless nature of Kenning also allows developers to quickly evaluate
the model on various stages of optimizations and compare them as shown
in Kenning usage.


Kenning installation
====================


Module installation with pip
----------------------------

To install Kenning with its basic dependencies with "pip", run:

   pip install -U git+https://github.com/antmicro/kenning.git

Since Kenning can support various frameworks, and not all of them are
required for users' particular use cases, some of the requirements are
optional. We can distinguish the following groups of extra
requirements:

* "tensorflow" - modules for work with TensorFlow models (ONNX
  conversions, addons, and TensorFlow framework),

* "torch" - modules for work with PyTorch models,

* "mxnet" - modules for work with MXNet models,

* "nvidia_perf" - modules for performance measurements for NVIDIA
  GPUs,

* "object_detection" - modules for work with YOLOv3 object detection
  and the Open Images Dataset V6 computer vision dataset,

* "speech_to_text" - modules for work with audio samples and speech-
  to-text models,

* "iree" - modules for IREE compilation and runtime,

* "tvm" - modules for Apache TVM compilation and runtime,

* "onnxruntime" - modules for ONNX Runtime,

* "nni" - modules for Neural Network Intelligence optimizers,

* "docs" - modules for generating documentation,

* "test" - modules for Kenning framework testing,

* "real_time_visualization" - modules for real time visualization
  runners,

* "pipeline_manager" - modules for communication with visual editor,

* "reports" - modules for generating reports and comparisons,

* "uart" - modules for work with serial ports,

* "renode" - modules for work with Renode,

* "fuzzy" - modules for fuzzy search.

To install the extra requirements, e.g. "tensorflow", run:

   sudo pip install git+https://github.com/antmicro/kenning.git#egg=kenning[tensorflow]

or, in newer "pip" releases:

   pip install "kenning[tensorflow] @ git+https://github.com/antmicro/kenning.git"


Working directly with the repository
------------------------------------

For development purposes, and to use additional resources (such as
sample scripts), clone the repository with:

   git clone https://github.com/antmicro/kenning.git
   cd kenning/

Then install using:

   pip install -e ".[tensorflow,tflite,tvm,reports]"


Kenning structure
=================

[image: ][image]

The "kenning" module consists of the following submodules:

* "core" - provides interface APIs for datasets, models, optimizers,
  runtimes, protocols, and data converters

* "datasets" - provides implementations for datasets

* "modelwrappers" - provides implementations for models for various
  problems implemented in various frameworks,

* "optimizers" - provides implementations for compilers and optimizers
  for deep learning models,

* "runtimes" - provides implementations of runtime on target devices,

* "interfaces" - provides interface classes to group related methods
  used in Kenning "core" classes,

* "protocols" - provides implementations for communication protocols
  between host and tested target,

* "dataproviders" - provides implementations for reading input data
  from various sources, such as camera, directories or TCP
  connections,

* "dataconverters" - provides implementations for data converters for
  various data types

* "outputcollectors" - provides implementations for processing outputs
  from models, i.e. saving results to file, or displaying predictions
  on screen.

* "onnxconverters" - provides ONNX conversions for a given framework
  along with a list of models to test the conversion on,

* "runners" - provide implementations for runners that can be used in
  runtime,

* "drawing" - provides methods for rendering plots for reports,

* "resources" - contains project's resources, like RST templates, or
  trained models,

* "scenarios" - contains executable scripts for running training,
  inference, benchmarks and other tests on target devices,

* "utils" - various functions and classes used in all above-mentioned
  submodules,

* "tests" - submodules for framework testing,

* "pipeline_manager" - contains tools for integrating with Pipeline
  Manager visualizer

* "cli" - provides tools and methods for creating CLI tools based on
  Kenning

"core" classes used throughout the entire Kenning framework:

* "Dataset" class - performs dataset download, preparation, dataset-
  specific input preprocessing (i.e. input file opening,
  normalization), output postprocessing and model evaluation,

* "ModelWrapper" class - trains the model, prepares the model,
  performs model-specific input preprocessing and output
  postprocessing, runs inference on host using native framework,

* "Optimizer" class - optimizes and compiles the model,

* "Runtime" class - loads the model, performs inference on compiled
  model, runs target-specific processing of inputs and outputs, and
  runs performance benchmarks,

* "Protocol" class - implements the communication protocol between the
  host and the target,

* "DataProvider" class - implements data provision from such sources
  as camera, TCP connection or others for inference,

* "OutputCollector" class - implements parsing and utilization of data
  from inference (such as displaying the visualizations, sending the
  results to via TCP),

* "DataConverter" class - performs data conversion from dataset-
  specific format to protocol-specific format and vice versa,

* "Runner" class - represents single runtime processing block.


Kenning usage
=============

There are several ways to use Kenning:

* Using executable scripts from the "scenarios" submodule,
  configurable via JSON files (recommended approach);

* Using executable scripts from the "scenarios" submodule,
  configurable via command-line arguments;

* Using Kenning as a Python module.

Kenning scenarios are executable scripts that can be used for:

* Model training and benchmarking using its native framework
  ("kenning.scenarios.model_training"),

* Model optimization and compilation for target hardware
  ("kenning.scenarios.inference_tester"),

* Model benchmarking on target hardware
  ("kenning.scenarios.inference_tester" and
  "kenning.scenarios.inference_server"),

* Rendering performance and quality reports from benchmark data
  ("kenning.scenarios.render_report"),

* and more.

They are available through the "kenning" executable as subcommands. To
get the current list of subcommands, run:

   kenning -h

The available subcommands are:

* "train" - trains the given model
  ("kenning.scenarios.model_training").

* "optimize" - optimizes and compiles the model for a given target
  device ("kenning.scenarios.inference_tester").

* "test" - runs benchmark and evaluation of the model on the target
  device ("kenning.scenarios.inference_tester").

* "report" - creates Markdown and HTML files summarizing the quality
  of the model in terms of performance and predictions.

* "flow" - runs Kenning-based applications.

* "visual-editor" - runs a graphical interface letting you represent,
  edit and run optimizations and applications in-browser using
  Pipeline Manager.

* "fine-tune-optimizers" - runs a search for the best optimizations
  for a given target platform based on selected optimizers, runtimes
  and models, along with their settings.

* "server" - runs a benchmark and evaluation server on target device.

* "info" - provides information about a given Kenning class.

* "list" - lists available Kenning modules for optimization and
  runtime.

* "fuzzy-search" - searches for class path across Kenning and returns
  it.

* "cache" - manages Kenning cache used for models and datasets.

* "completion" - configures autocompletion feature for Kenning CLI.

