lora-plan
=========

``lora-plan`` is a dependency-free Python library for counting LoRA adapter
parameters and calculating the memory terms of a Llama-style training plan.
It reads model dimensions supplied by the caller. It does not contact an API,
load model weights, allocate GPU memory or run training.

The parameter count is exact for the supported decoder layout and target
modules. A memory plan depends on the chosen precision, optimizer and activation
allowance. It is a calculation under those assumptions, not a measurement of
peak GPU use.

Install
-------

The existing package is available through the maintainer's Conda channel::

   conda install -c freedomluckystrike lora-plan

You can also install the public source checkout::

   git clone https://github.com/theluckystrike/lora-plan.git
   cd lora-plan
   python -m pip install .

Quick start
-----------

.. code-block:: python

   from lora_plan import ModelShape, trainable_parameters

   shape = ModelShape.from_config({
       "num_hidden_layers": 32,
       "hidden_size": 4096,
       "intermediate_size": 14336,
       "num_attention_heads": 32,
       "num_key_value_heads": 8,
   })
   trainable = trainable_parameters(shape, rank=64)
   assert trainable == 167_772_160

Use your model's actual configuration. A rank and a model name alone do not
specify the number of trainable parameters: the selected projection modules
matter too.

Contents
--------

.. toctree::
   :maxdepth: 2

   worked-example
   api

The source and tests are in the
`public lora-plan repository <https://github.com/theluckystrike/lora-plan>`_.
The project is licensed under MIT.
