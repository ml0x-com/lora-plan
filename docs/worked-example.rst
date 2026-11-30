Counting adapters and checking a memory budget
==============================================

This example uses 32 decoder layers, a hidden size of 4,096, an intermediate
size of 14,336, 32 query heads and eight key/value heads. Those dimensions describe
the Llama-3.1-8B example used by the existing test suite. They are inputs to this
example, not a claim that every 8B model has the same layout.

Why grouped-query attention matters
-----------------------------------

For a linear map with ``in_features`` inputs and ``out_features`` outputs,
LoRA adds two matrices containing ``rank * (in_features + out_features)``
parameters. A key or value projection here has shape ``4096 x 1024`` because
there are eight key/value heads of size 128. Treating it as ``4096 x 4096``
overstates the adapter count.

.. code-block:: python

   from lora_plan import (
       GIB, ModelShape, adapter_bytes, fits_on_card, human_bytes,
       memory_plan, module_shapes, total_bytes, trainable_parameters,
   )

   shape = ModelShape.from_config({
       "num_hidden_layers": 32,
       "hidden_size": 4096,
       "intermediate_size": 14336,
       "num_attention_heads": 32,
       "num_key_value_heads": 8,
   })
   assert module_shapes(shape)["k_proj"] == (4096, 1024)
   trainable = trainable_parameters(shape, rank=64)
   assert trainable == 167_772_160
   assert human_bytes(adapter_bytes(trainable)) == "320.00 MiB"

The default target set contains query, key, value, output, gate, up and down
projections. Pass ``target_modules`` explicitly when your PEFT configuration
uses a smaller set. Repeated module names are counted once; unknown names raise
``UnsupportedConfigError``.

Memory terms and assumptions
----------------------------

This calculation uses 8,030,261,248 base parameters and an activation allowance
of one GiB. The allowance is an explicit example input. Replace it with a value
appropriate to your measured workload, sequence length and checkpointing setup.

.. code-block:: python

   base_parameters = 8_030_261_248
   plan = memory_plan(
       base_parameters, trainable, mode="lora16", optimizer="adam",
       activation_bytes=1 * GIB,
   )
   assert human_bytes(total_bytes(plan)) == "18.46 GiB"
   fits, spare = fits_on_card(plan, 24 * GIB)
   assert fits
   assert human_bytes(spare) == "5.54 GiB"

The LoRA plan stores the frozen base at two bytes per parameter. Each trained
parameter adds two bytes for weights, two for gradients, four for a master copy
and eight for Adam state. The activation allowance is added once.

Using the same assumptions, the three supported modes produce these totals:

.. list-table::
   :header-rows: 1

   * - Mode
     - Calculated total
   * - ``lora16``
     - 18.46 GiB
   * - ``qlora4``
     - 7.36 GiB
   * - ``full``
     - 120.66 GiB

``qlora4`` uses the library's stated 4.127 bits per frozen parameter with double
quantization enabled. ``full`` trains all base parameters and ignores the
adapter count. These totals do not establish an observed training peak. CUDA
context, temporary kernels, allocator fragmentation and extra application
buffers can require more space. Use ``reserve_bytes`` in ``fits_on_card`` to
subtract a separate allowance from card capacity.

The original derivation and interactive comparison are in
`ml0x's LoRA parameter and memory method <https://ml0x.com/calculators/lora-hyperparameters.html>`_.
That page explains the same named byte terms; the library tests pin the worked
example to them. Changing learning rate, dropout or ``lora_alpha`` does not change
this adapter parameter count.

Reproduce the checks
--------------------

From the source checkout, run::

   python -m unittest discover -s tests

The tests run offline and need no GPU. They check the arithmetic and invalid
input behavior. They do not validate the performance or peak memory of a real
training run.
