import unittest

from lora_plan import (
    GIB, TARGET_MODULES, ModelShape, UnsupportedConfigError, adapter_bytes,
    fits_on_card, human_bytes, lora_parameters_for_linear, memory_plan,
    module_shapes, total_bytes, trainable_parameters,
)

# Llama-3.1-8B published config.json fields.
LLAMA31_8B = ModelShape(num_hidden_layers=32, hidden_size=4096,
                        intermediate_size=14336, num_attention_heads=32,
                        num_key_value_heads=8, head_dim=128)
LLAMA31_8B_PARAMS = 8_030_261_248


def gib(x):
    return round(x / GIB, 2)


class TestShape(unittest.TestCase):
    def test_from_config_derives_head_dim(self):
        s = ModelShape.from_config({
            "num_hidden_layers": 32, "hidden_size": 4096,
            "intermediate_size": 14336, "num_attention_heads": 32,
            "num_key_value_heads": 8})
        self.assertEqual(s, LLAMA31_8B)

    def test_published_head_dim_wins(self):
        s = ModelShape.from_config({
            "num_hidden_layers": 2, "hidden_size": 64, "intermediate_size": 128,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 24})
        self.assertEqual(s.head_dim, 24)

    def test_kv_heads_default_to_attention_heads(self):
        s = ModelShape.from_config({
            "num_hidden_layers": 12, "hidden_size": 768,
            "intermediate_size": 3072, "num_attention_heads": 12})
        self.assertEqual(s.num_key_value_heads, 12)

    def test_missing_field_refuses(self):
        with self.assertRaises(UnsupportedConfigError):
            ModelShape.from_config({"num_hidden_layers": 12, "hidden_size": 768})

    def test_indivisible_head_grouping_refuses(self):
        with self.assertRaises(UnsupportedConfigError):
            ModelShape(32, 4096, 14336, 32, 7, 128)

    def test_module_shapes_are_gqa_aware(self):
        m = module_shapes(LLAMA31_8B)
        self.assertEqual(m["q_proj"], (4096, 4096))
        self.assertEqual(m["k_proj"], (4096, 1024))
        self.assertEqual(m["v_proj"], (4096, 1024))
        self.assertEqual(m["down_proj"], (14336, 4096))
        self.assertEqual(set(m), set(TARGET_MODULES))


class TestTrainableParameters(unittest.TestCase):
    def test_published_worked_example(self):
        # r=64 on all seven modules of Llama-3.1-8B.
        self.assertEqual(trainable_parameters(LLAMA31_8B, 64), 167_772_160)

    def test_share_of_base(self):
        pct = 100.0 * trainable_parameters(LLAMA31_8B, 64) / LLAMA31_8B_PARAMS
        self.assertAlmostEqual(pct, 2.09, places=2)

    def test_linear_in_rank(self):
        r8 = trainable_parameters(LLAMA31_8B, 8)
        self.assertEqual(trainable_parameters(LLAMA31_8B, 64), r8 * 8)

    def test_attention_only_subset(self):
        subset = ["q_proj", "k_proj", "v_proj", "o_proj"]
        # per layer: 64*(4096+4096) + 2*64*(4096+1024) + 64*(4096+4096)
        expected = 32 * (64 * 8192 + 2 * 64 * 5120 + 64 * 8192)
        self.assertEqual(trainable_parameters(LLAMA31_8B, 64, subset), expected)
        self.assertLess(expected, trainable_parameters(LLAMA31_8B, 64))

    def test_duplicate_module_names_counted_once(self):
        self.assertEqual(
            trainable_parameters(LLAMA31_8B, 16, ["q_proj", "q_proj"]),
            trainable_parameters(LLAMA31_8B, 16, ["q_proj"]))

    def test_unknown_module_refuses(self):
        with self.assertRaises(UnsupportedConfigError):
            trainable_parameters(LLAMA31_8B, 16, ["w_proj"])

    def test_empty_module_set_refuses(self):
        with self.assertRaises(UnsupportedConfigError):
            trainable_parameters(LLAMA31_8B, 16, [])

    def test_rank_zero_refuses(self):
        with self.assertRaises(UnsupportedConfigError):
            lora_parameters_for_linear(4096, 4096, 0)


class TestMemoryPlan(unittest.TestCase):
    def setUp(self):
        self.t = trainable_parameters(LLAMA31_8B, 64)

    def test_adapter_file_size(self):
        self.assertEqual(human_bytes(adapter_bytes(self.t)), "320.00 MiB")

    def test_lora16_totals_match_published_table(self):
        p = memory_plan(LLAMA31_8B_PARAMS, self.t, "lora16")
        self.assertEqual(gib(p["frozen_base"]), 14.96)
        self.assertEqual(gib(p["optimizer_state"]), 1.25)
        self.assertEqual(gib(total_bytes(p)), 18.46)

    def test_qlora4_totals_match_published_table(self):
        p = memory_plan(LLAMA31_8B_PARAMS, self.t, "qlora4")
        self.assertEqual(gib(p["frozen_base"]), 3.86)
        self.assertEqual(gib(total_bytes(p)), 7.36)

    def test_double_quant_costs_more_than_plain_nf4(self):
        dq = memory_plan(LLAMA31_8B_PARAMS, self.t, "qlora4", double_quant=True)
        plain = memory_plan(LLAMA31_8B_PARAMS, self.t, "qlora4", double_quant=False)
        self.assertGreater(dq["frozen_base"], plain["frozen_base"])

    def test_full_finetune_totals_match_published_table(self):
        p = memory_plan(LLAMA31_8B_PARAMS, self.t, "full")
        self.assertEqual(p["frozen_base"], 0.0)
        self.assertEqual(gib(p["trainable_weights_fp16"]), 14.96)
        self.assertEqual(gib(p["master_weights_fp32"]), 29.92)
        self.assertEqual(gib(p["optimizer_state"]), 59.83)
        self.assertEqual(gib(total_bytes(p)), 120.66)

    def test_sgd_drops_the_optimizer_term(self):
        p = memory_plan(LLAMA31_8B_PARAMS, self.t, "lora16", optimizer="sgd")
        self.assertEqual(p["optimizer_state"], 0.0)
        pm = memory_plan(LLAMA31_8B_PARAMS, self.t, "lora16", optimizer="sgdm")
        self.assertEqual(pm["optimizer_state"], self.t * 4.0)

    def test_unknown_mode_and_optimizer_refuse(self):
        with self.assertRaises(UnsupportedConfigError):
            memory_plan(1, 1, "qlora8")
        with self.assertRaises(UnsupportedConfigError):
            memory_plan(1, 1, "lora16", optimizer="lion")

    def test_activations_are_an_input_not_a_guess(self):
        p = memory_plan(LLAMA31_8B_PARAMS, self.t, "lora16", activation_bytes=0.0)
        self.assertEqual(p["activations"], 0.0)


class TestFit(unittest.TestCase):
    def test_4090_fits_lora16_with_spare(self):
        t = trainable_parameters(LLAMA31_8B, 64)
        p = memory_plan(LLAMA31_8B_PARAMS, t, "lora16")
        ok, spare = fits_on_card(p, 24 * GIB)
        self.assertTrue(ok)
        self.assertEqual(gib(spare), 5.54)

    def test_4090_cannot_full_finetune(self):
        t = trainable_parameters(LLAMA31_8B, 64)
        p = memory_plan(LLAMA31_8B_PARAMS, t, "full")
        ok, spare = fits_on_card(p, 24 * GIB)
        self.assertFalse(ok)
        self.assertEqual(gib(spare), -96.66)

    def test_reserve_is_subtracted(self):
        p = memory_plan(LLAMA31_8B_PARAMS, 0, "lora16", activation_bytes=0.0)
        _, a = fits_on_card(p, 24 * GIB)
        _, b = fits_on_card(p, 24 * GIB, reserve_bytes=1 * GIB)
        self.assertAlmostEqual(a - b, float(GIB))


class TestHuman(unittest.TestCase):
    def test_units(self):
        self.assertEqual(human_bytes(0), "0.00 B")
        self.assertEqual(human_bytes(GIB), "1.00 GiB")
        self.assertEqual(human_bytes(-2048), "-2.00 KiB")


if __name__ == "__main__":
    unittest.main()
