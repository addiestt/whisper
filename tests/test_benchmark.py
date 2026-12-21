import importlib.util
import unittest


class BenchmarkPlanTests(unittest.TestCase):
    def test_plan_covers_requested_variants_without_claiming_accuracy(self):
        self.assertIsNotNone(importlib.util.find_spec('scripts.benchmark'), 'benchmark plan not implemented')
        from scripts.benchmark import build_cases
        cases = build_cases()
        configs = [config for _, config in cases]
        self.assertEqual({5, 8, 10}, {config.get('beam_size', 5) for config in configs})
        self.assertTrue(any(config.get('model') == 'large-v3-turbo' for config in configs))
        self.assertTrue(any(config.get('condition_on_previous_text') is True for config in configs))
        self.assertTrue({'none', 'normalize', 'denoise', 'enhance'}.issubset({config.get('preprocessing', 'none') for config in configs}))


if __name__ == '__main__':
    unittest.main()
