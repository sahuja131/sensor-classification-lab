import json
import subprocess
import sys
import unittest

import numpy as np

from sensor_lab.data import CLASSES, generate, split_groups
from sensor_lab.features import extract
from sensor_lab.experiment import pipelines, run


class SensorLabTests(unittest.TestCase):
    def test_dataset_reproducible(self):
        a = generate(seed=1, devices=8, windows_per_class=2)
        b = generate(seed=1, devices=8, windows_per_class=2)
        np.testing.assert_array_equal(a.signals, b.signals)
        np.testing.assert_array_equal(a.groups, b.groups)
        np.testing.assert_array_equal(a.labels, b.labels)
        self.assertTrue(np.isnan(a.signals).any())

    def test_groups_disjoint_and_exhaustive(self):
        data = generate(devices=12, windows_per_class=2)
        splits = split_groups(data.groups)
        sets = [set(data.groups[x]) for x in splits.values()]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        np.testing.assert_array_equal(np.sort(np.concatenate(list(splits.values()))),
                                      np.arange(len(data.labels)))
        for indices in splits.values():
            self.assertEqual(set(data.labels[indices]), set(CLASSES))

    def test_split_seed_deterministic(self):
        groups = np.repeat(np.arange(16), 2)
        a, b = split_groups(groups, 11), split_groups(groups, 11)
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])
        self.assertFalse(np.array_equal(a["train"], split_groups(groups, 12)["train"]))

    def test_missing_channel_features(self):
        x = np.ones((2, 3, 64), dtype=float)
        x[0, 0, :] = np.nan
        for rich, expected in ((True, 27), (False, 6)):
            features = extract(x, rich)
            self.assertEqual(features.shape, (2, expected))
            self.assertTrue(np.isnan(features[0, 0]))
            self.assertTrue(np.all(np.isfinite(features[1])))

    def test_pipeline_imputer_fit_on_train(self):
        _, model = pipelines(1)["mean_logistic"]
        X = np.array([[1., np.nan], [3., 4.], [5., 6.], [7., 8.]])
        model.fit(X, np.array([0, 0, 1, 1]))
        before = model.named_steps["impute"].statistics_.copy()
        out = model.predict(np.array([[10000., np.nan], [20000., -10000.]]))
        np.testing.assert_array_equal(before, model.named_steps["impute"].statistics_)
        self.assertEqual(len(out), 2)

    def test_validation_selection_and_test_accounting(self):
        report = run(devices=10, windows_per_class=3)
        chosen = report["selected_by_validation_macro_f1"]
        self.assertEqual(report["validation"][chosen]["macro_f1"],
                         max(x["macro_f1"] for x in report["validation"].values()))
        self.assertEqual(sum(map(sum, report["held_out_confusion_matrix"])),
                         report["partition_summary"]["test"]["windows"])
        self.assertTrue(0 <= report["held_out_test"]["macro_f1"] <= 1)

    def test_end_to_end_reproducible(self):
        self.assertEqual(run(devices=10, windows_per_class=2),
                         run(devices=10, windows_per_class=2))

    def test_cli(self):
        output = subprocess.check_output([sys.executable, "-m", "sensor_lab",
                                          "--devices", "8", "--windows-per-class", "2"],
                                         text=True)
        self.assertEqual(len(json.loads(output)["partition_summary"]), 3)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            generate(devices=3)
        with self.assertRaises(ValueError):
            generate(missing_rate=1)
        with self.assertRaises(ValueError):
            split_groups(np.array([1, 2]))
        with self.assertRaises(ValueError):
            extract(np.ones((2, 3)), rich=True)


if __name__ == "__main__":
    unittest.main()
