"""CPU tests: model/state-dict compatibility and a tiny synthetic train_member smoke test."""
import dataclasses
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from sciloop.config import load_config
from sciloop.data import MPData, WBMData
from sciloop.inference import predict_pool
from sciloop.model import AtomTransformer, load_model
from sciloop.training import train_member
from tests.helpers import REAL_ROOT

EXPECTED_KEYS = [
    "input_projection.weight", "input_projection.bias",
    *[f"encoder.layers.{i}.{k}" for i in range(2) for k in [
        "self_attn.in_proj_weight", "self_attn.in_proj_bias", "self_attn.out_proj.weight",
        "self_attn.out_proj.bias", "linear1.weight", "linear1.bias", "linear2.weight",
        "linear2.bias", "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"]],
    "regression_head.0.weight", "regression_head.0.bias", "regression_head.1.weight",
    "regression_head.1.bias", "regression_head.4.weight", "regression_head.4.bias",
]


class TestModel(unittest.TestCase):
    def test_state_dict_layout_matches_checkpoints(self):
        # key list printed by notebook cell 87 for ensemble/model_0.pt
        self.assertEqual(list(AtomTransformer().state_dict()), EXPECTED_KEYS)
        n = sum(p.numel() for p in AtomTransformer().parameters())
        self.assertEqual(n, 298369)   # 4 bytes each ~= the 1.20 MB checkpoint files

    def test_config_matches_constructor_defaults(self):
        cfg = load_config()
        m = AtomTransformer()
        self.assertEqual(m.input_projection.in_features, cfg.model.input_dim)
        self.assertEqual(m.input_projection.out_features, cfg.model.d_model)
        self.assertEqual(len(m.encoder.layers), cfg.model.n_layers)
        self.assertEqual(m.encoder.layers[0].self_attn.num_heads, cfg.model.n_heads)
        self.assertEqual(m.encoder.layers[0].dropout.p, cfg.model.dropout)

    def test_cell9_constants(self):
        cfg = load_config()
        t, n, s = cfg.training, cfg.normalization, cfg.seeds
        self.assertEqual((t.batch_size, t.inference_batch_size, t.epochs), (64, 512, 5))
        self.assertEqual((t.learning_rate, t.weight_decay, t.grad_clip), (5e-5, 1e-4, 1.0))
        self.assertEqual((n.target_mean, n.target_std), (0.1740136593580246, 0.45373836159706116))
        self.assertEqual(s.member_seed(3, 4), 42 + 300 + 4)
        b = cfg.budget
        self.assertEqual((b.initial_seed, b.acquisition_size, b.n_rounds, b.oracle_budget), (200, 100, 18, 2000))

    def test_padding_does_not_change_prediction(self):
        torch.manual_seed(0)
        m = AtomTransformer().eval()
        x = torch.randn(1, 5, 128)
        with torch.no_grad():
            a = m(x, torch.ones(1, 5, dtype=torch.bool))
            xp = torch.cat([x, torch.zeros(1, 3, 128)], 1)
            mp = torch.cat([torch.ones(1, 5, dtype=torch.bool), torch.zeros(1, 3, dtype=torch.bool)], 1)
            b = m(xp, mp)
        self.assertTrue(torch.allclose(a, b, atol=1e-5))


def synthetic_data(n_mp=96, n_wbm=40, seed=0):
    r = np.random.default_rng(seed)
    def arrays(n):
        counts = r.integers(2, 9, n)
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        return r.normal(size=(offsets[-1], 128)).astype(np.float32), offsets
    me, mo = arrays(n_mp)
    we, wo = arrays(n_wbm)
    mp = MPData(me, mo, r.normal(0.17, 0.4, n_mp).astype(np.float32),
                np.arange(0, 64, dtype=np.int64), np.arange(64, n_mp, dtype=np.int64))
    ids = np.array([f"w{i}" for i in range(n_wbm)])
    wbm = WBMData(we, wo, ids, {m: i for i, m in enumerate(ids)})
    lookup = {m: float(v) for m, v in zip(ids, r.normal(0.1, 0.2, n_wbm))}
    return mp, wbm, lookup


class TestTrainMemberSmoke(unittest.TestCase):
    """Tiny synthetic CPU run: exercises the cell 9 training path, not a real experiment."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        torch.manual_seed(0)
        torch.save(AtomTransformer().state_dict(), self.tmp / "in.pt")
        cfg = load_config()
        self.cfg = dataclasses.replace(cfg, training=dataclasses.replace(cfg.training, epochs=2, batch_size=16))
        self.mp, self.wbm, self.lookup = synthetic_data()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _train(self, out):
        return train_member(1, self.tmp / "in.pt", self.tmp / out, list(self.wbm.ids[:10]), 3,
                            mp=self.mp, wbm=self.wbm, oracle_lookup=self.lookup,
                            cfg=self.cfg, device=torch.device("cpu"))

    def test_runs_saves_and_is_deterministic(self):
        best1, hist1 = self._train("a.pt")
        best2, hist2 = self._train("b.pt")
        self.assertTrue((self.tmp / "a.pt").exists())
        self.assertFalse(list(self.tmp.glob("*.partial")))
        self.assertEqual(len(hist1), 2)
        self.assertEqual(best1, min(h["val_mae_eV_per_atom"] for h in hist1))
        self.assertEqual(hist1, hist2)
        sa = torch.load(self.tmp / "a.pt", weights_only=True)
        sb = torch.load(self.tmp / "b.pt", weights_only=True)
        self.assertTrue(all(torch.equal(sa[k], sb[k]) for k in sa))

    def test_training_needs_revealed_label(self):
        with self.assertRaises(KeyError):
            revealed_only = {k: v for k, v in self.lookup.items() if k != "w1"}
            train_member(0, self.tmp / "in.pt", self.tmp / "c.pt", ["w0", "w1"], 3,
                         mp=self.mp, wbm=self.wbm, oracle_lookup=revealed_only,
                         cfg=self.cfg, device=torch.device("cpu"))

    def test_predict_pool_shape_and_denormalization(self):
        m = load_model(self.tmp / "in.pt", torch.device("cpu"))
        p = predict_pool([m, m], list(self.wbm.ids), wbm=self.wbm, target_mean=1.0, target_std=0.0,
                         batch_size=7, device=torch.device("cpu"), verbose=False)
        self.assertEqual(p.shape, (2, len(self.wbm.ids)))
        self.assertEqual(p.dtype, np.float32)
        self.assertTrue(np.all(p == 1.0))


@unittest.skipUnless(REAL_ROOT, "set SCILOOP_TEST_ROOT to a copy of /workspace/ENM5310")
class TestRealCheckpoints(unittest.TestCase):
    def test_all_checkpoints_load_strict(self):
        root = Path(REAL_ROOT)
        dirs = [root / "ensemble"] + [root / "active_learning/greedy" / f"round_{r:02d}" for r in range(1, 19)]
        for d in dirs:
            for m in range(5):
                with self.subTest(ckpt=f"{d.name}/model_{m}"):
                    model = load_model(d / f"model_{m}.pt", torch.device("cpu"))
                    self.assertEqual(list(model.state_dict()), EXPECTED_KEYS)


if __name__ == "__main__":
    unittest.main()
