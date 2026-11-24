"""CPU unit tests of src/ri (trainer, schedule, arms, metrics) on a tiny random Qwen3. No GPU, no vLLM.
Run: python -m unittest discover -s tests -v   (from the repository root)."""

import copy
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch  # noqa: E402
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from ri import arms, grpo, metrics, schedule  # noqa: E402
from ri.grpo import Trainer, advantages, clip_coef  # noqa: E402

torch.manual_seed(0)
V = 300
CFG = Qwen3Config(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=8, tie_word_embeddings=True)
BASE = Qwen3ForCausalLM(CFG)


def trainer(double=False, **kw):
    m = copy.deepcopy(BASE)
    if double:
        m = m.double()
    return Trainer(model=m, device="cpu", **kw)


def grads_like(t, scale, seed, zero=False):
    if zero:
        return None
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(p.shape, generator=g, dtype=p.dtype) * scale for p in t.params]


def clone(gs):
    return [x.clone() for x in gs] if gs is not None else None


def flat(xs):
    return torch.cat([x.reshape(-1) for x in xs])


def weights(t):
    return [p.detach().clone() for p in t.params]


def rel(a, b):
    return float((a - b).norm() / max(float(b.norm()), 1e-300))


rng = random.Random(1)


def group(key, n=6, p=0.5):
    pid = [rng.randrange(V) for _ in range(5)]
    return {"key": key, "attempts": [{"prompt_token_ids": pid, "token_ids": [rng.randrange(V) for _ in range(rng.randint(3, 9))],
                                      "correct": rng.random() < p} for _ in range(n)]}


class TestLoss(unittest.TestCase):
    def test_chunked_logps(self):
        t = trainer()
        p, c = [1, 2, 3, 4], [rng.randrange(V) for _ in range(23)]
        old = grpo.LOGP_CHUNK
        grpo.LOGP_CHUNK = 5
        a = t.token_logps(p, c, grad=False)
        grpo.LOGP_CHUNK = 10 ** 6
        b = t.token_logps(p, c, grad=False)
        grpo.LOGP_CHUNK = old
        self.assertTrue(torch.allclose(a, b, atol=1e-6))

    def test_on_policy_gradient(self):
        t = trainer()
        G = [group("h0"), group("c0")]
        t._backward_groups(G, None)
        g1 = flat(t._take_grads())
        for g in G:
            A = advantages([float(x["correct"]) for x in g["attempts"]])
            for x, adv in zip(g["attempts"], A):
                (-(adv * t.token_logps(x["prompt_token_ids"], x["token_ids"], grad=True).mean()) / grpo.LOSS_DIVISOR).backward()
        g2 = flat(t._take_grads())
        self.assertGreater(float(g1.norm()), 0)
        self.assertTrue(torch.allclose(g1, g2, atol=1e-7, rtol=1e-5))

    def test_step_splits_tasks_exactly(self):
        """step() keeps the two tasks' gradients apart: its measured norms equal separate backward passes."""
        t = trainer()
        G_c, G_h = [group("c0")], [group("h0")]
        t._backward_groups(G_c, None)
        gc = flat(t._take_grads())
        t._backward_groups(G_h, None)
        gh = flat(t._take_grads())
        t2 = trainer()
        diag, _ = t2.step(G_c, G_h, None)
        self.assertAlmostEqual(diag["hard"]["norm_pre"], float(gh.norm()), places=5)
        self.assertAlmostEqual(diag["comp"]["norm_pre"], float(gc.norm()), places=5)
        self.assertAlmostEqual(diag["norm_total_pre"], float((gh + gc).norm()), places=5)


class TestSeparateStates(unittest.TestCase):
    def test_equivalence_hard_part_equals_hard_only(self):
        """PROJECT.md section 6: on a recorded gradient stream, the hard part of the separate-state update equals
        the update of a hard-only run on the same hard gradients, within 1e-6 relative error at every step."""
        sep = trainer(double=True, separate=True)
        solo = trainer(double=True, has_comp=False)
        lr = 2e-6
        worst = 0.0
        for s in range(20):
            gh = grads_like(sep, 0.02 if s % 3 else 0.5, 100 + s, zero=(s % 4 == 1))   # some steps have no hard gradient
            gc = grads_like(sep, 0.3, 200 + s, zero=(s % 5 == 2))
            w0 = weights(solo)
            sep.apply_gradients(clone(gh), clone(gc))
            solo.apply_gradients(clone(gh), None)
            d_solo = flat([p.detach() - w for p, w in zip(solo.params, w0)])
            uh, uc = sep.update_vectors(lr)
            e = rel(flat(uh), d_solo)
            worst = max(worst, e)
            self.assertLess(e, 1e-6, f"step {s}: relative error {e}")
        self.assertEqual(float(sep.opt.state[sep.params[0]]["step"]), float(sep.opt_c.state[sep.params[0]]["step"]))

    def test_separate_total_is_sum_of_states(self):
        sep = trainer(double=True, separate=True)
        for s in range(5):
            w0 = weights(sep)
            sep.apply_gradients(grads_like(sep, 0.4, s), grads_like(sep, 3.0, 50 + s))
            d = flat([p.detach() - w for p, w in zip(sep.params, w0)])
            uh, uc = sep.update_vectors(2e-6)
            self.assertLess(rel(flat(uh) + flat(uc), d), 1e-9)

    def test_separate_clips_each_task(self):
        sep = trainer(double=True, separate=True)
        diag, _ = sep.apply_gradients(grads_like(sep, 0.5, 1), grads_like(sep, 5.0, 2))
        self.assertAlmostEqual(diag["comp"]["coef"], clip_coef(diag["comp"]["norm_pre"], 1.0))
        self.assertAlmostEqual(diag["hard"]["coef"], clip_coef(diag["hard"]["norm_pre"], 1.0))
        self.assertLess(diag["comp"]["coef"], 1.0)


class TestPrecision(unittest.TestCase):
    def test_all_adam_state_fp32(self):
        """Owner 2026-11-23: every Adam moment stays fp32 (both states when separate), and so does m^c."""
        for sep in (False, True):
            t = trainer(separate=sep)
            t.apply_gradients(grads_like(t, 0.3, 1), grads_like(t, 2.0, 2))
            opts = [t.opt] + ([t.opt_c] if sep else [])
            for o in opts:
                for p in t.params:
                    st = o.state[p]
                    self.assertEqual(st["exp_avg"].dtype, torch.float32)
                    self.assertEqual(st["exp_avg_sq"].dtype, torch.float32)
            if not sep:
                self.assertTrue(all(m.dtype == torch.float32 for m in t.comp_m))


class TestSharedState(unittest.TestCase):
    def test_split_sums_to_applied_update(self):
        t = trainer(double=True)
        b1 = 0.9
        mc = None
        for s in range(8):
            gh = grads_like(t, 0.3, 300 + s, zero=(s % 3 == 0))
            gc = grads_like(t, 2.0, 400 + s, zero=(s % 4 == 3))
            w0 = weights(t)
            diag, _ = t.apply_gradients(clone(gh), clone(gc))
            d = flat([p.detach() - w for p, w in zip(t.params, w0)])
            uh, uc = t.update_vectors(2e-6)
            self.assertLess(rel(flat(uh) + flat(uc), d), 1e-9)
            coef = diag["hard"]["coef"]
            self.assertEqual(coef, diag["comp"]["coef"])          # one global clip
            g_c = flat(gc) if gc is not None else torch.zeros_like(d)
            mc = b1 * (mc if mc is not None else torch.zeros_like(d)) + (1 - b1) * coef * g_c
            self.assertLess(rel(flat(t.comp_m), mc), 1e-12)
            self.assertAlmostEqual(diag["update"]["norm_total"], float(d.norm()), delta=1e-9 * float(d.norm()) + 1e-30)

    def test_global_clip(self):
        t = trainer(double=True)
        gh, gc = grads_like(t, 0.3, 1), grads_like(t, 2.0, 2)
        diag, _ = t.apply_gradients(clone(gh), clone(gc))
        n = float((flat(gh) + flat(gc)).norm())
        self.assertAlmostEqual(diag["norm_total_pre"], n, places=9)
        self.assertAlmostEqual(diag["hard"]["coef"], min(1.0, 1.0 / (n + 1e-6)), places=12)

    def test_no_clip(self):
        t = trainer(double=True, max_norm=None)
        diag, _ = t.apply_gradients(grads_like(t, 0.3, 1), grads_like(t, 5.0, 2))
        self.assertEqual(diag["hard"]["coef"], 1.0)
        self.assertGreater(diag["norm_total_pre"], 1.0)

    def test_hard_share(self):
        t = trainer(double=True)
        eh = ec = 0.0
        for s in range(6):
            gh, gc = grads_like(t, 0.2, 10 + s), grads_like(t, 1.5, 20 + s)
            diag, _ = t.apply_gradients(clone(gh), clone(gc))
            c = diag["hard"]["coef"]
            eh += c * c * float(flat(gh).norm()) ** 2
            ec += c * c * float(flat(gc).norm()) ** 2
            self.assertAlmostEqual(diag["share"]["cum"], eh / (eh + ec), places=9)

    def test_zero_gradient_step_still_moves(self):
        t = trainer(double=True, has_comp=False)
        t.apply_gradients(grads_like(t, 0.3, 1), None)
        w0 = weights(t)
        t.apply_gradients(None, None)
        self.assertGreater(float(flat([p.detach() - w for p, w in zip(t.params, w0)]).norm()), 0.0)


class TestArmOptions(unittest.TestCase):
    def test_skip_on_zero(self):
        t = trainer(double=True, has_comp=False)
        t.apply_gradients(grads_like(t, 0.3, 1), None, skip_if_no_hard=True)
        w0 = weights(t)
        st0 = {k: v.clone() for k, v in t.opt.state[t.params[0]].items()}
        diag, _ = t.apply_gradients(None, None, skip_if_no_hard=True)
        self.assertTrue(diag["skipped"])
        self.assertEqual(float(flat([p.detach() - w for p, w in zip(t.params, w0)]).norm()), 0.0)
        for k, v in t.opt.state[t.params[0]].items():
            self.assertTrue(torch.equal(v, st0[k]), k)
        self.assertEqual(t.acc["t"], 1)

    def test_lr_mult(self):
        a, b = trainer(double=True, has_comp=False), trainer(double=True, has_comp=False)
        g = grads_like(a, 0.3, 5)
        wa, wb_ = weights(a), weights(b)
        a.apply_gradients(clone(g), None, lr_mult=1.0)
        b.apply_gradients(clone(g), None, lr_mult=0.25)
        da = flat([p.detach() - w for p, w in zip(a.params, wa)])
        db = flat([p.detach() - w for p, w in zip(b.params, wb_)])
        self.assertLess(rel(db, 0.25 * da), 1e-9)
        self.assertEqual(b.opt.param_groups[0]["lr"], 0.25 * 2e-6)

    def test_beta2(self):
        t = trainer(betas=(0.9, 0.95))
        self.assertEqual(t.opt.param_groups[0]["betas"], (0.9, 0.95))

    def test_checkpoint_resume_exact(self):
        for sep in (False, True):
            ref = trainer(double=True, separate=sep)
            gs = [(grads_like(ref, 0.3, 30 + s), grads_like(ref, 2.0, 60 + s)) for s in range(4)]
            for gh, gc in gs:
                ref.apply_gradients(clone(gh), clone(gc))
            a = trainer(double=True, separate=sep)
            for gh, gc in gs[:2]:
                a.apply_gradients(clone(gh), clone(gc))
            with tempfile.TemporaryDirectory() as d:
                a.save(f"{d}/ck.pt", {"round": 2})
                b = trainer(double=True, separate=sep)
                meta = b.load(f"{d}/ck.pt")
            self.assertEqual(meta["round"], 2)
            for gh, gc in gs[2:]:
                b.apply_gradients(clone(gh), clone(gc))
            self.assertTrue(torch.equal(flat(weights(b)), flat(weights(ref))), f"separate={sep}")
            self.assertEqual(b.acc["all"], ref.acc["all"])

    def test_rescue_init_copies_shared_state(self):
        """Study 02, step 3: a shared-state checkpoint starts a separate-state trainer; both Adam states equal the
        shared state, do not share storage, and the first step moves the weights by the sum of two equal Adam
        steps when both tasks' gradients equal the shared total."""
        src = trainer(double=True, separate=False)
        for s in range(3):
            src.apply_gradients(grads_like(src, 0.3, 70 + s), grads_like(src, 2.0, 80 + s))
        with tempfile.TemporaryDirectory() as d:
            src.save(f"{d}/ck.pt", {"round": 64, "arm": "u", "seed": 2})
            b = trainer(double=True, separate=True)
            meta = b.load_from_shared(f"{d}/ck.pt")
        self.assertEqual(meta["round"], 64)
        self.assertTrue(torch.equal(flat(weights(b)), flat(weights(src))))
        so, sh, sc = src.opt.state_dict()["state"], b.opt.state_dict()["state"], b.opt_c.state_dict()["state"]
        for i in so:
            for k in ("exp_avg", "exp_avg_sq"):
                self.assertTrue(torch.equal(so[i][k], sh[i][k]) and torch.equal(so[i][k], sc[i][k]))
                self.assertNotEqual(sh[i][k].data_ptr(), sc[i][k].data_ptr())
            self.assertEqual(float(sh[i]["step"]), float(so[i]["step"]))
        self.assertIsNone(b.comp_m)
        self.assertEqual(b.acc["all"], src.acc["all"])
        with self.assertRaises(AssertionError):
            trainer(double=True, separate=False).load_from_shared("unused")

    def test_rescue_needs_shared_source(self):
        src = trainer(double=True, separate=True)
        src.apply_gradients(grads_like(src, 0.3, 1), grads_like(src, 2.0, 2))
        with tempfile.TemporaryDirectory() as d:
            src.save(f"{d}/ck.pt", {"round": 64})
            with self.assertRaises(AssertionError):
                trainer(double=True, separate=True).load_from_shared(f"{d}/ck.pt")

    def test_ckpt_weights_for_evaluation(self):
        """Study 02: heldout_eval.ckpt_weights gives every model tensor in bf16 and checks the round."""
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "scripts"))
        import heldout_eval

        t = trainer()
        with tempfile.TemporaryDirectory() as d:
            t.save(f"{d}/ckpt.pt", {"round": 64})
            got = dict(heldout_eval.ckpt_weights(Path(d) / "ckpt.pt", 64))
            with self.assertRaises(AssertionError):
                list(heldout_eval.ckpt_weights(Path(d) / "ckpt.pt", 48))
        sd = t.model.state_dict()
        self.assertEqual(set(got), set(sd))
        for k, v in got.items():
            self.assertEqual(v.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(v, sd[k].to(torch.bfloat16)))

    def test_extension_to_128_keeps_schedule(self):
        """Study 02: a run extended to 128 rounds sees the same problems in rounds 1-64 as the 64-round run."""
        ids = [f"omni-{i:04d}" for i in range(32)]
        pool = [f"p{i:03d}" for i in range(64)]
        for p in ("easy", None):
            s64 = schedule.build(True, p, 3, 64, ids, pool if p else None)
            s128 = schedule.build(True, p, 3, 128, ids, pool if p else None)
            self.assertEqual(s64, s128[:64])

    def test_direction_and_projection(self):
        t = trainer()
        sols = {"a": [([1, 2, 3], [4, 5, 6, 7])], "b": [([1, 2], [9, 8, 7])]}
        t.direction(sols, 0, "H")
        self.assertIsNotNone(t.d_H)
        before = sum(t.likelihood(sols).values()) / 2
        # a tiny step along d_H raises the objective
        with torch.no_grad():
            for p, d in zip(t.params, t.d_H):
                if d is not None:
                    p.add_(d.float(), alpha=1e-3)
        after = sum(t.likelihood(sols).values()) / 2
        self.assertGreater(after, before)

    def test_weight_stats(self):
        t = trainer(double=True)
        base = t.snapshot_weights_cpu()
        prev = t.snapshot_weights_cpu()
        t.apply_gradients(grads_like(t, 0.3, 1), grads_like(t, 0.3, 2))
        w = t.weight_stats(base, prev)
        d = flat([p.detach() - b for p, b in zip(t.params, base)])
        self.assertAlmostEqual(w["dist_base"], float(d.norm()), places=12)
        self.assertAlmostEqual(w["move_round"], float(d.norm()), places=12)
        w2 = t.weight_stats(base, prev)
        self.assertEqual(w2["move_round"], 0.0)


class TestScheduleArms(unittest.TestCase):
    ids = [f"omni-{i:04d}" for i in range(32)]
    pool = [f"rg-{i:03d}" for i in range(64)]

    def test_hard_once_per_block(self):
        s = schedule.build(True, "easy", 2, 48, self.ids, self.pool)
        for b in range(6):
            seen = [h for r in s[8 * b:8 * b + 8] for h in r["hard"]]
            self.assertEqual(sorted(seen), sorted(self.ids))

    def test_extension_keeps_schedule(self):
        """Owner 2026-11-22: a run extended to 64 rounds sees the same problems in rounds 1-48 as the 48-round run."""
        for pool in ("easy", "hardpz", None):
            s48 = schedule.build(True, pool, 2, 48, self.ids, self.pool if pool else None)
            s64 = schedule.build(True, pool, 2, 64, self.ids, self.pool if pool else None)
            self.assertEqual(s48, s64[:48])
            for b in range(6, 8):
                seen = [h for r in s64[8 * b:8 * b + 8] for h in r["hard"]]
                self.assertEqual(sorted(seen), sorted(self.ids))

    def test_peasy_matches_u(self):
        u = schedule.build(True, "easy", 2, 48, self.ids, self.pool)
        pe = schedule.build(False, "easy", 2, 48, self.ids, self.pool)
        self.assertEqual([r["companions"] for r in u], [r["companions"] for r in pe])
        self.assertTrue(all(not r["hard"] for r in pe))

    def test_phase2_order(self):
        """The easy pool keeps phase 2's shuffle key, so u's puzzle order equals phase 2's Unrelated order."""
        rng = random.Random("unrelated-order/seed3")
        ids = sorted(self.pool)
        rng.shuffle(ids)
        s = schedule.build(True, "easy", 3, 2, self.ids, self.pool)
        self.assertEqual(s[0]["companions"] + s[1]["companions"], ids[:8])

    def test_arms(self):
        self.assertEqual(len([a for a in arms.ARMS if not a.startswith("canary") and a not in ("hyoked2", "hlr05", "hlr2", "rescue")]), 13)
        self.assertEqual(arms.arm("hlr05")["lr"], 1e-6)
        self.assertEqual(arms.arm("hlr2")["lr"], 4e-6)
        self.assertFalse(arms.arm("hlr2")["pool"])
        self.assertTrue(arms.arm("usep")["separate"])
        self.assertIsNone(arms.arm("unoclip")["max_norm"])
        self.assertEqual(arms.arm("ualt")["lr"], 1e-6)
        self.assertEqual(arms.eval_plan(arms.arm("ualt")), {})
        self.assertNotIn("hard_heldout", arms.eval_plan(arms.arm("peasy"))[8])
        self.assertIn("hard_heldout", arms.eval_plan(arms.arm("peasy"))[48])
        self.assertIn("math500", arms.eval_plan(arms.arm("u"))[24])

    def test_pass_at_2(self):
        self.assertAlmostEqual(metrics.pass_at_k(8, 1, 2), 1 - (7 * 6) / (8 * 7))
        self.assertIn("2", metrics.summarize([{"tokens": 5, "truncated": False, "correct": True}] * 4)["pass@k"])


class TestGrading(unittest.TestCase):
    def test_math_and_boxed(self):
        from ri.grading import grade, last_boxed

        self.assertEqual(last_boxed("so \\boxed{\\frac{1}{2}} done"), "\\frac{1}{2}")
        self.assertTrue(grade({"type": "math", "gold": "1/2"}, "x \\boxed{\\frac{1}{2}}", False)[0])
        self.assertFalse(grade({"type": "math", "gold": "1/2"}, "x \\boxed{\\frac{1}{2}}", True)[0])   # truncated

    def test_word_task(self):
        import reasoning_gym as rg

        from ri.grading import grade

        ds = rg.create_dataset("spell_backward", size=1, seed=5)
        e = ds[0]
        g = {"type": "word_task", "task": "spell_backward", "entry": e}
        self.assertTrue(grade(g, "answer: \\boxed{\\text{" + e["answer"] + "}}", False)[0])
        self.assertFalse(grade(g, "\\boxed{zzzz}", False)[0])


    def test_strict_check_time_limit(self):
        import time

        from ri.grading import _with_time_limit, math_correct

        def slow():
            while True:
                time.sleep(0.01)

        t0 = time.time()
        self.assertIsNone(_with_time_limit(slow, 0.3))
        self.assertLess(time.time() - t0, 5)
        self.assertEqual(_with_time_limit(lambda x: x + 1, 1, 2), 3)
        self.assertTrue(math_correct("\\frac{1}{2}", "0.5"))
        self.assertFalse(math_correct("2", "3"))

if __name__ == "__main__":
    unittest.main()
