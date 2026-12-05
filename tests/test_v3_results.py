"""Helpers of analysis.v3_results: SC share, Spearman + resample CI, TOST, record cost, best-peer cross-fit, bins."""
import numpy as np

from analysis import v3_results as V


def test_share_on_valid_samples_and_prefix():
    s = ["a", "b", None, "a", "a"]
    assert V.share_on(s, "a") == 0.75            # 3 of 4 valid
    assert V.share_on(s, "a", 1) == 1.0
    assert V.share_on(s, "b", 3) == 0.5          # first 3: a, b, None -> 1 of 2 valid
    assert np.isnan(V.share_on([None, None], "a"))
    assert np.isnan(V.share_on(s, None))
    assert np.isnan(V.share_on(None, "a"))


def test_spearman_and_resample_ci():
    x = np.arange(10)
    assert np.isclose(V.spearman(x, x ** 2), 1.0)
    assert np.isclose(V.spearman(x, -x), -1.0)
    assert np.isnan(V.spearman([1, 1, 1], [1, 2, 3]))
    r, lo, hi = V.spearman_resample_ci(x, x + 0.0, nb=200)
    assert np.isclose(r, 1.0) and lo <= r + 1e-12 and np.isclose(hi, 1.0)


def test_tost_margin():
    assert V.tost(-0.01, 0.019)
    assert not V.tost(-0.01, 0.021)
    assert not V.tost(-0.02, 0.0)


def test_record_cost_batch_discount():
    u = {"input_tokens": 1_000_000, "output_tokens": 0}
    lst, act = V.record_cost("gpt-4.1", u, "openai-batch")
    assert np.isclose(lst, 2.0) and np.isclose(act, 1.0)
    lst, act = V.record_cost("gpt-4.1", u, None)
    assert np.isclose(act, 2.0)
    # judge-by record: by_model split, only the Claude part is discounted under anthropic-batch; DeepInfra never
    u2 = {"by_model": {"claude-sonnet-5-5": {"input_tokens": 1_000_000, "output_tokens": 0},
                       "deepinfra/deepseek-ai/DeepSeek-V3.2": {"input_tokens": 1_000_000, "output_tokens": 0}}}
    lst, act = V.record_cost("gpt-4.1", u2, "anthropic-batch")
    assert np.isclose(lst, 2.0 + 0.26) and np.isclose(act, 1.0 + 0.26)
    assert all(np.isnan(V.record_cost("unknown-model", u, None)))


def test_provider_and_bins():
    assert V.provider_of("deepinfra/Qwen/Qwen3-30B-A3B") == "DeepInfra"
    assert V.provider_of("claude-opus-5-5") == "Anthropic" and V.provider_of("gpt-4.1") == "OpenAI"
    assert V.bin5(0.5) == "0-1" and V.bin5(1.0) == "1-2" and V.bin5(2.0) == "2-5" and V.bin5(4.99) == "2-5"
    assert V.bin5(5.0) == "5-10" and V.bin5(10.0) == ">10"


def test_best_peer_oof_picks_informative_eligible_peer():
    rng = np.random.default_rng(0)
    n = 400
    yA = rng.random(n) < 0.8
    cA = np.full(n, 0.9)
    good = np.where(yA, 0.95, 0.05)           # peer that knows when A is right
    noise = rng.random(n)
    peers = {"good": (good, yA.astype(float)), "noise": (noise, yA.astype(float))}
    sc, chosen = V.best_peer_oof(cA, yA, peers)
    assert chosen == ["good", "good"] and np.isfinite(sc).all()
    # a much weaker peer is not eligible even if informative
    weak = {"good": (good, (rng.random(n) < 0.5).astype(float))}
    sc2, ch2 = V.best_peer_oof(cA, yA, weak)
    assert ch2 == [None, None] and np.isnan(sc2).all()
    # two-sided window excludes a much stronger peer; allowed set filters by name
    strong = {"good": (good, np.ones(n))}
    assert V.best_peer_oof(cA, yA, strong)[1] == ["good", "good"]
    assert V.best_peer_oof(cA, yA, strong, two_sided=True)[1] == [None, None]
    assert V.best_peer_oof(cA, yA, peers, allowed={"noise"})[1] == ["noise", "noise"]
