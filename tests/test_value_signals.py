"""Tests for value tracing with one trace per downstream signal (``ValueInputOptions.per_signal``).

A signal is one side of one head firing (its selected singular vectors) or the objective. Covers:
- narrowness: no value operator has more dimensions than its signal, at any depth;
- the operators, against an independent path-by-path propagation with the model's weights;
- the stored signal ``B (B^T B)^+ B^T o``: it is that projection, and gives the reader the same input as ``o``;
- causal meaning: the selected signals, removed from the source, remove the firing's output that S reads;
- the graph: labels, shares, flow conservation, MLP groups per signal, ``min_flow`` per signal, caps;
- pruning, probe tracing, small Gemma-2 / Llama / parallel models, graph utilities, a golden graph.
"""

import ast
from collections import defaultdict

import pytest
import torch

import accpp_tracer.circuit as C
from accpp_tracer import MLPExpansionOptions, Tracer, ValueInputOptions, edges_from_graph
from accpp_tracer.graphs import circuit_to_html, combine_prompt_graphs
from accpp_tracer.mlp_expand import is_mlp_node
from accpp_tracer.value import orthonormal_basis, sum_operators

from conftest import GOLDEN_DIR, build_idx_to_token
from golden_utils import assert_graph_matches
from test_mlp import REPORT_PROMPT, _run, tiny_gemma, tiny_llama, tiny_parallel  # noqa: F401 (fixtures)

torch.set_grad_enabled(False)

KW = dict(answer_token=" Mary", wrong_token=" John", prepend_bos=False, seeding="linear")


def _is_firing(n):
    return isinstance(n, tuple) and len(n) == 4 and isinstance(n[1], int)


def _v_edges(G):
    return [(u, v, d) for u, v, d in G.edges(data=True) if d.get("type") == "v"]


def _with_expander(fn):
    """Run a trace and return (graph, its MLPExpander)."""
    cap, orig = {}, C.Tracer._maybe_expand_mlps

    def wrapped(self, *a, **k):
        out = orig(self, *a, **k)
        cap["X"] = out[1]
        return out
    C.Tracer._maybe_expand_mlps = wrapped
    try:
        return fn(), cap["X"]
    finally:
        C.Tracer._maybe_expand_mlps = orig


@pytest.fixture(scope="module")
def plain(gpt2_tracer):
    return _with_expander(lambda: gpt2_tracer.trace(REPORT_PROMPT, **KW, mlp_expansion=False, prune=False))


@pytest.fixture(scope="module")
def full(gpt2_tracer):
    return _with_expander(lambda: gpt2_tracer.trace(REPORT_PROMPT, **KW, prune=False))


def _output(X, u, p):
    """Clean output of graph node u at position p (raw residual)."""
    m, c, l, kind = X.model, X.cache, u[0], u[1]
    if isinstance(kind, int):
        s = X.token_to_idx[u[3]]
        return c[f"blocks.{l}.attn.hook_pattern"][0, kind, p, s] * (c[f"blocks.{l}.attn.hook_v"][0, s, kind] @ m.W_O[l, kind])
    return {"MLP": lambda: c[f"blocks.{l}.hook_mlp_out"][0, p], "Embedding": lambda: c["blocks.0.hook_resid_pre"][0, p],
            "AH bias": lambda: m.blocks[l].attn.b_O}[kind]()


def test_sum_operators():
    a, b = torch.randn(6, 2), torch.randn(6, 2)
    coords, W = sum_operators([([5, 1], a), ([1, 7], b)])
    assert coords == [1, 5, 7]
    assert torch.allclose(W, torch.stack([a[:, 1] + b[:, 0], a[:, 0], b[:, 1]], dim=1))
    Q = orthonormal_basis(1e-12 * W)                      # scale-free
    assert Q.shape == (6, 3) and torch.allclose(Q.T @ Q, torch.eye(3), atol=1e-5)


@pytest.mark.parametrize("which", ["plain", "full"])
def test_narrow(request, which):
    """Value signals keep the dimension of the signal they serve; readers stacked would not."""
    G, X = request.getfixturevalue(which)
    svs = defaultdict(set)
    for u, v, d in G.edges(data=True):
        if d.get("type") in ("d", "s") and d.get("svs_used"):
            svs[(d["type"],) + tuple(v)] |= set(ast.literal_eval(d["svs_used"]))
    n = 0
    for v in {v for _, v, _ in _v_edges(G)}:
        for rec in G.nodes[v]["value_trace"]["signals"]:
            S = rec["signal"]
            coords, W = X._value_ops[v, S]
            assert rec["rank"] <= len(coords) == W.shape[1]
            assert coords == [0] if S[0] == "root" else set(coords) <= svs[S]
            n += 1
    assert n == G.graph["value_inputs"]["signals_value_traced"] > G.graph["value_inputs"]["firings_value_traced"]


def test_operators_path_by_path(plain, gpt2_model):
    """B_S of every firing against the sum over value paths to S, propagated with the model's weights."""
    G, X = plain
    m, c, pos = gpt2_model, X.cache, X.token_to_idx
    g = torch.Generator().manual_seed(0)

    def reads(node, S, x):
        """What S receives from a residual vector x written by ``node`` (its destination), over all value paths."""
        out = defaultdict(float)
        for _, v, d in G.out_edges(node, data=True):
            t = d.get("type")
            if t == "v" and d["for_signal"] == S:
                l, h, dp, sp = v[0], v[1], pos[v[2]], pos[v[3]]
                z = (x - x.mean()) / c[f"blocks.{l}.ln1.hook_scale"][0, sp]
                for k, r in reads(v, S, c[f"blocks.{l}.attn.hook_pattern"][0, h, dp, sp] * (z @ m.W_V[l, h] @ m.W_O[l, h])).items():
                    out[k] += r
            elif t in ("d", "s") and (t,) + tuple(v) == S:
                l, h = v[0], v[1]
                z = (x - x.mean()) / c[f"blocks.{l}.ln1.hook_scale"][0, pos[node[2]]]
                for k in ast.literal_eval(d["svs_used"]):
                    out[k] += float(z @ (X.tr.U[l, h][:, k] if t == "d" else X.tr.VT[l, h][k]))
            elif v in X.root_readers and S == ("root",) + tuple(v):
                out[0] += float(X.root_readers[v].float() @ x)
        return out

    checked = multi = 0
    for v in {v for _, v, _ in _v_edges(G)}:
        l, h, dp, sp = v[0], v[1], pos[v[2]], pos[v[3]]
        for rec in G.nodes[v]["value_trace"]["signals"]:
            S = rec["signal"]
            coords, W = X._value_ops[v, S]
            x = torch.randn(m.cfg.d_model, generator=g)
            z = (x - x.mean()) / c[f"blocks.{l}.ln1.hook_scale"][0, sp]
            r = reads(v, S, c[f"blocks.{l}.attn.hook_pattern"][0, h, dp, sp] * (z @ m.W_V[l, h] @ m.W_O[l, h]))
            want = torch.tensor([r.get(k, 0.0) for k in coords])
            assert torch.allclose(W.T @ x, want, atol=1e-4 * want.norm().item() + 1e-7), (v, S)
            checked += 1
            multi += sum(1 for *_, d in G.out_edges(v, data=True) if d.get("for_signal") == S) > 1
    assert checked > 5


def test_stored_signal(full):
    """signal = B (B^T B)^+ B^T o, and S receives the same from it as from the whole output o."""
    G, X = full
    ev = _v_edges(G)
    assert ev
    for u, v, d in ev:
        B = X.value_edge_operator(v, d).double()
        o = _output(X, u, X.token_to_idx[v[3]]).double()
        want = B @ torch.linalg.pinv(B.T @ B, rcond=1e-12, hermitian=True) @ (B.T @ o)
        assert d["signal_flavor"] == "raw" and (d["signal"] - want).norm() < 1e-4 * o.norm()
        assert (B.T @ d["signal"].double() - B.T @ o).norm() < 1e-4 * B.norm() * o.norm()


def test_removal_is_causal(plain, gpt2_model):
    """Remove the selected signals of (firing, S) from the source residual and run the real OV (norm scale
    frozen): what S reads of the firing's input-dependent output drops to the reported R_value."""
    G, X = plain
    m, c, pos = gpt2_model, X.cache, X.token_to_idx
    n = 0
    for v in {v for _, v, _ in _v_edges(G)}:
        l, h, dp, sp = v[0], v[1], pos[v[2]], pos[v[3]]
        ops, _ = X._signal_readers(v, dp)
        for rec in G.nodes[v]["value_trace"]["signals"]:
            S = rec["signal"]
            sigs = [d["signal"] for *_, d in G.in_edges(v, data=True) if d.get("for_signal") == S]
            assert len(sigs) == rec["n_selected"]

            def ov(x):
                z = (x - x.mean()) / c[f"blocks.{l}.ln1.hook_scale"][0, sp]
                return c[f"blocks.{l}.attn.hook_pattern"][0, h, dp, sp] * (z @ m.W_V[l, h] @ m.W_O[l, h])
            x = c[f"blocks.{l}.hook_resid_pre"][0, sp]
            clean, cut = ops[S][1].T @ ov(x), ops[S][1].T @ ov(x - sum(sigs))
            assert abs(cut.norm() / clean.norm() - rec["R_value"]) < 1e-3, (v, S)
            n += 1
    assert n


@pytest.mark.parametrize("which", ["plain", "full"])
def test_graph(request, which):
    G, X = request.getfixturevalue(which)
    fl = G.graph["flow"]
    assert abs(sum(fl["terminal_flow"].values()) - fl["n_roots"]) < 1e-6
    by = defaultdict(list)
    for u, v, d in _v_edges(G):
        assert u[2] == v[3] and _is_firing(v)
        by[v, d["for_signal"]].append(d)
    for (v, S), ds in by.items():
        rec = next(r for r in G.nodes[v]["value_trace"]["signals"] if r["signal"] == S)
        assert len(ds) == rec["n_selected"] - rec["n_unmapped"]
        if not rec["n_unmapped"]:
            assert abs(sum(d["weight"] for d in ds) - 1) <= rec["R_value"] + 1e-4
        # S is a real read of the graph: a traced firing's side, or the objective
        assert tuple(S[1:]) in G
    if which == "full":
        groups = [n for n in G.nodes if is_mlp_node(n) and len(n[4]) == 2]
        assert groups
        for n in groups:
            assert n[4][1][0] == "v" and G.nodes[n].get("for_signal", n[4][0]) == n[4][0]


def test_flow_threshold_per_signal(gpt2_tracer):
    phi = 1e-2
    G = gpt2_tracer.trace(REPORT_PROMPT, **KW, mlp_expansion=MLPExpansionOptions(min_flow=phi), prune=False)
    recs = [r for *_, d in G.nodes(data=True) for r in d.get("value_trace", {}).get("signals", [])]
    assert recs and all(r["flow"] >= phi - 1e-12 for r in recs)
    for _, d in G.nodes(data=True):
        rs = d.get("value_trace", {}).get("signals")
        if rs:
            assert sum(r["flow"] for r in rs) <= d["flow"] + 1e-9


def test_caps(gpt2_tracer):
    with pytest.warns(UserWarning, match="max_traces=3"):
        G = gpt2_tracer.trace(REPORT_PROMPT, **KW, mlp_expansion=False, prune=False,
                              value_inputs=ValueInputOptions(max_traces=3))
    assert G.graph["value_inputs"]["signals_value_traced"] == 3
    G1 = gpt2_tracer.trace(REPORT_PROMPT, **KW, mlp_expansion=False, prune=False,
                           value_inputs=ValueInputOptions(recurse=False, k_max=2))
    n = defaultdict(int)
    for _, v, d in _v_edges(G1):
        assert d["child_decision"] == "not traced"
        n[v, d["for_signal"]] += 1
    assert max(n.values()) <= 2


def test_prune(gpt2_tracer):
    G = gpt2_tracer.trace(REPORT_PROMPT, **KW)
    p = G.graph["prune"]
    assert p["checks"]["whole_trace"] < 1e-2 and p["edges_by_reader"]["v"] > 0
    assert not any(k.startswith("v:") for k in p["edges_skipped"])


@pytest.mark.parametrize("fixture", ["tiny_gemma", "tiny_llama", "tiny_parallel"])
def test_synthetic(request, fixture):
    m = request.getfixturevalue(fixture)
    tracer = Tracer(m, device="cpu")
    tokens, logits, cache = _run(m)
    end = tokens.shape[1] - 1
    idx = {i: f"t{i}" for i in range(end + 1)}
    direction = m.W_U[:, int(logits[0, end].argmax())].detach()
    for mx in (None, MLPExpansionOptions(expand_mlp0=True, min_flow=None)):
        G = tracer.trace_from_cache(cache, direction, end, idx, ("Logit direction", f"t{end}"),
                                    attn_weight_thresh=0.05, mlp_expansion=mx, prune=False)
        fl = G.graph["flow"]
        assert abs(sum(fl["terminal_flow"].values()) - fl["n_roots"]) < 1e-6
        assert _v_edges(G)


def test_probe(gpt2_model, gpt2_tracer):
    tokens = gpt2_model.to_tokens(REPORT_PROMPT, prepend_bos=False)
    _, cache = gpt2_model.run_with_cache(tokens)
    end, idx = tokens.shape[1] - 1, build_idx_to_token(gpt2_model, tokens)
    d = gpt2_model.W_U[:, gpt2_model.to_single_token(" Mary")] - gpt2_model.W_U[:, gpt2_model.to_single_token(" John")]
    G = gpt2_tracer.trace_from_probe(cache, d.detach(), 9, end, idx, ("Probe", idx[end]), prune=False)
    assert any(e["for_signal"][0] == "root" for *_, e in _v_edges(G))


def test_utilities(gpt2_model, full, plain, tmp_path):
    tokens = gpt2_model.to_tokens(REPORT_PROMPT, prepend_bos=False)
    tok2idx = {v: k for k, v in build_idx_to_token(gpt2_model, tokens).items()}
    assert edges_from_graph(full[0], tok2idx, gpt2_model.cfg.n_heads)
    assert '"for": "' in circuit_to_html(full[0], list(tok2idx), 12, tmp_path / "c.html").read_text()
    G = plain[0]
    Gc = combine_prompt_graphs([G, G])
    assert len(_v_edges(Gc)) == len(_v_edges(G))            # edges of different signals are not merged


def test_golden(plain, update_golden):
    G = plain[0].copy()
    for *_, d in G.edges(data=True):                        # the golden format tells parallel edges apart by svs_used
        if d.get("for_signal"):
            d["svs_used"] = repr(d["for_signal"])
    assert_graph_matches(G, GOLDEN_DIR / "graph_gpt2_linear_value_signals.json", update_golden)
