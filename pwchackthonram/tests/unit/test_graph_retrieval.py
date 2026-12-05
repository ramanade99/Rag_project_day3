from hcgrag.index.hybrid import intent_relations, retrieve, rrf_fuse


def test_traverse_respects_hops_and_topk(rt):
    g = rt.index("hospital_A").graph
    e1, s1 = g.traverse(["RXNORM:1364430"], 1, 15)
    e2, s2 = g.traverse(["RXNORM:1364430"], 2, 15)
    assert s2["unique_raw_edges"] > s1["unique_raw_edges"]
    e3, s3 = g.traverse(["RXNORM:1364430"], 3, 3)
    assert len(e3) <= 3 and s3["raw_edges"] >= len(e3)


def test_multi_hop_path_between_seeds(rt):
    g = rt.index("hospital_A").graph
    paths = g.paths_between(["RXNORM:1545653", "ICD10:N18.3"], 2)
    assert any(len(p) == 2 for p in paths)


def test_rrf_math():
    s = rrf_fuse([["a", "b"], ["b", "a"]], k=60)
    assert abs(s["a"] - (1 / 61 + 1 / 62)) < 1e-12 and s["a"] == s["b"]


def test_intent_detection():
    assert "REQUIRES_PRIOR_AUTH" in intent_relations("does it need prior authorization")
    assert "REQUIRES_DOSE_ADJUSTMENT_IN" in intent_relations("renal dosing in CKD")


def test_retrieve_finds_chain_and_edge_ids_stable(rt):
    idx = rt.index("hospital_A")
    sub = retrieve(idx, "Is step therapy waived for Jardiance in CKD stage 3?", rt.resolver, rt.embedder,
                   max_hops=2, top_k_edges=15, rrf_k=60)
    ids = {e["edge_id"] for e in sub["edges"]}
    assert "E:POLICY:PA-205|WAIVES_STEP_THERAPY_FOR|ICD10:N18.3" in ids
    assert sub["stats"]["kept_edges"] <= sub["stats"]["raw_edges"] + len(sub["path_edge_ids"])


def test_tenant_isolation_in_index(rt):
    a, b = rt.index("hospital_A").graph, rt.index("hospital_B").graph
    assert "E:RXNORM:1545653|REQUIRES_PRIOR_AUTH|POLICY:PA-205" in a.edges and "E:RXNORM:1545653|REQUIRES_PRIOR_AUTH|POLICY:PA-905" not in a.edges
    assert "E:RXNORM:1545653|REQUIRES_PRIOR_AUTH|POLICY:PA-905" in b.edges and "E:RXNORM:1545653|REQUIRES_PRIOR_AUTH|POLICY:PA-205" not in b.edges


def test_snapshot_roundtrip(rt):
    from hcgrag.index.knowledge_index import TenantIndex
    idx = rt.index("hospital_A")
    snap, vecs = idx.to_snapshot()
    idx2 = TenantIndex.from_snapshot(snap, vecs)
    assert set(idx2.graph.edges) == set(idx.graph.edges) and idx2.version == idx.version
