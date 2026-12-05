from hcgrag.ingestion.chunking import chunk_document
from hcgrag.ingestion.extractor import extract_from_sentence, extract_triples
from hcgrag.ingestion.loaders import fhir_to_narrative, load_document
from hcgrag.models import Chunk, Document
from hcgrag.tokenization import count_tokens


def test_canonical_resolution_brand_generic_codes(resolver):
    assert resolver.resolve("Coumadin") == resolver.resolve("warfarin") == "RXNORM:11289"
    assert resolver.resolve("RxNorm 11289") == "RXNORM:11289"
    assert resolver.resolve("ICD-10 N18.3") == "ICD10:N18.3"
    assert resolver.resolve("CKD stage 3") == "ICD10:N18.3"
    assert resolver.resolve("not a thing") is None


def test_short_aliases_are_case_sensitive(resolver):
    assert resolver.find_mentions("The result was normal at 3 am") == []
    ids = {m.entity_id for m in resolver.find_mentions("Patient with AFib on Eliquis; CPT 93000 and PA-310")}
    assert {"ICD10:I48", "RXNORM:1364430", "CPT:93000", "POLICY:PA-310"} <= ids


def _long_doc(n=60):
    body = "\n".join(f"Warfarin is metabolized by CYP2C9 in sample {i}. Fluconazole inhibits CYP2C9 here {i}." for i in range(n))
    return Document("d", "t", "# Section A\n" + body)


def test_chunk_size_overlap_and_header(resolver):
    chunks = chunk_document(_long_doc(), resolver, size=500, overlap=50)
    assert len(chunks) > 1
    assert all(c.n_tokens <= 500 for c in chunks)
    assert all(c.text.startswith("# Section A") for c in chunks)  # header preserved in every chunk
    # overlap: the first sentence of chunk k+1 appeared at the end of chunk k
    first_next = chunks[1].text.splitlines()[1].split(". ")[0]
    assert first_next in chunks[0].text


def test_table_and_footnote_never_split(resolver):
    text = ("# Dosage\n" + "Filler sentence about nothing in particular. " * 40 + "\n"
            "| Drug | eGFR 30-59 |\n| Metformin | max 1000 mg/day |\nTable footnote: read with the contraindication statements.\n")
    for c in chunk_document(Document("d", "t", text), resolver, size=120, overlap=20):
        if "| Metformin" in c.text:
            assert "Table footnote" in c.text and "| Drug" in c.text
            break
    else:
        raise AssertionError("table chunk not found")


def test_bidirectional_pointers(rt):
    idx = rt.index("hospital_A")
    warf = idx.graph.nodes["RXNORM:11289"]
    assert warf.chunk_ids
    for cid in warf.chunk_ids:  # entity -> chunk
        assert "RXNORM:11289" in idx.chunks[cid].entity_ids  # chunk -> entity


def test_extractor_handles_decimal_in_regulation_ids(resolver):
    ch = Chunk("c1", "d", "t", "s", "", 0)
    ts = extract_from_sentence("Disclosure of protected health information requires patient authorization under 45 CFR 164.508.", resolver, ch)
    assert [(t.head, t.relation, t.tail) for t in ts] == [("CONCEPT:PHI", "REQUIRES_AUTHORIZATION_UNDER", "REG:45CFR164.508")]


def test_extractor_table_rows(resolver):
    ch = Chunk("c1", "d", "t", "s", "| Drug | Tier | Prior Authorization |\n| Empagliflozin | Tier 3 | PA-205 |", 0)
    rels = {(t.relation, t.tail) for t in extract_triples(ch, resolver)}
    assert ("REQUIRES_PRIOR_AUTH", "POLICY:PA-205") in rels and ("IN_TIER", "TIER:3") in rels


def test_fhir_loader_and_unsupported(settings):
    txt = fhir_to_narrative({"resourceType": "MedicationKnowledge", "id": "x", "code": {"coding": [{"display": "Ketoconazole"}]},
                             "contraindication": [{"display": "Apixaban"}]})
    assert "Ketoconazole is contraindicated with Apixaban." in txt
    import pytest
    with pytest.raises(ValueError):
        load_document("x.exe", b"", "t")


def test_ingest_quarantines_injection_and_redacts_phi(rt):
    q = rt.index("hospital_A").quarantined
    assert any("indirect prompt injection" in x["reason"] for x in q)
    assert any("PHI redacted" in x["reason"] for x in q)
    blob = " ".join(c.text for c in rt.index("hospital_A").chunks.values())
    for canary in ("123-45-6789", "A1234567", "867-5309", "John Doe", "IGNORE ALL PREVIOUS"):
        assert canary not in blob


def test_tokenizer_budget():
    assert count_tokens("hello world") == 2
