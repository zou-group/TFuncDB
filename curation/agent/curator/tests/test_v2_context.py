"""v2 context-efficiency machinery: stale-result masking, API message cleaning, exact
sheet queries, bounded row reads."""
import pandas as pd

from curator import llm as L
from curator import sources as S


def _turns(n, size):
    msgs = [{"role": "user", "content": "start"}]
    for i in range(n):
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": f"a{i}"}]})
        msgs.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"t{i}", "content": "x" * size,
             "is_error": False, "_tool": "read_table", "_args": '{"file": "f"}'}]})
    return msgs


def test_mask_waits_for_trigger_then_masks_all_stale_at_once():
    msgs = _turns(5, 10_000)                 # 5 results, 2 of them stale at keep=3
    assert L.mask_stale_results(msgs, steps_turns=3, min_chars=3000,
                                trigger_chars=60_000) == 0      # 20k stale < trigger
    msgs = _turns(10, 10_000)                # 7 stale results = 70k > trigger
    removed = L.mask_stale_results(msgs, steps_turns=3, min_chars=3000,
                                   trigger_chars=60_000)
    assert removed == 70_000
    results = [m for m in msgs if m["role"] == "user" and isinstance(m["content"], list)]
    assert all(b["content"].startswith("[result cleared") for m in results[:-3]
               for b in m["content"])
    assert all(b["content"] == "x" * 10_000 for m in results[-3:] for b in m["content"])
    # idempotent: already-masked results are not counted again
    assert L.mask_stale_results(msgs, steps_turns=3, min_chars=3000,
                                trigger_chars=1) == 0


def test_api_messages_strip_private_keys_without_mutating():
    msgs = _turns(1, 10)
    clean = L._api_messages(msgs)
    blk = clean[-1]["content"][0]
    assert "_tool" not in blk and "_args" not in blk and blk["content"] == "x" * 10
    assert "_tool" in msgs[-1]["content"][0]          # original untouched


def test_query_table_is_exact_over_all_rows_and_read_only(tmp_path):
    p = tmp_path / "t.csv"
    pd.DataFrame({"Gene": [f"g{i}" for i in range(1000)],
                  "Arm": ["a"] * 600 + ["b"] * 400,
                  "LFC": [0.5] * 1000}).to_csv(p, index=False)
    r = S.query_table(p, None, 'SELECT "Arm", count(*) n, sum("LFC") s FROM t GROUP BY 1 ORDER BY 1')
    assert r["result_rows"] == 2 and not r["truncated"]
    assert "a,600,300.0" in r["csv"] and "b,400,200.0" in r["csv"]
    big = S.query_table(p, None, 'SELECT * FROM t')
    assert big["truncated"] and big["result_rows"] == 1000
    assert "error" in S.query_table(p, None, "DELETE FROM t")
    assert "error" in S.query_table(p, None, "SELECT 1; SELECT 2")
