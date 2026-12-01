"""Tests for lookup_runs.py --price.

    python3 tools/spec/test_lookup_runs.py   (or python3 -m pytest tools/spec)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lookup_runs as lr  # noqa: E402

# Flat costs: plain 10 ms, 16 / 32 / 64 rows 20 / 30 / 50 ms, no replay. An MTP iteration is 10 x 1.48, a confirmed
# entry adds 10 x 0.26 for the head's two drafts.
FLAT = {'keys': [0, 1000], '1': [10, 10], '16': [20, 20], '32': [30, 30], '64': [50, 50], 'replay': 0.0}
PROMPT = list(range(300))


def test_copy_walks_each_ladder():
    # out copies the prompt from 50 on. Pending 50 matches nothing (no candidate): one MTP iteration (51..54); then the
    # candidate 55.. agrees with the head and enters hot.
    out = PROMPT[50:170]
    mtp, confirm = 10 * 1.48, 10 * 0.26
    # 16 only: eight 16-row verifies (16 ids each, the last one cut at the end).
    ms, ids, n = lr.price(PROMPT, out, FLAT, 16, 'earn')
    assert ids == 119 and n[16] == 8 and n['mtp'] == 1 and n['confirmed'] == 1
    assert abs(ms - (mtp + confirm + 8 * 20)) < 1e-9
    # earn: 16, 32, 64 kept whole, then 64 again.
    ms, _, n = lr.price(PROMPT, out, FLAT, 64, 'earn')
    assert (n[16], n[32], n[64]) == (1, 1, 2)
    assert abs(ms - (mtp + confirm + 20 + 30 + 2 * 50)) < 1e-9
    # jump: the source holds > 63 more ids, so 64 rows right after the first 16-row verify kept whole.
    ms, _, n = lr.price(PROMPT, out, FLAT, 64, 'jump')
    assert (n[16], n[32], n[64]) == (1, 0, 2)
    assert abs(ms - (mtp + confirm + 20 + 2 * 50)) < 1e-9


def test_no_copy_is_mtp_alone():
    out = list(range(5000, 5041))   # 40 ids after the first, none in the context: ten MTP iterations everywhere
    for _, maxw, ladder in lr.LADDERS:
        ms, ids, n = lr.price(PROMPT, out, FLAT, maxw, ladder)
        assert ids == 40 and dict(n) == {'mtp': 10}
        assert abs(ms - 10 * 10 * 1.48) < 1e-9


def test_store_view_answers_as_the_reference_query():
    if lr.np is None:
        return
    import random
    import session_store as ss
    rng = random.Random(3)
    docs = [[rng.randrange(6) for _ in range(rng.randrange(20, 80))] for _ in range(12)]
    for k in (4, 8):
        blob, _ = ss.build(docs, 'a' * 16, k)
        path = os.path.join(os.environ.get('TMPDIR', '/tmp'), f'lr_test_store_{os.getpid()}.ngs')
        with open(path, 'wb') as f:
            f.write(blob)
        try:
            ref = ss.load_store(path)
            view = lr.StoreView.from_file(path)
        finally:
            os.remove(path)
        for _ in range(300):
            tail = [rng.randrange(6) for _ in range(rng.randrange(1, 70))]
            a, b = ss.query(ref, tail), view.answer(tail)
            assert (a is None) == (b is None)
            if a:
                assert a['match'] == b['match'] and a['continuation'] == b['cont']


def test_store_is_the_second_source():
    if lr.np is None:
        return
    # the request holds nothing to copy; the store holds a 60-id text. The first iteration has no answer yet
    # (queried one step late), then the confirmed entry on the store's continuation follows it.
    text = list(range(1000, 1060))
    prompt = list(range(300))
    out = text[:40]
    view = lr.StoreView([list(range(500, 530)), text], 8)
    ms0, _, n0 = lr.price(prompt, out, FLAT, 64, 'earn')
    ms1, _, n1 = lr.price(prompt, out, FLAT, 64, 'earn', store=view)
    assert n0['kept_prompt'] == 0 and n0['kept_store'] == 0 and ms0 == 10 * 10 * 1.48
    assert n1['store_entry'] == 1 and n1['kept_store'] > 20 and ms1 < 0.7 * ms0
    # a store with another text answers nothing: the walk is the one without it
    other = lr.StoreView([list(range(2000, 2060))], 8)
    ms2, _, n2 = lr.price(prompt, out, FLAT, 64, 'earn', store=other)
    assert ms2 == ms0 and n2['store_cand'] == 0
    # a shared prompt index gives the same walk, again and again
    ix = lr.Index()
    for x in prompt:
        ix.append(x)
    for _ in range(2):
        assert lr.price(prompt, out, FLAT, 64, 'earn', store=view, ix=ix)[0] == ms1
    assert len(ix.s) == len(prompt)
    # the head's confirmation at probability 0 never enters
    _, _, n3 = lr.price(prompt, out, FLAT, 64, 'earn', store=view, head=0.0)
    assert n3['store_entry'] == 0 and n3['store_miss'] > 0


if __name__ == '__main__':
    test_copy_walks_each_ladder()
    test_no_copy_is_mtp_alone()
    test_store_view_answers_as_the_reference_query()
    test_store_is_the_second_source()
    print('ok')
