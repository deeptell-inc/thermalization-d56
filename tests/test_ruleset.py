"""Quick checks of the two rule tables (needs data/urtm10-8.txt, see README).   pytest"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import ruleset as ct


@pytest.mark.parametrize('turns, rules, dim', [(False, 373, 54), (True, 397, 56)])
def test_table(turns, rules, dim):
    R, E, D, _ = ct.build(turns=turns)
    symbols = {x for _, x in R} | {y for _, y in R.values()}
    assert len(R) == rules and len(E) + len(symbols) == dim and len(symbols) == 16
    assert len(set(R.values())) == len(R)                      # distinct outputs: the rules form a partial isometry
    assert not any(q == 'q0' for q, _ in R.values())           # the start state is never an output
    assert all((E[q] == 'L') == (D[q] == 'R') for q in E)      # every state reads on the side opposite to its entry
