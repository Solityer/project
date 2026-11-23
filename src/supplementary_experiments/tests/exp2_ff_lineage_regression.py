#!/usr/bin/env python3
"""Small algebraic and structural regression for the Exp2 FF lane-binding fix."""

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "protocol" / "exp2.cpp"
MODULUS = 101


def fold(values: list[int], xi: int) -> int:
    result = 0
    power = 1
    for value in values:
        result = (result + power * value) % MODULUS
        power = (power * xi) % MODULUS
    return result


def main() -> int:
    # For a known xi, this is the concrete v0 += 1, v1 -= xi^-1 attack:
    # the eight-lane vector changes while its folded value remains constant.
    xi = 7
    inverse = pow(xi, -1, MODULUS)
    original = [3, 5, 8, 13, 21, 34, 55, 89]
    changed = original.copy()
    changed[0] = (changed[0] + 1) % MODULUS
    changed[1] = (changed[1] - inverse) % MODULUS
    assert changed != original
    assert fold(changed, xi) == fold(original, xi)

    source = SOURCE.read_text(encoding="utf-8")
    assert "for (const auto &pair : source_pairs())" in source
    assert "source_pairs()" in source and "out.reserve(kSourceColumns)" in source
    prove_start = source.index("void prove_exp2(")
    prove_body = source[prove_start:source.index("bool verify_exp2(", prove_start)]
    assert prove_body.index("commit_all_sources(context)") < prove_body.index("width_fold_xi")
    assert 'derive_linear_commitment(context, "ff/H_star_node", node_terms)' in prove_body
    assert 'derive_linear_commitment(context, "ff/H_star_edge", edge_terms)' in prove_body

    verify_start = source.index("bool verify_exp2(")
    verify_body = source[verify_start:source.index("std::vector<std::string> exp2_commitment_labels", verify_start)]
    assert 'verify_fold_point(context.proof, "ff/H_star_node", node_terms)' in verify_body
    assert 'verify_fold_point(context.proof, "ff/H_star_edge", edge_terms)' in verify_body
    assert "profile.source_commitment_count = 18" in source
    assert "profile.edge_feature_witnesses_per_edge = kFeatureWidth" in source
    assert "2 * (kFeatureWidth - 1)" in source
    print("EXP2_FF_ALGEBRA_REGRESSION_OK old_fold_collision_demonstrated new_node_edge_lineage_present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
