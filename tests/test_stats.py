from finqadiag.stats import mcnemar_exact, paired_bootstrap_ci, paired_counts


def test_paired_counts():
    assert paired_counts([1, 1, 0, 0], [1, 0, 1, 0]) == (1, 1)


def test_mcnemar_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert abs(mcnemar_exact(0, 10) - 2 / 1024) < 1e-12
    assert abs(mcnemar_exact(11, 4) - 2 * 1941 / 32768) < 1e-12      # 2 * P(X<=4 | n=15)


def test_bootstrap_interval_brackets_the_difference_and_is_deterministic():
    a = [True] * 60 + [False] * 40
    b = [True] * 50 + [False] * 50
    d, lo, hi = paired_bootstrap_ci(a, b, n_boot=500, seed=1)
    assert abs(d - 0.10) < 1e-12 and lo < d < hi
    assert paired_bootstrap_ci(a, b, n_boot=500, seed=1) == (d, lo, hi)
