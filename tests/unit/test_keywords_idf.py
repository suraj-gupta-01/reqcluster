from reqcluster.ml.keywords import compute_ctfidf


def test_term_shared_by_all_clusters_never_ranks_first():
    groups = {
        0: ["test test test brake caliper"],
        1: ["test test test battery voltage"],
        2: ["test test test radar antenna"],
    }
    for kws in compute_ctfidf(groups, top_n=3).values():
        assert kws[0] != "test"
