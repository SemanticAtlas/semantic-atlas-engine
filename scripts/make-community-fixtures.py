#!/usr/bin/env python3
"""Regenerates the community-detection test fixtures of crates/engine/tests/fixtures.

- communities-reference.json: Zachary's karate club (edges, weights, factions) and reference values
  computed by networkx (modularity, conductance) and scikit-learn (ARI, AMI), plus CPM qualities
  computed by hand from the definition (a double sum over every ordered pair of nodes).
- lfr-*.txt.gz: LFR benchmark graphs from networkx.generators.community.LFR_benchmark_graph, with
  their ground truth. Format, after gunzip: comment lines starting with '#' (generator parameters
  and measured statistics), then 'n <nodes>', then 'membership' followed by one line of n community
  labels, then 'edges' followed by one 'u v' line per undirected edge (u < v).

Run with `just community-fixtures` (makes a virtual environment in target/venv with pinned
networkx 2.8.8 and scikit-learn 1.5.2). Everything is seeded, so the output is reproducible.
"""

import gzip
import io
import json
import random
import sys
from pathlib import Path

import networkx as nx
import sklearn
from networkx.generators.community import LFR_benchmark_graph
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

OUT = Path(__file__).resolve().parent.parent / "crates" / "engine" / "tests" / "fixtures"


def communities_of(labels):
    groups = {}
    for node, label in enumerate(labels):
        groups.setdefault(label, set()).add(node)
    return [groups[k] for k in sorted(groups)]


def cpm_by_definition(graph, labels, gamma, weight):
    """sum over ordered pairs (i, j), i = j included, of (A_ij - gamma) delta(c_i, c_j)."""
    total = 0.0
    nodes = list(graph.nodes)
    for i in nodes:
        for j in nodes:
            if labels[i] != labels[j]:
                continue
            a = graph[i][j].get(weight, 1) if (weight and graph.has_edge(i, j)) else (1 if graph.has_edge(i, j) else 0)
            total += a - gamma
    return total


def karate_reference():
    g = nx.karate_club_graph()
    n = g.number_of_nodes()
    edges = sorted((min(u, v), max(u, v)) for u, v in g.edges)
    weights = [g[u][v]["weight"] for u, v in edges]
    factions = [0 if g.nodes[v]["club"] == "Mr. Hi" else 1 for v in range(n)]
    rng = random.Random(20261128)
    random4 = [rng.randrange(4) for _ in range(n)]
    random7 = [rng.randrange(7) for _ in range(n)]
    # Best unweighted modularity partition found by networkx's Louvain over 100 seeds (Q = 0.4198,
    # 4 communities, the known optimum of Brandes et al., 2008).
    best = max(
        (nx.community.louvain_communities(g, weight=None, seed=s) for s in range(100)),
        key=lambda c: nx.community.modularity(g, c, weight=None),
    )
    optimum = [0] * n
    for k, c in enumerate(sorted(best, key=min)):
        for v in c:
            optimum[v] = k
    partitions = {"factions": factions, "random4": random4, "random7": random7, "optimum4": optimum}
    cases = []
    for name, labels in partitions.items():
        comms = communities_of(labels)
        for weighted in (False, True):
            for gamma in (0.5, 1.0, 2.0):
                w = "weight" if weighted else None
                cases.append(
                    {
                        "partition": name,
                        "weighted": weighted,
                        "resolution": gamma,
                        "modularity": nx.community.modularity(g, comms, weight=w, resolution=gamma),
                        "cpm": cpm_by_definition(g, labels, gamma * (0.1 if not weighted else 0.5), w),
                        "cpm_resolution": gamma * (0.1 if not weighted else 0.5),
                    }
                )
    conductance = {}
    for name, labels in partitions.items():
        comms = communities_of(labels)
        conductance[name] = {
            "unweighted": [nx.conductance(g, c) for c in comms],
            "weighted": [nx.conductance(g, c, weight="weight") for c in comms],
        }
    return {
        "n": n,
        "edges": edges,
        "weights": weights,
        "factions": factions,
        "partitions": partitions,
        "quality": cases,
        "conductance": conductance,
    }


def ari_ami_reference():
    rng = random.Random(5233)
    cases = []

    def add(name, a, b):
        cases.append(
            {
                "name": name,
                "a": a,
                "b": b,
                "ari": adjusted_rand_score(a, b),
                "ami_arithmetic": adjusted_mutual_info_score(a, b, average_method="arithmetic"),
                "ami_max": adjusted_mutual_info_score(a, b, average_method="max"),
            }
        )

    add("small", [0, 0, 1, 1, 2, 2], [0, 0, 1, 2, 2, 2])
    add("one cluster vs pairs", [0] * 8, [0, 0, 1, 1, 2, 2, 3, 3])
    add("swapped labels", [0, 0, 1, 1, 1, 2, 2], [5, 5, 3, 3, 3, 9, 9])
    for n, ka, kb in ((34, 2, 4), (50, 5, 5), (200, 10, 3), (300, 30, 25), (1000, 12, 40)):
        a = [rng.randrange(ka) for _ in range(n)]
        b = [rng.randrange(kb) for _ in range(n)]
        add(f"random n={n} {ka}x{kb}", a, b)
        # A noisy copy: correlated partitions.
        c = [x if rng.random() < 0.7 else rng.randrange(ka) for x in a]
        add(f"noisy copy n={n} k={ka}", a, c)
    return cases


def stats(g, labels):
    mus = []
    for v in g:
        d = g.degree(v)
        ext = sum(1 for u in g[v] if labels[u] != labels[v])
        mus.append(ext / d if d else 0.0)
    inter = sum(1 for u, v in g.edges if labels[u] != labels[v])
    return {
        "node_mixing": sum(mus) / len(mus),
        "edge_mixing": inter / g.number_of_edges(),
        "average_degree": 2 * g.number_of_edges() / g.number_of_nodes(),
        "max_degree": max(d for _, d in g.degree),
        "communities": len(set(labels)),
    }


def lfr(name, params):
    g = LFR_benchmark_graph(**params)
    selfloops = nx.number_of_selfloops(g)
    g.remove_edges_from(list(nx.selfloop_edges(g)))
    comms = sorted({frozenset(g.nodes[v]["community"]) for v in g}, key=min)
    labels = [0] * g.number_of_nodes()
    for k, c in enumerate(comms):
        for v in c:
            labels[v] = k
    s = stats(g, labels)
    s["self_loops_removed"] = selfloops
    s["components"] = nx.number_connected_components(g)
    text = io.StringIO()
    text.write(f"# networkx {nx.__version__} LFR_benchmark_graph({', '.join(f'{k}={v}' for k, v in params.items())})\n")
    text.write("# self-loops removed; measured: " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items()) + "\n")
    text.write(f"n {g.number_of_nodes()}\nmembership\n{' '.join(map(str, labels))}\nedges\n")
    for u, v in sorted((min(u, v), max(u, v)) for u, v in g.edges):
        text.write(f"{u} {v}\n")
    with open(OUT / f"{name}.txt.gz", "wb") as f:
        f.write(gzip.compress(text.getvalue().encode(), compresslevel=9, mtime=0))
    print(name, s, file=sys.stderr)
    return {"file": f"{name}.txt.gz", "params": params, "measured": s}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = dict(n=1000, tau1=2.5, tau2=1.5, max_degree=50, min_community=20, max_community=100, seed=1, max_iters=1000)
    # networkx 2.8.8 overshoots the mixing parameter (see upstream-bugs.md): the "calibrated" graphs
    # request a lower mu and degree so that the measured mixing is the target 0.3 or 0.5.
    graphs = [
        lfr("lfr-mu0.30", {**base, "mu": 0.19, "average_degree": 15}),
        lfr("lfr-mu0.50", {**base, "mu": 0.33, "average_degree": 15}),
        lfr("lfr-nominal-mu0.3", {**base, "mu": 0.3, "average_degree": 20}),
        lfr("lfr-nominal-mu0.5", {**base, "mu": 0.5, "average_degree": 20}),
    ]
    reference = {
        "generator": f"scripts/make-community-fixtures.py (networkx {nx.__version__}, scikit-learn {sklearn.__version__})",
        "karate": karate_reference(),
        "partition_agreement": ari_ami_reference(),
        "lfr": graphs,
    }
    with open(OUT / "communities-reference.json", "w") as f:
        json.dump(reference, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
