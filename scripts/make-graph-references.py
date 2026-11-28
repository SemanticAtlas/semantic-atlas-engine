#!/usr/bin/env python3
"""Reference values of the graph measures, computed with networkx 2.8.8.

Writes crates/engine/tests/fixtures/graph-references.json, read by the Rust tests
(crates/engine/tests/centrality.rs) and by the loader tests (npm/tests/metrics.test.ts).

    python3 -I scripts/make-graph-references.py

networkx gives PageRank, betweenness, core numbers, articulation points, bridges and connected
components. The participation coefficient and the within-module degree z-score (Guimera and
Amaral, 2005) have no networkx function: they are computed below from their definition, with the
degrees networkx reports, so that the formula is written twice, independently.
"""

import json
import math
import os
import sys

import networkx as nx

if nx.__version__ != "2.8.8":
    sys.exit(f"networkx 2.8.8 expected, found {nx.__version__}")

OUT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "crates",
    "engine",
    "tests",
    "fixtures",
    "graph-references.json",
)

# PageRank references are computed to convergence, far below the 1e-6 test tolerance.
PR_TOL = 1e-13
PR_MAX_ITER = 100_000


def edges_of(g, weighted):
    out = []
    for u, v, d in sorted(g.edges(data=True)):
        out.append([int(u), int(v), float(d.get("weight", 1.0)) if weighted else 1.0])
    return out


def as_list(mapping, n):
    return [float(mapping[i]) for i in range(n)]


def participation_and_z(g, labels, weighted):
    """P_i = 1 - sum_s (k_is / k_i)^2 and z_i = (k_i,s_i - mean) / std over the module of i."""
    n = g.number_of_nodes()
    k = [0.0] * n
    k_in = [0.0] * n  # links (or weight) of i inside its own module
    by_module = [dict() for _ in range(n)]
    for u, v, d in g.edges(data=True):
        if u == v:
            continue
        w = float(d.get("weight", 1.0)) if weighted else 1.0
        for a, b in ((u, v), (v, u)):
            k[a] += w
            s = labels[b]
            by_module[a][s] = by_module[a].get(s, 0.0) + w
            if labels[a] == labels[b]:
                k_in[a] += w
    p = []
    for i in range(n):
        if k[i] == 0:
            p.append(0.0)
        else:
            p.append(1.0 - sum((x / k[i]) ** 2 for x in by_module[i].values()))
    z = [0.0] * n
    for s in set(labels):
        members = [i for i in range(n) if labels[i] == s]
        values = [k_in[i] for i in members]
        mean = sum(values) / len(values)
        std = math.sqrt(sum((x - mean) ** 2 for x in values) / len(values))
        for i in members:
            z[i] = 0.0 if std == 0 else (k_in[i] - mean) / std
    return p, z


def role(p, z):
    """Roles R1 to R7 of Guimera and Amaral (2005)."""
    if z >= 2.5:
        return 5 if p <= 0.30 else 6 if p <= 0.75 else 7
    return 1 if p <= 0.05 else 2 if p <= 0.62 else 3 if p <= 0.80 else 4


def undirected_case(name, g, weighted, labels):
    n = g.number_of_nodes()
    assert sorted(g.nodes()) == list(range(n))
    case = {
        "name": name,
        "n": n,
        "directed": False,
        "weighted": weighted,
        "edges": edges_of(g, weighted),
        "pagerank": as_list(nx.pagerank(g, weight=None, tol=PR_TOL, max_iter=PR_MAX_ITER), n),
        "betweenness": as_list(nx.betweenness_centrality(g, normalized=True), n),
        "betweenness_raw": as_list(nx.betweenness_centrality(g, normalized=False), n),
        "core_numbers": [int(nx.core_number(g)[i]) for i in range(n)],
        "articulation_points": sorted(int(i) for i in nx.articulation_points(g)),
        "bridges": sorted(sorted([int(u), int(v)]) for u, v in nx.bridges(g)),
        "components": nx.number_connected_components(g),
    }
    if weighted:
        case["pagerank_weighted"] = as_list(
            nx.pagerank(g, weight="weight", tol=PR_TOL, max_iter=PR_MAX_ITER), n
        )
        case["betweenness_weighted"] = as_list(
            nx.betweenness_centrality(g, normalized=True, weight="weight"), n
        )
        case["betweenness_weighted_raw"] = as_list(
            nx.betweenness_centrality(g, normalized=False, weight="weight"), n
        )
    if labels is not None:
        p, z = participation_and_z(g, labels, weighted=False)
        case["labels"] = labels
        case["participation"] = p
        case["within_module_z"] = z
        case["roles"] = [role(a, b) for a, b in zip(p, z)]
        if weighted:
            pw, zw = participation_and_z(g, labels, weighted=True)
            case["participation_weighted"] = pw
            case["within_module_z_weighted"] = zw
    return case


def directed_case(name, g, weighted, personalization=None):
    n = g.number_of_nodes()
    assert sorted(g.nodes()) == list(range(n))
    case = {
        "name": name,
        "n": n,
        "directed": True,
        "weighted": weighted,
        "edges": edges_of(g, weighted),
        "pagerank": as_list(nx.pagerank(g, weight=None, tol=PR_TOL, max_iter=PR_MAX_ITER), n),
        "betweenness": as_list(nx.betweenness_centrality(g, normalized=True), n),
        "betweenness_raw": as_list(nx.betweenness_centrality(g, normalized=False), n),
    }
    if weighted:
        case["pagerank_weighted"] = as_list(
            nx.pagerank(g, weight="weight", tol=PR_TOL, max_iter=PR_MAX_ITER), n
        )
        case["betweenness_weighted"] = as_list(
            nx.betweenness_centrality(g, normalized=True, weight="weight"), n
        )
        case["betweenness_weighted_raw"] = as_list(
            nx.betweenness_centrality(g, normalized=False, weight="weight"), n
        )
    if personalization is not None:
        # The engine always spreads the mass of dangling nodes uniformly.
        uniform = {i: 1.0 for i in range(n)}
        case["personalization"] = [float(personalization.get(i, 0.0)) for i in range(n)]
        case["pagerank_personalized"] = as_list(
            nx.pagerank(
                g,
                weight=None,
                personalization=personalization,
                dangling=uniform,
                tol=PR_TOL,
                max_iter=PR_MAX_ITER,
            ),
            n,
        )
    return case


def main():
    cases = []

    karate = nx.karate_club_graph()
    clubs = [0 if karate.nodes[i]["club"] == "Mr. Hi" else 1 for i in range(karate.number_of_nodes())]
    cases.append(undirected_case("karate", karate, True, clubs))

    dangling = nx.DiGraph()
    dangling.add_nodes_from(range(7))
    # Nodes 4 and 5 have no out-link, node 6 has no link at all.
    dangling.add_edges_from([(0, 1), (0, 2), (1, 2), (2, 0), (3, 2), (2, 4), (1, 5)])
    cases.append(directed_case("directed_dangling", dangling, False, {0: 1.0, 3: 0.5, 6: 2.0}))

    weighted = nx.Graph()
    weighted.add_weighted_edges_from(
        [
            (0, 1, 1.0),
            (0, 2, 2.0),
            (1, 2, 1.0),
            (1, 3, 3.0),
            (2, 3, 2.0),  # ties: 0-2-3 and 0-1-2-3 have the same length
            (2, 4, 4.0),
            (3, 4, 1.5),
            (3, 5, 0.5),
            (4, 6, 2.5),
            (5, 6, 3.5),
            (6, 7, 1.0),
        ]
    )
    cases.append(undirected_case("weighted", weighted, True, [0, 0, 0, 1, 1, 1, 2, 2]))

    wd = nx.DiGraph()
    wd.add_nodes_from(range(6))
    wd.add_weighted_edges_from(
        [(0, 1, 2.0), (1, 2, 1.0), (0, 2, 3.0), (2, 3, 0.5), (3, 0, 1.0), (3, 4, 2.0), (1, 4, 4.5), (4, 5, 1.0)]
    )
    cases.append(directed_case("weighted_directed", wd, True))

    cases.append(undirected_case("path", nx.path_graph(10), False, [0] * 5 + [1] * 5))
    cases.append(undirected_case("star", nx.star_graph(7), False, [0] * 4 + [1] * 4))

    bridge = nx.Graph([(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (4, 5), (3, 5)])
    cases.append(undirected_case("two_triangles", bridge, False, [0, 0, 0, 1, 1, 1]))

    rand = nx.gnp_random_graph(30, 0.15, seed=7)
    labels = [i % 3 for i in range(30)]
    cases.append(undirected_case("gnp_30", rand, False, labels))

    disconnected = nx.Graph([(0, 1), (1, 2), (3, 4), (5, 6), (6, 7), (7, 5), (7, 8)])
    disconnected.add_node(9)
    cases.append(undirected_case("disconnected", disconnected, False, [0, 0, 0, 1, 1, 2, 2, 2, 2, 3]))

    rd = nx.gnp_random_graph(25, 0.12, seed=3, directed=True)
    cases.append(directed_case("gnp_directed_25", rd, False, {i: float(i % 4) for i in range(25)}))

    doc = {
        "generator": "scripts/make-graph-references.py",
        "networkx": nx.__version__,
        "pagerank_tol": PR_TOL,
        "cases": cases,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print(f"{len(cases)} cases written to {os.path.relpath(OUT)}")


if __name__ == "__main__":
    main()
