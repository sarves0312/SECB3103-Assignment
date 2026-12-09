import networkx as nx
import pandas as pd


def generate_network(dataframe: pd.DataFrame, nodes: list[str] | None = None) -> nx.Graph:
    G = nx.Graph()
    if nodes:
        for protein in nodes:
            G.add_node(protein)

    if dataframe is not None and not dataframe.empty:
        for _, row in dataframe.iterrows():
            u = row.get("preferredName_A")
            v = row.get("preferredName_B")
            weight = float(row.get("score", 1.0))
            if u and v and u != v:
                G.add_edge(u, v, weight=weight)
    return G


def get_centralities(network_graph: nx.Graph) -> pd.DataFrame:
    if network_graph.number_of_nodes() == 0:
        return pd.DataFrame()

    degree_c = nx.degree_centrality(network_graph)
    betweenness_c = nx.betweenness_centrality(network_graph)
    closeness_c = nx.closeness_centrality(network_graph)
    pagerank_c = nx.pagerank(network_graph)

    try:
        eigenvector_c = nx.eigenvector_centrality(network_graph, max_iter=1000)
    except nx.PowerIterationFailedConvergence:
        eigenvector_c = nx.eigenvector_centrality_numpy(network_graph)

    rows = []
    for node in network_graph.nodes():
        rows.append({
            "Protein": node,
            "Degree": degree_c.get(node, 0.0),
            "Betweenness": betweenness_c.get(node, 0.0),
            "Closeness": closeness_c.get(node, 0.0),
            "Eigenvector": eigenvector_c.get(node, 0.0),
            "PageRank": pagerank_c.get(node, 0.0),
        })

    return pd.DataFrame(rows)