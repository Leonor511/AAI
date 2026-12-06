"""Porto urban network (Part 1, person 1), copied from the project notebook.

This module only reorganises the notebook cells into a module so that the
simulation, the tests and the agents can import the network. The model is
NOT changed: same zones, links, demand levels and topologies.

    from velogrid.network import networks, zone_data, B_ZONE

Contents:
  - zones with demand a_v (high 160 / medium 140 / low 120) and slope b = 0.05 * 10 = 0.5;
  - the real Porto network G, with central/peripheral zones (closeness >= median);
  - two alternative topologies with the same zones: radial and small-world;
  - zone_data: low-income share and metro departures per zone (Part 2, section 16).
"""
import networkx as nx
import pandas as pd

# --- Demand parameters (section 2) ------------------------------------------
B_BASE = 0.05
N_ZONES = 10
B_ZONE = B_BASE * N_ZONES   

A_LEVEL = {"high": 160, "medium": 140, "low": 120}

# --- Zones (section 3) -------------------------------------------------------
zones = {
    "Trindade":         {"type": "centre",    "demand_level": "high",   "description": "main metro hub"},
    "Aliados":          {"type": "centre",    "demand_level": "high",   "description": "commerce and services"},
    "Ribeira":          {"type": "centre",    "demand_level": "medium", "description": "tourism"},
    "Boavista":         {"type": "hub",       "demand_level": "high",   "description": "business district"},
    "Paranhos":         {"type": "hub",       "demand_level": "high",   "description": "universities and hospitals"},
    "Campanhã":         {"type": "hub",       "demand_level": "medium", "description": "railway station"},
    "Foz":              {"type": "periphery", "demand_level": "medium", "description": "leisure, high-income residential"},
    "Ramalde":          {"type": "periphery", "demand_level": "low",    "description": "residential"},
    "Aldoar":           {"type": "periphery", "demand_level": "low",    "description": "low-income residential"},
    "Cerco": {"type": "periphery", "demand_level": "low",    "description": "low-income residential"},
}

# Add the demand parameters to each zone
for z in zones.values():
    z["a_v"] = A_LEVEL[z["demand_level"]]
    z["b_v"] = B_ZONE

# --- Links, in km (section 4) ------------------------------------------------
links = [
    ("Trindade", "Aliados", 1),
    ("Trindade", "Paranhos", 3),
    ("Trindade", "Boavista", 2),
    ("Trindade", "Campanhã", 3),
    ("Aliados", "Ribeira", 1),
    ("Ribeira", "Foz", 4),
    ("Boavista", "Foz", 4),
    ("Boavista", "Ramalde", 4),
    ("Boavista", "Paranhos", 3),
    ("Boavista", "Aldoar", 6),
    ("Paranhos", "Ramalde", 4),
    ("Paranhos", "Campanhã", 5),
    ("Campanhã", "Cerco", 2),
    ("Foz", "Aldoar", 5),
    ("Ramalde", "Aldoar", 3),
]

# --- Real network (section 5) ------------------------------------------------
G = nx.Graph(name="Porto urban network")

G.add_nodes_from(zones.items())
G.add_weighted_edges_from(links, weight="distance")

# --- Central vs peripheral zones by closeness (sections 8-9) -----------------
metrics = pd.DataFrame({
    "type": nx.get_node_attributes(G, "type"),
    "demand_level": nx.get_node_attributes(G, "demand_level"),
    "degree": dict(G.degree()),
    "betweenness": nx.betweenness_centrality(G, weight="distance"),
    "closeness": nx.closeness_centrality(G, distance="distance"),
    "clustering": nx.clustering(G),
}).round(3)

median_closeness = metrics["closeness"].median()

metrics["network_position"] = [
    "central" if c >= median_closeness else "peripheral"
    for c in metrics["closeness"]
]

# Store the classification as a node attribute
nx.set_node_attributes(G, metrics["network_position"].to_dict(), "network_position")

# --- Alternative topologies (section 11) ------------------------------------
real_distance = dict(nx.all_pairs_dijkstra_path_length(G, weight="distance"))

def build_topology(edges, name):
    """Create a network with the same zones as G but different links."""
    H = nx.Graph(name=name)
    H.add_nodes_from(G.nodes(data=True))          
    
    for u, v in edges:
        H.add_edge(u, v, distance=real_distance[u][v])
    return H

HUB = "Trindade"

radial_edges = [(HUB, zone) for zone in G.nodes if zone != HUB]
G_radial = build_topology(radial_edges, "Radial (hub-and-spoke)")

RING_ORDER = ["Boavista", "Ramalde", "Aldoar", "Foz", "Ribeira",
              "Aliados", "Trindade", "Paranhos", "Campanhã", "Cerco"]

ws = nx.connected_watts_strogatz_graph(n=len(RING_ORDER), k=4, p=0.2, seed=42)

small_world_edges = [(RING_ORDER[u], RING_ORDER[v]) for u, v in ws.edges()]
G_small_world = build_topology(small_world_edges, "Small-world (Watts-Strogatz)")

networks = {"Real": G, "Radial": G_radial, "Small-world": G_small_world}

# --- Zone data for the simulation (Part 2, section 16) ----------------------
zone_data = pd.DataFrame({
    "zone": ["Trindade", "Aliados", "Ribeira", "Boavista", "Paranhos",
             "Campanhã", "Foz", "Ramalde", "Aldoar", "Cerco"],
    "low_income_share": [0.048, 0.048, 0.048, 0.127, 0.161, 0.205, 0.066, 0.154, 0.133, 0.409],
    "metro_departures": [2306, 1099, 417, 1472, 2502, 1216, 0, 2208, 0, 310],
}).set_index("zone")
