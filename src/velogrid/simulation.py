"""Mesa simulation (Part 2, person 2), copied from the project notebook.

Only reorganised into a module so that pytest, the agents and the experiments
can import it. The model is NOT changed. The market functions (cournot_zone,
best_response, hhi, apply_fleet_cap) are imported from market.py, where they
were copied from the same notebook, so there is a single copy of each formula.

    from velogrid.simulation import MobilityModel, Params
    model = MobilityModel("Real", Params(seed=42, shock_tick=8))
    model.run()
    ticks, zones = model.results()
"""
import json
from dataclasses import dataclass, field, replace

import mesa
import networkx as nx
import pandas as pd

from .market import apply_fleet_cap, best_response, cournot_zone, hhi
from .network import B_ZONE, networks, zone_data

# --- Model parameters (section 15) -------------------------------------------
FIRMS = ("VeloGrid", "MetroMove")
VG, MM = FIRMS


@dataclass
class Params:
    cost: dict = field(default_factory=lambda: {"VeloGrid": 35.0, "MetroMove": 45.0})
    fleet_cap: int = 1400
    discount_threshold: int = 750
    discount_rate: float = 0.15
    b_zone: float = B_ZONE
    gamma: float = 0.2
    eta_betweenness: float = 0.3
    trips_per_vehicle: float = 2.0
    n_agents: int = 600
    metro_daily_trips: float = 94.6e6 / 365
    conversion_rate: float = 0.01
    social_degree: float = 6.0
    within_zone_share: float = 0.8
    theta: float = 0.3
    p_switch: float = 0.7
    price_jump: float = 0.15
    T: int = 15
    max_change: float = 0.20
    min_step: float = 5.0
    spillover_share: float = 0.5
    shock_tick: int | None = None
    shock_cost_metromove: float = 22.0
    shock_fleet_cap: int = 1150
    seed: int = 42

    @property
    def scale(self):
        return self.metro_daily_trips * self.conversion_rate / self.n_agents


# --- Networks and through-traffic demand (section 17) -----------------------
def get_network(topology, params):
    H = networks[topology].copy()
    btw = nx.betweenness_centrality(H, weight="distance")
    base = {z: float(H.nodes[z]["a_v"]) for z in H.nodes}
    raw = {z: base[z] * (1 + params.eta_betweenness * btw[z]) for z in H.nodes}
    k = sum(base.values()) / sum(raw.values())
    for z in H.nodes:
        H.nodes[z]["a_v"] = raw[z] * k
        H.nodes[z]["betweenness"] = btw[z]
        H.nodes[z]["low_income_share"] = float(zone_data.loc[z, "low_income_share"])
        H.nodes[z]["metro_departures"] = int(zone_data.loc[z, "metro_departures"])
    return H


# --- Market per zone (section 18) -------------------------------------------
def rival(firm):
    return MM if firm == VG else VG


def limit_change(prev, desired, p):
    out = {}
    for z, q_new in desired.items():
        q_old = prev.get(z, 0.0)
        lo = max(0.0, q_old * (1 - p.max_change) - p.min_step)
        hi = q_old * (1 + p.max_change) + p.min_step
        out[z] = min(max(float(q_new), lo), hi)
    return out


def clear_market(G, q, riders, low_income, shares, p, cost):
    totals = {f: sum(q[f].values()) for f in FIRMS}
    discount_on = {f: totals[f] > p.discount_threshold for f in FIRMS}

    zones = {}
    for z in G.nodes:
        a_v = G.nodes[z]["a_v"]
        Q = q[VG][z] + q[MM][z]
        row = {"Q": Q, "a_v": a_v, "consumer_surplus": p.b_zone * Q ** 2 / 2,
               "hhi": hhi([q[f][z] for f in FIRMS])}
        for f in FIRMS:
            a_f = a_v * (1 + p.gamma * (shares[f][z] - 0.5))
            price = max(0.0, a_f - p.b_zone * Q)
            lam = low_income[f][z] if discount_on[f] else 0.0
            eff = price * (1 - p.discount_rate * lam)
            capacity = p.trips_per_vehicle * q[f][z]
            R = riders[f][z]
            served = min(R, capacity)
            row[f] = {"q": q[f][z], "price": price, "eff_price": eff,
                      "profit": (eff - cost[f]) * q[f][z],
                      "riders": R, "capacity": capacity, "unmet_local": R - served,
                      "residual": capacity - served, "stockout": R > capacity + 1e-9}
        zones[z] = row

    spillover(G, zones, p)

    firms = {f: {"fleet": totals[f], "discount_on": discount_on[f],
                 "profit": sum(zones[z][f]["profit"] for z in G.nodes),
                 "riders": sum(zones[z][f]["riders"] for z in G.nodes),
                 "unserved": sum(zones[z][f]["unmet_final"] for z in G.nodes)}
             for f in FIRMS}
    return {"zones": zones, "firms": firms}


def spillover(G, zones, p):
    for f in FIRMS:
        demand_to = {u: {} for u in G.nodes}
        for v in G.nodes:
            spill = zones[v][f]["unmet_local"] * p.spillover_share
            nbrs = list(G.neighbors(v))
            if spill <= 0 or not nbrs:
                continue
            w = {u: 1 / G.edges[v, u]["distance"] for u in nbrs}
            for u in nbrs:
                demand_to[u][v] = spill * w[u] / sum(w.values())

        served_from = {v: 0.0 for v in G.nodes}
        for u, sources in demand_to.items():
            d = sum(sources.values())
            if d <= 0:
                continue
            frac = min(1.0, zones[u][f]["residual"] / d)
            for v, amount in sources.items():
                served_from[v] += amount * frac

        for v in G.nodes:
            row = zones[v][f]
            row["spill_served"] = served_from[v]
            row["unmet_final"] = row["unmet_local"] - served_from[v]
            row["unserved_frac"] = row["unmet_final"] / row["riders"] if row["riders"] > 0 else 0.0


# --- Commuters and social contagion (section 19) ----------------------------
def allocate_agents(weights, n):
    tot = sum(weights.values())
    raw = {z: n * w / tot for z, w in weights.items()}
    out = {z: int(r) for z, r in raw.items()}
    rest = n - sum(out.values())
    for z in sorted(raw, key=lambda z: raw[z] - out[z], reverse=True)[:rest]:
        out[z] += 1
    return out


def build_social_network(G, sizes, degree, within, seed):
    zones = list(G.nodes)
    n = [sizes[z] for z in zones]
    k_in, k_out = degree * within, degree * (1 - within)
    P = [[0.0] * len(zones) for _ in zones]
    for i, v in enumerate(zones):
        P[i][i] = min(1.0, k_in / max(1, n[i] - 1))
        for j, u in enumerate(zones):
            if i != j and G.has_edge(v, u):
                p_vu = k_out / (G.degree(v) * n[j])
                p_uv = k_out / (G.degree(u) * n[i])
                P[i][j] = min(1.0, (p_vu + p_uv) / 2)
    S = nx.stochastic_block_model(n, P, seed=seed)
    labels = [z for z, size in zip(zones, n) for _ in range(size)]
    nx.set_node_attributes(S, dict(enumerate(labels)), "zone")
    return S


class Commuter(mesa.Agent):
    def __init__(self, model, zone, operator, low_income):
        super().__init__(model)
        self.zone = zone
        self.operator = operator
        self.low_income = low_income
        self.dissatisfied = False
        self.friends = []
        self.next_operator = operator
        self.switched = False

    def evaluate(self):
        m = self.model
        row = m.last_market["zones"][self.zone][self.operator]
        stockout_hit = self.random.random() < row["unserved_frac"]
        prev = m.prev_prices.get(self.operator, {}).get(self.zone)
        price_hit = prev is not None and prev > 0 and row["price"] > prev * (1 + m.p.price_jump)
        self.dissatisfied = stockout_hit or price_hit

    def decide(self):
        self.next_operator = self.operator
        if not self.dissatisfied or not self.friends:
            return
        pressure = sum(f.operator != self.operator or f.dissatisfied for f in self.friends) / len(self.friends)
        if pressure >= self.model.p.theta and self.random.random() < self.model.p.p_switch:
            self.next_operator = rival(self.operator)

    def apply(self):
        self.switched = self.next_operator != self.operator
        self.operator = self.next_operator


# --- Firm decision rules (section 20) ---------------------------------------
def rule_proportional(total_fleet):
    def decide(obs):
        a = {z["zone"]: z["a_v"] for z in obs["zones"]}
        return {z: total_fleet * a_z / sum(a.values()) for z, a_z in a.items()}
    return decide


def rule_myopic_cournot(gamma=0.2):
    def decide(obs):
        r = obs["rules"]
        return {z["zone"]: best_response(z["a_v"] * (1 + gamma * (z["own_rider_share"] - 0.5)),
                                         r["marginal_cost"], r["b"], z["rival_fleet"])
                for z in obs["zones"]}
    return decide


# --- Simulation model (section 21) ------------------------------------------
class MobilityModel(mesa.Model):
    def __init__(self, topology="Real", params=None, decide=None):
        self.p = params or Params()
        super().__init__(rng=self.p.seed)
        self.G = get_network(topology, self.p)
        self.topology = topology
        self.zones = list(self.G.nodes)
        self.cost = dict(self.p.cost)
        self.cap = self.p.fleet_cap
        self.tick = 0
        self.decide = decide or {f: rule_myopic_cournot(self.p.gamma) for f in FIRMS}
        self.q = self.initial_fleet()

        sizes = allocate_agents({z: self.G.nodes[z]["a_v"] for z in self.zones}, self.p.n_agents)
        self.social = build_social_network(self.G, sizes, self.p.social_degree,
                                           self.p.within_zone_share, self.p.seed)
        agents = {}
        for node, data in self.social.nodes(data=True):
            z = data["zone"]
            share_vg = self.q[VG][z] / (self.q[VG][z] + self.q[MM][z])
            operator = VG if self.random.random() < share_vg else MM
            low = self.random.random() < self.G.nodes[z]["low_income_share"]
            agents[node] = Commuter(self, z, operator, low)
        for node, a in agents.items():
            a.friends = [agents[n] for n in self.social.neighbors(node)]

        self.prev_prices = {}
        self.last_market = self.clear()
        self.events = []
        self.model_rows = []
        self.zone_rows = []
        self.record(False, {f: False for f in FIRMS}, 0)

    def initial_fleet(self):
        q = {f: {} for f in FIRMS}
        for z in self.zones:
            a = self.G.nodes[z]["a_v"]
            q[VG][z], q[MM][z] = cournot_zone(a, a, self.p.b_zone, self.cost[VG], self.cost[MM])
        return apply_fleet_cap(q, self.cap)[0]

    def rider_state(self):
        count = {f: {z: 0 for z in self.zones} for f in FIRMS}
        low = {f: {z: 0 for z in self.zones} for f in FIRMS}
        for a in self.agents_by_type[Commuter]:
            count[a.operator][a.zone] += 1
            low[a.operator][a.zone] += a.low_income
        n_zone = {z: count[VG][z] + count[MM][z] for z in self.zones}
        riders = {f: {z: count[f][z] * self.p.scale for z in self.zones} for f in FIRMS}
        shares = {f: {z: count[f][z] / n_zone[z] if n_zone[z] else 0.5 for z in self.zones} for f in FIRMS}
        low_share = {f: {z: low[f][z] / count[f][z] if count[f][z] else 0.0 for z in self.zones} for f in FIRMS}
        return riders, low_share, shares

    def clear(self):
        riders, low_share, self.shares = self.rider_state()
        return clear_market(self.G, self.q, riders, low_share, self.shares, self.p, self.cost)

    def observation(self, firm):
        r = rival(firm)
        m = self.last_market
        zones = []
        for z in self.zones:
            own = m["zones"][z][firm]
            zones.append({
                "zone": z,
                "a_v": round(self.G.nodes[z]["a_v"], 2),
                "betweenness": round(self.G.nodes[z]["betweenness"], 3),
                "network_position": self.G.nodes[z]["network_position"],
                "low_income_share": self.G.nodes[z]["low_income_share"],
                "metro_departures": self.G.nodes[z]["metro_departures"],
                "own_fleet": round(self.q[firm][z], 2),
                "rival_fleet": round(self.q[r][z], 2),
                "last_price": round(own["price"], 2),
                "own_rider_share": round(self.shares[firm][z], 3),
                "own_riders": round(own["riders"], 1),
                "own_unserved_frac": round(own["unserved_frac"], 3),
                "last_profit": round(own["profit"], 2),
            })
        return {
            "tick": self.tick, "firm": firm, "rival": r,
            "rules": {"marginal_cost": self.cost[firm], "rival_marginal_cost": self.cost[r],
                      "fleet_cap": self.cap, "discount_threshold": self.p.discount_threshold,
                      "discount_rate": self.p.discount_rate, "b": self.p.b_zone,
                      "max_change": self.p.max_change},
            "own_total_fleet": round(sum(self.q[firm].values()), 2),
            "rival_total_fleet": round(sum(self.q[r].values()), 2),
            "last_total_profit": round(m["firms"][firm]["profit"], 2),
            "zones": zones,
        }

    def step(self):
        self.tick += 1

        if self.p.shock_tick is not None and self.tick == self.p.shock_tick:
            self.cost[MM] = self.p.shock_cost_metromove
            self.cap = self.p.shock_fleet_cap
            self.events.append({"tick": self.tick, "event": "shock"})

        desired = {f: self.decide[f](self.observation(f)) for f in FIRMS}

        new_q, change_limited = {}, {}
        for f in FIRMS:
            clean = {z: max(0.0, float(desired[f].get(z, self.q[f][z]))) for z in self.zones}
            new_q[f] = limit_change(self.q[f], clean, self.p)
            change_limited[f] = any(abs(new_q[f][z] - clean[z]) > 1e-6 for z in self.zones)
        self.q, cap_binding = apply_fleet_cap(new_q, self.cap)
        if cap_binding:
            self.events.append({"tick": self.tick, "event": "fleet cap binding"})

        self.prev_prices = {f: {z: self.last_market["zones"][z][f]["price"] for z in self.zones} for f in FIRMS}
        self.last_market = self.clear()

        commuters = self.agents_by_type[Commuter]
        commuters.shuffle_do("evaluate")
        commuters.shuffle_do("decide")
        commuters.do("apply")

        self.record(cap_binding, change_limited, sum(a.switched for a in commuters))

    def run(self, T=None):
        for _ in range(T or self.p.T):
            self.step()

    def record(self, cap_binding, change_limited, switches):
        m = self.last_market
        commuters = self.agents_by_type[Commuter]
        n = len(commuters)
        row = {"tick": self.tick, "topology": self.topology, "seed": self.p.seed,
               "fleet_cap": self.cap, "cap_binding": cap_binding,
               "consumer_surplus": sum(m["zones"][z]["consumer_surplus"] for z in self.zones),
               "hhi_city": hhi([m["firms"][f]["fleet"] for f in FIRMS]),
               "hhi_zone_mean": pd.Series([m["zones"][z]["hhi"] for z in self.zones]).mean(),
               "switches": switches,
               "dissatisfied_share": sum(a.dissatisfied for a in commuters) / n}
        for f in FIRMS:
            fm = m["firms"][f]
            row.update({f"{f}_fleet": fm["fleet"], f"{f}_profit": fm["profit"],
                        f"{f}_cost": self.cost[f], f"{f}_discount_on": fm["discount_on"],
                        f"{f}_rider_share": sum(a.operator == f for a in commuters) / n,
                        f"{f}_unserved_share": fm["unserved"] / fm["riders"] if fm["riders"] else 0.0,
                        f"{f}_change_limited": change_limited[f]})
        self.model_rows.append(row)

        for z in self.zones:
            zr = m["zones"][z]
            r = {"tick": self.tick, "topology": self.topology, "seed": self.p.seed, "zone": z,
                 "network_position": self.G.nodes[z]["network_position"],
                 "low_income_share": self.G.nodes[z]["low_income_share"],
                 "metro_departures": self.G.nodes[z]["metro_departures"],
                 "betweenness": self.G.nodes[z]["betweenness"],
                 "a_v": zr["a_v"], "Q": zr["Q"], "hhi": zr["hhi"], "consumer_surplus": zr["consumer_surplus"]}
            for f in FIRMS:
                fz = zr[f]
                r.update({f"{f}_q": fz["q"], f"{f}_price": fz["price"], f"{f}_eff_price": fz["eff_price"],
                          f"{f}_profit": fz["profit"], f"{f}_riders": fz["riders"],
                          f"{f}_rider_share": self.shares[f][z],
                          f"{f}_unserved_frac": fz["unserved_frac"], f"{f}_stockout": fz["stockout"]})
            self.zone_rows.append(r)

    def results(self):
        return pd.DataFrame(self.model_rows), pd.DataFrame(self.zone_rows)
