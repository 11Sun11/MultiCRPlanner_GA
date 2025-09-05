import networkx as nx
import csv
import matplotlib.pyplot as plt
import random
import numpy as np
from data_progress import *


def convert_paths(G, paths):
    key_set = list(G.nodes())
    for p in paths:
        path = []
        for s in p:
            path.append(key_set.index(p))
        paths.append(path)
    return paths


def Con_bilayer_Net(opts):
    G_B = Set_traffic_status("Net_data/20200801.txt", "Net_data/link_in_t.txt")
    G_T = nx.Graph()
    G_POI = nx.Graph()
    N = G_B.number_of_nodes()
    node_list = list(G_B.nodes())
    seq = list(range(1, N))
    CS_Set = read_CS("Net_data/output_深圳.xlsx")
    # 添加充电站节点，构建顶层路网
    num_top=int(N/3)
    num_CS=int(0.3*num_top)
    num_POI=num_top-num_CS
    with open("Net_data/CS.txt", "w") as file:
        for i in range(1, min(len(CS_Set), num_CS)):
            csid = random.choice(seq)
            seq.remove(csid)
            id = node_list[csid]
            G_T.add_node(id)
            G_T.nodes[id]["iscs"] = 1
            G_T.nodes[id]["cs"] = CS_Set[i]
            file.write(str(id) + "\n")
    # 在顶层路网中添加POI节点
    with open("Net_data/POI.txt", "w") as file:
        for i in range(1, num_POI):
            csid = random.choice(seq)
            seq.remove(csid)
            id = node_list[csid]
            G_T.add_node(id)
            G_POI.add_node(id)
            print(id, end=" ")
            G_T.nodes[id]["iscs"] = 0
            file.write(str(id) + "\n")
    node_T = G_T.number_of_nodes()
    nodes = list(G_T.nodes())
    arc_num = int(node_T / 6)
    with open("Net_data/adjv.txt", "w") as file:
        towrite = ""
        for i in range(len(nodes) - 2):
            nodei = nodes[i]
            towrite = str(nodei) + " "
            randlist = list(range(0, node_T))
            for j in range(arc_num):
                try:
                    nodej = nodes[random.choice(randlist)]
                    towrite += nodej + " "
                    if (nx.has_path(G_T, nodej, nodei) is False) & (
                        nx.has_path(G_B, nodei, nodej)
                    ):
                        short_path = nx.shortest_path(G_B, nodei, nodej, weight="length")
                        path_weight = nx.shortest_path_length(
                            G_B, nodei, nodej, weight="length"
                        )
                        G_T.add_edge(nodei, nodej, length=path_weight, path=short_path)
                        if (G_T.nodes[nodei]["iscs"] == 0) & (
                            G_T.nodes[nodej]["iscs"] == 0
                        ):
                            G_POI.add_edge(
                                nodei, nodej, length=path_weight, path=short_path
                            )
                except nx.NetworkXNoPath:
                    pass
            file.write(towrite + "\n")

    nodes = list(G_POI.nodes())
    for nodei in nodes:
        for nodej in nodes:
            if nx.has_path(G_T, nodei, nodej):
                path_weight = nx.shortest_path_length(G_T, nodei, nodej, weight="length")
                G_POI.add_edge(nodei, nodej, path_weight=path_weight)

    is_connected = nx.is_connected(G_T)
    if not is_connected:
        subgraphs = list(nx.connected_components(G_T))
        for subgraph1 in subgraphs:
            for subgraph2 in subgraphs:
                if subgraph2 == subgraph1:
                    continue
                for nodei in list(subgraph1):
                    for nodej in list(subgraph2):
                        if nx.has_path(G_B, nodei, nodej):
                            break
                if (nx.has_path(G_T, nodej, nodei) is False) & (
                    nx.has_path(G_B, nodei, nodej)
                ):
                    short_path = nx.shortest_path(G_B, nodei, nodej, weight="length")
                    path_weight = nx.shortest_path_length(
                        G_B, nodei, nodej, weight="length"
                    )
                    G_T.add_edge(nodei, nodej, length=path_weight, path=short_path)
                # 添加连接两个节点的边
    opts.G_T=G_T
    opts.G_B=G_B
    opts.CS_Set=CS_Set
    opts.G_POI=G_POI
    return G_T,G_B,CS_Set,G_POI

def ConNet_PEMS08(v0):
    G = nx.Graph()
    day = random.randint(0, 59)
    with open("./PEMS08/distance.csv") as file:
        csv_reader = csv.reader(file)
        next(csv_reader)
        for line in csv_reader:
            G.add_edge(
                line[0],
                line[1],
                length=float(line[2]) / 1000,
                v_l=10,
                v_u=60,
                angle=gen_angle(),
                T=random.randint(20, 30),
            )
    pems08_data = np.load("./PEMS08/pems08.npz")
    t = (day * 12 * 24) + int((3 * 60) / 5)
    print(pems08_data["data"].shape)
    flow = pems08_data["data"][t, :, 0]
    occupy = pems08_data["data"][t, :, 1]
    speed = pems08_data["data"][t, :, 2]
    flow = flow.T
    occupy = occupy.T
    speed = speed.T
    print(flow.shape)
    print(speed.shape)
    print(occupy.shape)
    for i in range(occupy.shape[0]):
        G.nodes[str(i)]["speed"] = speed[i]
        G.nodes[str(i)]["flow"] = flow[i]
        G.nodes[str(i)]["occupy"] = occupy[i]
    for u, v in G.edges():
        G[u][v]["status_c"] = float(G.nodes[u]["speed"] + G.nodes[v]["speed"]) / float(
            v0
        )
    return G

# Construt the traffic network and corresponding traffic flow status
def Set_traffic_status(traffic_file, Node_file):
    G = nx.Graph()
    E_Set = {}
    Node_list = {}
    lines = open(Node_file, "r").readlines()
    lines = [line.rstrip("\n") for line in lines]
    num = 0
    for line in lines:
        num += 1
        link_node = line.split(" ")
        if len(Node_list) < 200:
            Node_list[link_node[1]] = []
            Node_list[link_node[2]] = []
        elif (link_node[1] not in Node_list) & (link_node[2] not in Node_list):
            continue
        E_Set[link_node[0]] = [link_node[1], link_node[2]]
        G.add_edge(
            link_node[1],
            link_node[2],
            id=link_node[0],
            angle=gen_angle(),
            v_u=50,
            v_l=10,
            length=gen_length(),
            status_c=gen_status(),
            T=20,
        )

    with open(traffic_file, "r") as file:
        lines = file.readlines()
    for line in lines:
        parts = line.split(";;")
        links = parts[1].split(" ")
        for info in links:
            link_part = info.split(":")
            if link_part[0] in E_Set:
                link_info = link_part[1].split(",")
                nodes = E_Set[link_part[0]]
                G[nodes[0]][nodes[1]]["time"] = float(link_info[0]) / (
                    float(link_info[1]) + 0.01
                )
                G[nodes[0]][nodes[1]]["length"] = float(link_info[0]) / (
                    float(link_info[1]) + 2.5
                )
                G[nodes[0]][nodes[1]]["status_c"] = int(link_info[2])
                G[nodes[0]][nodes[1]]["status_a"] = int(link_info[3])
    return G


class link_data:
    def __init__(self, id, infos):
        self.id = id
        self.time = infos[0]
        self.ratio = infos[1]
        self.status_c = infos[2]
        self.status_a = infos[3]


def gen_angle():
    p = random.random()
    if p < 0.8:
        angle = random.randint(0, 15)
    elif p < 0.9:
        angle = random.randint(-15, 0)
    else:
        angle = random.randint(15, 30)
    return angle




def gen_status():
    pro = random.random()
    if pro < 0.8:
        return 1
    elif pro < 0.9:
        return 2
    else:
        return 3


def gen_length():
    pro = random.random()
    if pro < 1:
        return random.uniform(0.5, 1)
    elif pro < 0.9:
        return random.uniform(1, 2)
    elif pro < 0.95:
        return random.uniform(2, 3)
    else:
        return random.uniform(3, 6)


def gen_V():
    p = random.random()
    if p < 0.2:
        return 10, 50
    elif p < 0.7:
        return 10, 60
    elif p < 0.8:
        return 1, 70
    else:
        return 100

