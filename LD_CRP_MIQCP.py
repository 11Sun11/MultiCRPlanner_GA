from utility import *
from Con_Net import *
import random
import numpy as np
import time
import networkx as nx
from data_progress import *
from GA_na_niching import *
from sub_iter import *
import csv
import copy
from com_algorithm.TOA import *
from com_algorithm.Greedy import *

from com_algorithm.frvcp import *
from com_algorithm.RH import *
from com_algorithm.SP import *
from com_algorithm.MIQCP import *
import os
import ray

# 对模型做出简化如下：
# 充电站的流量始终为1
ray.init()


@ray.remote(
    num_cpus=1,
    num_gpus=0,
)
def cluster_GA_ray(
    num_vehicles,
    vehicle,
    G_T,
    G_B,
    req,
    CS_Set,
    pc,
    pm,
    paths,
    num_generations,
    div,
    w20,
    m,
    num_loops,
):
    zero = []
    time_rec = 0
    for q in range(num_loops):
        start_time = time.time()
        z = cluster_GA(
            num_vehicles,
            vehicle,
            G_T,
            G_B,
            req,
            CS_Set,
            pc,
            pm,
            paths,
            num_generations,
            div,
            w20,
            m,
        )

        end_time = time.time()
        zero.append(z)
        time_rec += end_time - start_time

    return zero, time_rec


@ray.remote(
    num_cpus=1,
    num_gpus=0,
)
def one_iter_all_ray(
    popsize,
    vehicle,
    G_T,
    G_B,
    req,
    CS_Set,
    pc,
    pm,
    paths,
    sele,
    iter,
    num_loops,
):
    zero = []
    time_rec = 0
    for q in range(num_loops):
        start_time = time.time()
        z = Single_GA(
            popsize, vehicle, G_T, G_B, req, CS_Set, pc, pm, paths, sele, iter=20
        )
        end_time = time.time()
        zero.append(z[1])
        time_rec += end_time - start_time

    return sum(zero) / len(zero), time_rec / num_loops


@ray.remote(
    num_cpus=1,
    num_gpus=0,
)
def cluster_GA_ray(
    num_vehicles,
    vehicle,
    G_T,
    G_B,
    req,
    CS_Set,
    pc,
    pm,
    paths,
    num_generations,
    div,
    w20,
    m,
    num_loops,
):
    zero = []
    time_rec = 0
    for q in range(num_loops):
        start_time = time.time()
        z = cluster_GA(
            num_vehicles,
            vehicle,
            G_T,
            G_B,
            req,
            CS_Set,
            pc,
            pm,
            paths,
            num_generations,
            div,
            w20,
            m,
        )

        end_time = time.time()
        zero.append(z)
        time_rec += end_time - start_time
    time_rec = time_rec / num_loops

    return zero, time_rec
# 设置 OMP_NUM_THREADS 环境变量为 1
os.environ["OMP_NUM_THREADS"] = "1"
w20 = [
    0.1,
    0.6,
    0.3,
]

aux = 1
t_start = 1
t_l = 4
minn = 20
maxx = 80
W = [0.5, 0.5]
init = 60
E = 100
eff1 = 0.997
eff2 = 0.808
eff3 = 0.153
eta_add = 0.76
eta_re = 1.27
P = 4.5
Q = 100
M = 1400
A = 3.912
O = [0, 1, 2, 3]
v = 45
C_d = 0.7
pho = 1.225
pen_factor = 0.4
C_r = 0.01  # 0.0064
a = 0.5
# G_B = ConNet_PEMS08(55)
# G_B = Set_traffic_status("../../../../mnt/data1/com-data/giscup_2021/20200801.txt", "link_in_t.txt")
G_B = Set_traffic_status("20200801.txt", "link_in_t.txt")
G_T = nx.Graph()
G_POI = nx.Graph()
N = G_B.number_of_nodes()
node_list = list(G_B.nodes())
seq = list(range(1, N))
# 添加充电站节点，构建顶层路网
num = int(N / 7)
CS_Set = read_CS_simple(num)
CS_list = []
com_MIQCP = True
with open("CS.txt", "w") as file:
    for i in range(1, min(len(CS_Set), num)):
        csid = random.choice(seq)
        seq.remove(csid)
        id = node_list[csid]
        G_T.add_node(id)
        CS_list.append(id)
        G_T.nodes[id]["iscs"] = 1
        G_T.nodes[id]["cs"] = CS_Set[i]
        file.write(str(id) + "\n")
# 在顶层路网中添加POI节点
with open("POI.txt", "w") as file:
    for i in range(1, int(N / 3)):
        csid = random.choice(seq)
        seq.remove(csid)
        id = node_list[csid]
        G_T.add_node(id)
        G_POI.add_node(id)
        print(id, end=" ")
        G_T.nodes[id]["iscs"] = 0
        file.write(str(id) + "\n")
node_T = G_T.number_of_nodes()
print(node_T)
print(G_B.number_of_nodes())
# 完全随机生成路径，不对路径之间是否有边做出限制，在执行消耗能量计算时，计算的是两个相邻节点之间的最短路径
# # 定长染色体编码，
print(G_B.number_of_edges())
nodes = list(G_T.nodes())
arc_num = int(node_T / 6)
with open("adjv.txt", "w") as file:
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
print(G_T.number_of_edges())
# 判断图是否是连通图
is_connected = nx.is_connected(G_T)
if not is_connected:
    # 获取不相连的子图列表
    subgraphs = list(nx.connected_components(G_T))
    # 随机选择两个子图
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
is_connected = nx.is_connected(G_T)
print(is_connected)
pm_list = list(np.arange(0, 1.1, 0.1))
m_list = [3, 5, 7, 9]
pc = 0.5
pm = 0.3
P_c = P_m = 0.6
SeenBefore = []
com = False
node_list = list(G_T.nodes())
vehicle = EV(M, O, A, P, Q, C_d, C_r, eff1, eff2, eff3, eta_add, eta_re)
req = Re(
    node_list[0],
    node_list[1],
    v,
    aux,
    t_start,
    t_l,
    W,
    init,
    minn,
    maxx,
    pen_factor,
    a,
)
sd_list = []
# G_C, G, hierarchical_order = Con_G(G_T, G_B, req, vehicle)
for _ in range(15):
    has_path = False
    while has_path is False:
        node_list = list(range(0, len(nodes)))
        while len(node_list) >= 2:
            s = random.choice(node_list)
            node_list.remove(s)
            s = nodes[s]
            node_d = copy.deepcopy(node_list)
            paths_l = 0
            for _ in range(int(len(node_d) / 10)):
                d = nodes[random.choice(node_list)]
                has_path = nx.has_path(G_T, s, d)
                rec = sorted([s, d])
                if rec in SeenBefore:
                    continue
                if has_path:
                    paths = find_all_paths(G_T, source=s, target=d)
                    paths_l = len(paths)
                    flag = False
                    has_path = False
                    for path in paths:
                        if len(path) > 8:
                            flag = True
                            has_path = True
                            break
                    if flag:
                        print(s)
                        print(d)
                        shortest_path = nx.shortest_path(G_T, s, d, weight="length")
                        req.s = s
                        req.d = d
                        req.init_paths(shortest_path, G_T, G_B, vehicle)
                        print(len(paths))

                        break
            if has_path is False:
                continue
            SeenBefore.append(rec)
            if len(SeenBefore) >= 100:
                break
        task_list = []
        for i in range(len(SeenBefore)):
            req.s = SeenBefore[i][0]
            req.d = SeenBefore[i][1]
            com_out = []
            time1 = []
            start_time = time.time()
            greedy, Sol = Greedy_E(G_T, G_B, req, CS_Set, paths, [1, 3, 2], vehicle)
            end = time.time()
            if com:
                ga = GA(
                    30,
                    vehicle,
                    G_T,
                    G_B,
                    req,
                    CS_Set,
                    pc,
                    pm,
                )
                time1.append(end - start_time)
                if len(Sol) != 0:
                    _, fit, *_ = ga.evaluation(Sol, False)
                else:
                    fit = [2000]
                greedy = min(fit)
                com_out.append(greedy)
                try:
                    start_time = time.time()
                    Sol2 = test_frvcp_main(paths, G_T, G_B, req, vehicle)
                    end = time.time()
                    time1.append(end - start_time)
                    if len(Sol2) != 0:
                        _, fit, *_ = ga.evaluation(Sol2, False)
                        fvcrpy = min(fit)
                    else:
                        fvcrpy = 2000
                    com_out.append(fvcrpy)
                except Exception as e:
                    # 处理其他异常的代码
                    fvcrpy = 10000  # 将结果设置为-1，继续运行
                    if len(com_out) < 2:
                        com_out.append(fvcrpy)
                    print("发生了其他异常:" + str(e))

                start_time = time.time()
                Solution = SCSHT_main(G_T, G_B, req, vehicle)
                end = time.time()
                if Solution is not None:
                    _, fit, *_ = ga.evaluation([Solution], False)
                else:
                    fit = [2000]
                com_out.append(min(fit))
                time1.append(end - start_time)
                start_time = time.time()
                Solution = RH(G_T, G_B, paths, req, [1, 3, 2], vehicle)
                end = time.time()
                if len(Solution) != 0:
                    _, fit, *_ = ga.evaluation(Solution, False)
                else:
                    fit = [2000]
                com_out.append(min(fit))
                time1.append(end - start_time)
                start_time = time.time()
                (Solution) = astar_search11(G_C, G, req, vehicle, hierarchical_order)
                end = time.time()
                for Sol in Solution:
                    if Sol is None:
                        Solution.remove(Sol)
                if len(Solution) != 0:
                    _, fit, *_ = ga.evaluation(Solution, False)
                else:
                    fit = [2000]
                com_out.append(min(fit))
                if com_out[-1] == 1000:
                    Solution = RWT_main(G_T, G_B, req, vehicle)
                time1.append(end - start_time)
                start_time = time.time()
                Solution = TOA(paths, G_T, G_B, req, vehicle)
                end = time.time()
                if len(Solution) != 0:
                    _, fit, *_ = ga.evaluation(Solution, False)
                else:
                    fit = [2000]
                com_out.append(min(fit))
                time1.append(end - start_time)
            if com_MIQCP:
                ga = GA(
                    30,
                    vehicle,
                    G_T,
                    G_B,
                    req,
                    CS_Set,
                    pc,
                    pm,
                )
                time_rec = 0
                fit_list = []
                for i in range(20):
                    begin = time.time()
                    solution = MIQCP(G_T, G_B, req, vehicle, CS_list)
                    end = time.time()
                    if solution is not None:
                        _, fit, *_ = ga.evaluation([solution], False)
                        time_rec += end - begin
                        fit_list += fit
                time1.append(time_rec / 20)
                com_out.append(sum(fit_list) / 20)
            out_temp = 0
            out_aux = []
            dis_aux = []
            div_list = [5, 10, 15, 20, 40]
            out_niching = []
            dis_niching = []
            strat = time.time()
            tasks = [
                one_iter_all_ray.remote(
                    30, vehicle, G_T, G_B, req, CS_Set, pc, pm, paths, 1, 40, 5
                )
                for _ in range(4)
            ]
            results = ray.get(tasks)
            temp = []
            temt = []
            for zero, times in results:
                temp.append(zero)
                temt.append(times)
            end = time.time()
            com_out.append(sum(temp) / len(temp))
            time1.append(sum(temt) / len(temt))
            with open("com_out_new/com_MIQCP.csv", "a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(com_out)
            with open("com_out_new/time_MIQCP.csv", "a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(time1)


# 目标函数的构建：最小值：直接获取两点之间的距离/速度+消耗能量/（（充电速率）快充桩和慢充桩的加权求和）-》时间
# 花销：时间*对应比例的电价
# 保留不可行的个体，进行阶梯式罚分，算法初始30代和中间30代，末尾30代进行比较
