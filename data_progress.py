# 创建一个字典来跟踪下游 link ID 列表及其对应的 link ID
import hashlib
import re
import pandas as pd
from utility import *
import networkx as nx
import random


class link_data:
    def __init__(self, id, infos):
        self.id = id
        self.time = infos[0]
        self.ratio = infos[1]
        self.status_c = infos[2]
        self.status_a = infos[3]


class PiecewiseFunction:
    def __init__(self):
        self.segments = []

    def add_segment(self, condition, function):
        self.segments.append((condition, function))

    def evaluate(self, x):
        if x >= 24:
            x = x % 24
        if len(self.segments) != 0:
            for condition, function in self.segments:
                if condition(x):
                    return function(x)
            return 1
        else:
            return 1


class PiecewiseFunction_simple:
    def __init__(self, pr):
        self.pr = pr

    def add_segment(self, condition, function):
        self.segments.append((condition, function))

    def evaluate(self, x):
        return self.pr


def data_pro_DiDi():
    downstream_links = {}
    deleted = {}
    # 读取文件
    with open("nextlinks.txt", "r") as input_file, open(
        "output_file.txt", "w"
    ) as output_file:
        for line in input_file:
            line = line.strip().split(" ")  # 假设数据是以制表符分隔的
            link_id = line[0]
            # downstream_links_list = line[1].split(',') if len(line) > 1 else []
            # 使用SHA-256算法获取哈希值
            hash_object = hashlib.sha256(line[1].encode())
            hash_value = hash_object.hexdigest()
            # 将下游 link ID 列表转换为集合

            # 将集合作为字典的键，将 link ID 添加到对应的列表中
            if hash_value not in downstream_links:
                downstream_links[hash_value] = [link_id]
                output_file.write(" ".join(line) + "\n")
            else:
                downstream_links[hash_value].append(link_id)
                deleted[link_id] = 1


def get_path_POI(G_T, paths):
    G = G_T.copy()
    POI_paths = []
    for ll in paths:
        POI_path = []
        for i in range(len(ll)):
            p = ll[i]
            if G.nodes[p]["iscs"] == 0:
                POI_path.append(p)
            elif (i == 0) | (i == (len(ll) - 1)):
                continue
            elif ll[i + 1] not in G[ll[i - 1]]:
                if nx.has_path(G, ll[i - 1], ll[i + 1]):
                    G.add_edge(
                        ll[i - 1],
                        ll[i + 1],
                        length=(G[ll[i - 1]][p]["length"] + G[p][ll[i + 1]]["length"]),
                    )

        POI_paths.append(POI_path)
    return POI_paths, G


def find_all_paths(graph, source, target):
    paths = []
    stack = [(source, [source])]

    while stack:
        node, path = stack.pop()

        if node == target:
            paths.append(path)

        for neighbor in graph.neighbors(node):
            if neighbor not in path:
                stack.append((neighbor, path + [neighbor]))
            else:
                # 处理环路情况
                if neighbor == target:
                    paths.append(path + [neighbor])

    return paths


def read_CS(fileName):
    pattern_1 = r"(\d*)[^\d]*元/度"
    pattern_2 = r":(\d+\.\d);"
    pattern_3 = r"(\d{2}):(\d{2})-(\d{2}):(\d{2})"
    # 指定要提取的列名
    specified_column = "p_service"
    df = pd.read_excel(fileName)
    CS_Set = []
    # 获取指定列的所有数据
    for index, row in df.iterrows():
        if pd.notnull(row["slow_i"]):
            slow_i = re.findall(r"(\d+)(\\.\\d+)?(?=\s*KW)", row["slow_i"])
            if len(slow_i) == 0:
                slow_i = 7.0
            else:
                slow_i = slow_i[0]
        else:
            slow_i = 7.0
        if pd.notnull(row["fast_i"]):
            fast_i = re.findall(r"(\d+)(\\.\\d+)?(?=\s*KW)", row["fast_i"])
            if len(fast_i) == 0:
                fast_i = 40
            else:
                fast_i = fast_i[0]
        else:
            fast_i = 40
        opentime = row["opentime"]
        name = row["name"]
        pos = row["pos"]
        fast = row["fast"]
        slow = row["slow"]
        if pd.notnull(row["p_service"]):
            p_service = row["p_service"]
            pr = con_pr(expression=p_service)
        else:
            pr = PiecewiseFunction()
        if pd.notnull(row["p_charge"]):
            p_charge = row["p_charge"]
            pc = con_pr(expression=p_charge)
        else:
            pc = PiecewiseFunction()
        r = ran_r(8)
        fast_p = con_f(fast)
        fast_s = con_f(slow)
        fast_r = con_f(r)
        cs_temp = CS(
            [0, fast, slow, r],
            [[0 for _ in range(24)], fast_p, fast_s, fast_r],
            [0, fast_i, slow_i, 0.15],
            [0, pr, pc, 100],
        )
        CS_Set.append(cs_temp)
    return CS_Set


def read_CS_simple(num):
    CS_Set = []
    flow = [0 for _ in range(24)]
    for i in range(num):
        cs_temp = CS(
            [0, 10, 10, 10],
            [flow, flow, flow, flow],
            [0, 40, 7, 0.15],
            [0, PiecewiseFunction_simple(1), PiecewiseFunction_simple(0.5), 100],
        )
        CS_Set.append(cs_temp)
    return CS_Set


def con_f(bound):
    p = random.random()
    f = []
    for _ in range(24):
        if p < 0.8:
            f.append(random.randint(0, bound))
        else:
            f.append(random.randint(bound, bound + 3))
    return f


def ran_r(bound):
    p = random.random()
    if p < 0.7:
        return 0
    else:
        return random.randint(1, bound)


def con_pr(expression):
    piecewise = PiecewiseFunction()
    if len(expression) == 0:
        return piecewise
    piecewise.add_segment(lambda x: 0 < x < 24, lambda x: 0.8)
    pattern_1 = r"(\d*)[^\d]*元/度"
    pattern_2 = r":(\d+\.\d);"
    pattern_3 = r"(\d{2}):(\d{2})-(\d{2}):(\d{2})"
    pattern_4 = r"(\d{2}):(\d{2})~(\d{2}):(\d{2})"
    pattern_5 = r"电价:(\d+\.\d+)"
    pattern_6 = r"(?:\d{2}:\d{2}~\d{2}:\d{2}(?:,|\s|:)?|)(\d+\.\d+)"
    matches = re.findall(pattern_2, expression)
    time_ranges = re.findall(pattern_3, expression)
    if len(time_ranges) == 0:
        time_ranges = re.findall(pattern_4, expression)
    if len(time_ranges) != 0:
        if len(matches) != len(time_ranges):
            matches = re.findall(pattern_5, expression)
        elif len(matches) != len(time_ranges):
            matches = re.findall(pattern_6, expression)
        for i in range(len(time_ranges)):
            time_range = time_ranges[i]
            start_hour = int(time_range[0])
            start_minute = int(time_range[1])
            end_hour = int(time_range[2])
            end_minute = int(time_range[3])
            piecewise.add_segment(
                lambda x: start_hour < x < end_hour, lambda x: matches[i]
            )
    else:
        matches = re.findall(pattern_1, expression)
        if len(matches) == 0:
            matches.append(0.8)
        piecewise.add_segment(lambda x: 0 < x < 24, lambda x: matches[0])
    return piecewise


def check_same(traffic_file, node_file):
    G = {}
    Traffic = {}
    with open(node_file, "r") as input_file:
        for line in input_file:
            infos = line.split(" ")
            G[infos[0]] = [infos[1], infos[2]]
    with open(traffic_file, "r") as file:
        lines = file.readlines()
        for line in lines:
            parts = line.split(";;")
            links = parts[1].split(" ")
            for info in links:
                link_part = info.split(":")
                Traffic[link_part[0]] = link_part
    with open("link_in_t.txt", "w") as file:
        for key in Traffic.keys():
            if key in G:
                file.write(f"{key} {G[key][0]} {G[key][1]}")


def traffic_status(fileName):
    DataSet = []
    with open(fileName, "r") as file:
        lines = file.readlines()
    for line in lines:
        parts = line.spilt(";;")
        links = parts[1].spilt(" ")
        for info in links:
            link_part = info.spilt(":")
            link_info = link_part[1].spilt(",")
            data = link_data(link_part[0], link_info)
            DataSet.append(data)
        crossSet = parts[2].spilt(" ")
        for cross in crossSet:
            cross_infos = cross.spilt(":")
            links = cross_infos[0].spilt("_")
    return DataSet


